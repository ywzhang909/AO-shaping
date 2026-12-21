"""Adapters for the six phase-retrieval / phase-design methods of Yan et al. (2026).

Every adapter implements the unified contract:

* ``recover_phase(intensity, ...) -> PhaseResult`` -- measured intensity -> phase
* ``design_phase(target_intensity, source_intensity, ...) -> PhaseResult`` -- target -> phase

The upstream PyTorch model definitions live in :mod:`ml.phase_retrieval.ports`
and are used verbatim (except import paths). The deep-CDI adapter is a PyTorch
port of the Keras architecture because TensorFlow/Keras is not installed in this
environment; this is recorded in the result ``meta`` and never presented as the
authors' own execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ml.phase_retrieval.base import (
    Mode,
    PhaseResult,
    ensure_square,
    set_deterministic,
    validate_intensity,
    wrap_phase,
)

logger = __import__("loguru").logger


@dataclass(frozen=True)
class FresnelConfig:
    """Angular-spectrum Fresnel propagation parameters used by upstream."""

    gridsize: float = 256e-6
    wavelength: float = 1e-10
    prop_dist: float = 0.1


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _upstream_args(cfg: FresnelConfig | None = None) -> SimpleNamespace:
    cfg = cfg or FresnelConfig()
    return SimpleNamespace(
        gridsize=cfg.gridsize,
        wavelength=cfg.wavelength,
        prop_dist=cfg.prop_dist,
    )


def _fresnel_forward(
    amp: torch.Tensor,
    phase: torch.Tensor,
    cfg: FresnelConfig,
    device: torch.device,
) -> torch.Tensor:
    from ml.phase_retrieval.propagation import propagate  # noqa: PLC0415

    field = amp * torch.exp(1j * phase)
    return propagate(field, cfg.gridsize, cfg.wavelength, cfg.prop_dist)


class _BaseAdapter:
    """Common constructor and input validation for the six adapters."""

    name = "base"

    def __init__(self, seed: int = 22, device: str | torch.device | None = None) -> None:
        self.seed = int(seed)
        self.device = torch.device(device) if device is not None else _device()

    def recover_phase(
        self,
        intensity: np.ndarray,
        *,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        raise NotImplementedError

    def design_phase(
        self,
        target_intensity: np.ndarray,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        raise NotImplementedError

    @staticmethod
    def _prepare(intensity: np.ndarray) -> np.ndarray:
        return ensure_square(intensity)

    def _result(
        self,
        phase: torch.Tensor | np.ndarray,
        mode: Mode,
        meta: dict[str, Any] | None = None,
    ) -> PhaseResult:
        arr = phase.detach().cpu().numpy() if isinstance(phase, torch.Tensor) else phase
        arr = np.asarray(arr, dtype=np.float32).squeeze()
        return PhaseResult(
            phase=wrap_phase(arr),
            algorithm=self.name,
            mode=mode,
            meta=dict(meta or {}),
        )


class FourierGSNetAdapter(_BaseAdapter):
    """FourierGSNet (Yan et al. 2026, source-unknown Fourier variant).

    Upstream ``model_GSNet.py`` computes the Fourier constraint with
    ``torch.fft.fft2`` even though it sits under the "Fresnel" directory; this
    adapter preserves that behaviour verbatim and records it in ``meta``.

    Two knobs exist for real-bench work and both default to the frozen behaviour:

    * ``init_amplitude`` -- how the unknown-source initial pupil intensity is
      drawn. ``"uniform"`` (default) keeps the upstream reference build,
      ``U(0, 2)`` element-wise, which is what the loaded weights were trained
      with. ``"measured"`` instead uses the measured far field as the initial
      pupil guess (normalised so its source amplitude stays of order one), so
      the unrolled iterations start from the actual measurement rather than from
      a random field.
    * ``pupil_clamp_max`` -- upper bound of the upstream pupil-intensity clamp.
      ``2.0`` is the upstream constant; ``None`` removes the bound and is
      recorded in ``meta`` as a deviation.
    """

    name = "fourier_gsnet"

    def __init__(
        self,
        seed: int = 22,
        num_layers: int = 10,
        weights: dict[str, torch.Tensor] | None = None,
        device: str | torch.device | None = None,
        *,
        init_amplitude: str = "uniform",
        pupil_clamp_max: float | None = 2.0,
    ) -> None:
        super().__init__(seed=seed, device=device)
        if init_amplitude not in ("uniform", "measured"):
            raise ValueError(
                f"init_amplitude must be 'uniform' or 'measured', got {init_amplitude!r}"
            )
        if pupil_clamp_max is not None and float(pupil_clamp_max) <= 0.0:
            raise ValueError(f"pupil_clamp_max must be positive or None, got {pupil_clamp_max}")
        self.num_layers = int(num_layers)
        self.weights = weights
        self.init_amplitude = init_amplitude
        self.pupil_clamp_max = None if pupil_clamp_max is None else float(pupil_clamp_max)

    @property
    def init_pupil_intensity(self) -> str:
        """Which initial pupil intensity the model starts from."""
        return "measured" if self.init_amplitude == "measured" else "uniform"

    def _build(
        self,
        grid: int,
        source_intensity: np.ndarray | None,
        *,
        known_source: bool,
        measurement: np.ndarray | None = None,
    ) -> nn.Module:
        from ml.phase_retrieval.ports.gsnet_upstream import GSNet_Fourier  # noqa: PLC0415

        set_deterministic(self.seed)
        gen_phase = (torch.rand(1, grid, grid, device=self.device) * 2.0 - 1.0) * math.pi
        if known_source:
            assert source_intensity is not None
            gs_phase = torch.zeros(1, grid, grid, device=self.device)
            gs_int = torch.as_tensor(source_intensity, dtype=torch.float32, device=self.device)
            gs_int = gs_int.unsqueeze(0)
        else:
            gs_phase = (torch.rand(1, grid, grid, device=self.device) * 2.0 - 1.0) * math.pi
            if self.init_amplitude == "measured":
                if measurement is None:
                    raise ValueError(
                        "init_amplitude='measured' requires the measurement to seed "
                        "the initial pupil intensity"
                    )
                gs_int = self._measured_init_intensity(measurement)
            else:
                gs_int = torch.rand(1, grid, grid, device=self.device) * 2.0
        model = GSNet_Fourier(
            gen_phase,
            gs_phase,
            gs_int,
            _upstream_args(),
            num_layers=self.num_layers,
            pupil_clamp_max=self.pupil_clamp_max,
        )
        # ``GSNet_Fourier`` derives its convolutional shapes from the constructor
        # buffers, so the buffers must share the grid of the map about to be fed
        # in. Both come from ``grid`` today, but a caller-side mismatch otherwise
        # surfaces only as a ``RuntimeError`` inside ``torch.stack`` mid-forward.
        fed_grid = measurement.shape[0] if measurement is not None else grid
        buffer_grid = int(model.gs_phase_init.shape[-1])
        if buffer_grid != fed_grid:
            raise ValueError(
                f"model grid {buffer_grid} does not match the fed map grid {fed_grid}; "
                "rebuild the model for this input size"
            )
        if self.weights is not None:
            model.load_state_dict(self.weights, strict=False)
        return model.to(self.device).eval()

    def _measured_init_intensity(self, measurement: np.ndarray) -> torch.Tensor:
        """Initial pupil intensity taken from the measurement itself.

        The far field *is* the squared modulus of the pupil field's Fourier
        transform, so with a unitary normalisation it is a legitimate first guess
        for ``|pupil_field|^2``. It is rescaled so its source amplitude
        ``sqrt(gs_int)`` has mean one, matching the order of the upstream
        ``U(0, 2)`` draw, and floored at zero. Rescaling only changes the overall
        level; a rescale by a constant would otherwise push every pixel of the
        pupil clamp (``clamp(|pupil_field|^2, 0, 2)``) to the ceiling.
        """
        arr = np.asarray(measurement, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"measurement must be square, got {arr.shape}")
        flat = np.clip(arr, 0.0, None)
        amp = np.sqrt(flat)
        mean_amp = float(amp.mean())
        if not np.isfinite(mean_amp) or mean_amp <= 0.0:
            raise ValueError("measurement is non-positive; cannot seed the initial intensity")
        gs_int = flat / (mean_amp**2)
        tensor = torch.as_tensor(gs_int, dtype=torch.float32, device=self.device)
        return tensor.unsqueeze(0)

    @torch.no_grad()
    def recover_phase(
        self,
        intensity: np.ndarray,
        *,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        arr = self._prepare(intensity)
        grid = arr.shape[0]
        model = self._build(grid, None, known_source=False, measurement=arr)
        # ``FFT_layer`` stacks ``source_phase`` (1, H, W) with the measurement
        # (H, W) along dim 1, so the upstream model takes a 2-D intensity map,
        # exactly as the reproduction scripts call it.
        tensor = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        phase = model(tensor)
        return self._result(
            phase,
            Mode.RECOVER,
            {
                "seed": self.seed,
                "num_layers": self.num_layers,
                "forward": "torch.fft.fft2 (upstream Fourier variant)",
                "init_amplitude": self.init_amplitude,
                "pupil_clamp_max": self.pupil_clamp_max,
            },
        )

    @torch.no_grad()
    def design_phase(
        self,
        target_intensity: np.ndarray,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        target = self._prepare(target_intensity)
        grid = target.shape[0]
        if source_intensity is None:
            source = np.ones_like(target, dtype=np.float32)
        else:
            src = self._prepare(source_intensity)
            if src.shape != target.shape:
                raise ValueError("source_intensity and target_intensity must share shape")
            source = src
        model = self._build(grid, source, known_source=True)
        tensor = torch.as_tensor(target, dtype=torch.float32, device=self.device)
        phase = model(tensor)
        return self._result(
            phase,
            Mode.DESIGN,
            {
                "seed": self.seed,
                "num_layers": self.num_layers,
                "forward": "torch.fft.fft2 (upstream Fourier variant)",
                "known_source": True,
                "pupil_clamp_max": self.pupil_clamp_max,
            },
        )


class GSDirectUnrollingAdapter(_BaseAdapter):
    """GS direct unrolling / ICLR2021 Fresnel source-unknown model."""

    name = "gs_direct_unrolling"

    def __init__(
        self,
        seed: int = 22,
        num_layers: int = 10,
        fresnel: FresnelConfig | None = None,
        weights: dict[str, torch.Tensor] | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(seed=seed, device=device)
        self.num_layers = int(num_layers)
        self.fresnel = fresnel or FresnelConfig()
        self.weights = weights

    def _build(
        self,
        grid: int,
        source_intensity: np.ndarray | None,
    ) -> nn.Module:
        from ml.phase_retrieval.ports.iclr_upstream import GSNet_Fresnel  # noqa: PLC0415

        set_deterministic(self.seed)
        phase_init = torch.zeros(1, grid, grid, device=self.device)
        if source_intensity is not None:
            intensity_init = torch.as_tensor(
                source_intensity, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        else:
            intensity_init = torch.rand(1, grid, grid, device=self.device) * 2.0
        model = GSNet_Fresnel(
            phase_init,
            intensity_init,
            _upstream_args(self.fresnel),
            num_layers=self.num_layers,
        )
        if self.weights is not None:
            model.load_state_dict(self.weights, strict=False)
        return model.to(self.device).eval()

    @torch.no_grad()
    def recover_phase(
        self,
        intensity: np.ndarray,
        *,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        arr = self._prepare(intensity)
        grid = arr.shape[0]
        src = None
        if source_intensity is not None:
            src = self._prepare(source_intensity)
            if src.shape != arr.shape:
                raise ValueError("source_intensity and intensity must share shape")
        model = self._build(grid, src)
        tensor = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        phase = model(tensor)
        return self._result(
            phase,
            Mode.RECOVER,
            {"seed": self.seed, "num_layers": self.num_layers, "prop_dist": self.fresnel.prop_dist},
        )

    @torch.no_grad()
    def design_phase(
        self,
        target_intensity: np.ndarray,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        target = self._prepare(target_intensity)
        grid = target.shape[0]
        if source_intensity is None:
            source = np.ones_like(target, dtype=np.float32)
        else:
            source = self._prepare(source_intensity)
            if source.shape != target.shape:
                raise ValueError("source_intensity and target_intensity must share shape")
        model = self._build(grid, source)
        tensor = torch.as_tensor(target, dtype=torch.float32, device=self.device)
        phase = model(tensor)
        return self._result(
            phase,
            Mode.DESIGN,
            {
                "seed": self.seed,
                "num_layers": self.num_layers,
                "prop_dist": self.fresnel.prop_dist,
                "known_source": True,
            },
        )


#: The vendored SiSPRNet flattens a 1x256x256 image into a 1024-channel
#: 32x32 feature map and upsamples it by 2 and then 4. Any other input size
#: fails deep inside ``FeatExt`` with an opaque reshape error, so the adapter
#: validates the grid before building the model.
SISPRNET_INPUT_GRID = 256


class SiSPRNetAdapter(_BaseAdapter):
    """SiSPRNet single-pass CNN phase retriever (upstream model_SiSPRNet).

    Two failure modes are handled explicitly here, because the frozen gate
    currently marks this algorithm invalid and a silent mismatch would make
    any re-ruling irreproducible:

    * the checkpoint is loaded strictly; a renamed or incomplete state dict
      raises with the exact missing/unexpected keys instead of being accepted
      with randomly initialised layers;
    * inputs must be exactly 256x256, the only grid the vendored architecture
      can execute. Bench frames and SLM panels cannot be fed directly.
    """

    name = "sisprnet"

    def __init__(
        self,
        seed: int = 123,
        weights: dict[str, torch.Tensor] | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(seed=seed, device=device)
        self.weights = weights

    def _build(self) -> nn.Module:
        from ml.phase_retrieval.ports.sisprnet_upstream import SiSPRNet  # noqa: PLC0415

        set_deterministic(self.seed)
        model = SiSPRNet()
        if self.weights is not None:
            expected = model.state_dict()
            missing = sorted(set(expected) - set(self.weights))
            unexpected = sorted(set(self.weights) - set(expected))
            if missing or unexpected:
                raise ValueError(
                    "SiSPRNet checkpoint does not match the vendored architecture: "
                    f"missing={missing[:12]} (total {len(missing)}), "
                    f"unexpected={unexpected[:12]} (total {len(unexpected)})"
                )
            model.load_state_dict(self.weights, strict=True)
        return model.to(self.device).eval()

    @staticmethod
    def _as_nchw(arr: np.ndarray, device: torch.device) -> torch.Tensor:
        if arr.ndim != 2 or arr.shape != (SISPRNET_INPUT_GRID, SISPRNET_INPUT_GRID):
            raise ValueError(
                "SiSPRNet only accepts a 256x256 intensity map; "
                f"got shape {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("SiSPRNet input contains non-finite values")
        return torch.as_tensor(arr, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

    @torch.no_grad()
    def recover_phase(
        self,
        intensity: np.ndarray,
        *,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        arr = self._prepare(intensity)
        model = self._build()
        tensor = self._as_nchw(arr, self.device)
        out = model(tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return self._result(out, Mode.RECOVER, {"seed": self.seed})

    @torch.no_grad()
    def design_phase(
        self,
        target_intensity: np.ndarray,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        # Upstream SiSPRNet is a reconstruction CNN with a single intensity
        # input; in design mode the target intensity is fed as the intensity
        # channel. This surrogate mapping is only a migration smoke path and is
        # never used to claim shaping quality.
        target = self._prepare(target_intensity)
        model = self._build()
        tensor = self._as_nchw(target, self.device)
        out = model(tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return self._result(
            out,
            Mode.DESIGN,
            {
                "seed": self.seed,
                "surrogate_design": True,
                "design_is_surrogate": True,
                "shaping_quality_claim": False,
                "input_grid": SISPRNET_INPUT_GRID,
            },
        )


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int, in_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.proj = nn.Conv2d(in_channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm1(x))
        h = self.conv1(h)
        h = torch.relu(self.norm2(h))
        h = self.conv2(h)
        return h + self.proj(x)


class _DownBlock(nn.Module):
    def __init__(self, channels: int, in_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride=2, padding=1)
        self.norm2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.proj = nn.Conv2d(in_channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm1(x))
        h = self.conv1(h)  # 128x128 -> 64x64
        h = torch.relu(self.norm2(h))
        h = self.conv2(h)
        return h + self.proj(x)


class _UpBlock(nn.Module):
    def __init__(self, channels: int, in_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.deconv1 = nn.ConvTranspose2d(in_channels, channels, 3, stride=2, padding=1, output_padding=1)
        self.norm2 = nn.BatchNorm2d(channels)
        self.deconv2 = nn.ConvTranspose2d(channels, channels, 3, padding=1)
        self.proj = nn.ConvTranspose2d(in_channels, channels, 3, stride=2, padding=1, output_padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm1(x))
        h = self.deconv1(h)
        h = torch.relu(self.norm2(h))
        h = self.deconv2(h)
        return h + self.proj(x)


class DeepCDINet(nn.Module):
    """PyTorch port of upstream deep-CDI Keras CNN (``create_model``).

    Structure mirrors ``subfunctions.py``: residual blocks at 256, residual
    down/up blocks with skip concatenation, dropout 0.2, final 1-channel phase.
    """

    def __init__(self, base_channels: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            2 * base_channels,
            4 * base_channels,
            8 * base_channels,
            16 * base_channels,
        )
        self.enc1 = _ResidualBlock(c1, 1)
        self.enc2 = _DownBlock(c2, c1)
        self.enc3 = _DownBlock(c3, c2)
        self.enc4 = _DownBlock(c4, c3)
        self.bottleneck = _DownBlock(c5, c4)
        self.dropout = nn.Dropout(dropout)
        self.dec5 = _UpBlock(c4, c5)
        self.dec4 = _UpBlock(c3, 2 * c4)
        self.dec3 = _UpBlock(c2, 2 * c3)
        self.dec2 = _UpBlock(c1, 2 * c2)
        self.final1 = _ResidualBlock(c2, c1 + c1)  # concat(dec2, enc1) = 2*c1
        self.final2 = _ResidualBlock(1, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e1d = self.dropout(e1)
        e2 = self.enc2(e1d)
        e2d = self.dropout(e2)
        e3 = self.enc3(e2d)
        e3d = self.dropout(e3)
        e4 = self.enc4(e3d)
        e4d = self.dropout(e4)
        b = self.dropout(self.bottleneck(e4d))
        d5 = self.dec5(b)
        d4 = self.dec4(torch.cat([d5, e4d], dim=1))
        d3 = self.dec3(torch.cat([d4, e3d], dim=1))
        d2 = self.dec2(torch.cat([d3, e2d], dim=1))
        d1 = torch.cat([self.dropout(d2), e1d], dim=1)
        out = self.final1(d1)
        return self.final2(out)


class DeepCDIAdapter(_BaseAdapter):
    """deep-CDI phase retriever (PyTorch port; upstream uses Keras/TensorFlow)."""

    name = "deep_cdi"

    def __init__(
        self,
        seed: int = 22,
        base_channels: int = 16,
        weights: dict[str, torch.Tensor] | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(seed=seed, device=device)
        self.base_channels = int(base_channels)
        self.weights = weights

    def _build(self) -> nn.Module:
        set_deterministic(self.seed)
        model = DeepCDINet(base_channels=self.base_channels)
        if self.weights is not None:
            model.load_state_dict(self.weights, strict=False)
        return model.to(self.device).eval()

    @staticmethod
    def _as_nchw(arr: np.ndarray, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # ConvTranspose2d forwards as cuDNN convolution-backward-data, whose
        # default GPU kernels accumulate with atomics and differ by ~1e-3
        # between identical runs. Force the deterministic cuDNN path so repeated
        # design/recover calls on the same weights are bit-reproducible.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            return model(x)

    @torch.no_grad()
    def recover_phase(
        self,
        intensity: np.ndarray,
        *,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        arr = self._prepare(intensity)
        model = self._build()
        out = self._forward(model, self._as_nchw(arr, self.device))
        return self._result(
            out,
            Mode.RECOVER,
            {
                "seed": self.seed,
                "port": "pytorch_residual_unet",
                "upstream_framework": "tensorflow.keras",
            },
        )

    @torch.no_grad()
    def design_phase(
        self,
        target_intensity: np.ndarray,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        target = self._prepare(target_intensity)
        model = self._build()
        out = self._forward(model, self._as_nchw(target, self.device))
        return self._result(
            out,
            Mode.DESIGN,
            {
                "seed": self.seed,
                "port": "pytorch_residual_unet",
                "surrogate_design": True,
            },
        )


class GradientDescentAdapter(_BaseAdapter):
    """Per-sample gradient-descent phase fitting (upstream Fresnel variant).

    Matches upstream ``Fresnel_GradientDescent.py``: 30 Adam iterations,
    lr=1e-3, weight_decay=1e-4, StepLR(step_size=50, gamma=0.5), MSE loss on
    propagated intensity, phase starts from zero.
    """

    name = "gradient_descent"

    def __init__(
        self,
        seed: int = 22,
        iterations: int = 30,
        lr: float = 1e-3,
        fresnel: FresnelConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(seed=seed, device=device)
        self.iterations = int(iterations)
        self.lr = float(lr)
        self.fresnel = fresnel or FresnelConfig()

    def _fit(
        self,
        intensity: np.ndarray,
        source_intensity: np.ndarray | None,
        mode: Mode,
    ) -> PhaseResult:
        target = self._prepare(intensity)
        grid = target.shape[0]
        step = self._prepare(source_intensity) if source_intensity is not None else np.ones_like(target)
        if step.shape != target.shape:
            raise ValueError("source_intensity and target intensity must share shape")

        set_deterministic(self.seed)
        device = self.device
        target_t = torch.as_tensor(target, dtype=torch.float32, device=device)
        amp = torch.as_tensor(np.sqrt(step), dtype=torch.float32, device=device)
        phase = torch.zeros(grid, grid, dtype=torch.float32, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([phase], lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
        criterion = nn.MSELoss()
        for _ in range(self.iterations):
            field = _fresnel_forward(amp, phase, self.fresnel, device)
            loss = criterion(field.abs() ** 2, target_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        return self._result(
            phase,
            mode,
            {
                "seed": self.seed,
                "iterations": self.iterations,
                "lr": self.lr,
                "optimizer": "adam",
                "loss": float(loss.item()),
                "prop_dist": self.fresnel.prop_dist,
            },
        )

    def recover_phase(
        self,
        intensity: np.ndarray,
        *,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        return self._fit(intensity, source_intensity, Mode.RECOVER)

    def design_phase(
        self,
        target_intensity: np.ndarray,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        return self._fit(target_intensity, source_intensity, Mode.DESIGN)


class NewtonRaphsonAdapter(_BaseAdapter):
    """Newton-type phase fitting (diagonal Gauss-Newton updates).

    Upstream only ships a Newton-Raphson implementation for the InShaPe
    complex-forward task; this adapter provides a documented offline Newton
    iteration over the same Fresnel forward residual for migration tests. It
    must be labelled as an extension rather than a paper reproduction for
    PhaseGAN. At each iteration:

    * gradient ``g = dL/dphi`` from autograd,
    * curvature estimate ``h = (g(phi + eps d) - g(phi - eps d)) / (2 eps)``
      along the normalized gradient direction (a directional Newton step),
    * update ``phi <- phi - step * g / (|h| + damping)``.

    This is deterministic for a fixed seed and preserves phase wrap.
    """

    name = "newton_raphson"

    def __init__(
        self,
        seed: int = 22,
        iterations: int = 20,
        step: float = 0.1,
        damping: float = 1e-3,
        fresnel: FresnelConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(seed=seed, device=device)
        self.iterations = int(iterations)
        self.step = float(step)
        self.damping = float(damping)
        self.fresnel = fresnel or FresnelConfig()

    def _fit(
        self,
        intensity: np.ndarray,
        source_intensity: np.ndarray | None,
        mode: Mode,
    ) -> PhaseResult:
        target = self._prepare(intensity)
        grid = target.shape[0]
        step_int = self._prepare(source_intensity) if source_intensity is not None else np.ones_like(target)
        if step_int.shape != target.shape:
            raise ValueError("source_intensity and target intensity must share shape")

        set_deterministic(self.seed)
        device = self.device
        target_t = torch.as_tensor(target, dtype=torch.float32, device=device)
        amp = torch.as_tensor(np.sqrt(step_int), dtype=torch.float32, device=device)
        phase = torch.zeros(grid, grid, dtype=torch.float32, device=device)
        eps = 1e-3

        def loss_and_grad(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p = phi.detach().clone().requires_grad_(True)
            field = _fresnel_forward(amp, p, self.fresnel, device)
            loss = torch.mean((field.abs() ** 2 - target_t) ** 2)
            grad = torch.autograd.grad(loss, p)[0]
            return loss.detach(), grad.detach()

        loss_val, grad = loss_and_grad(phase)
        for _ in range(self.iterations):
            direction = grad / (grad.abs().max() + 1e-8)
            _, g_plus = loss_and_grad(phase + eps * direction)
            _, g_minus = loss_and_grad(phase - eps * direction)
            curvature = ((g_plus - g_minus) / (2.0 * eps) * direction).abs()
            denom = curvature.clamp_min(self.damping)
            candidate = phase - self.step * grad / denom
            cand_loss, cand_grad = loss_and_grad(candidate)
            if cand_loss.item() <= loss_val.item():
                phase, loss_val, grad = candidate, cand_loss, cand_grad
            else:
                # Backtrack once to keep the iteration monotone.
                phase = phase - 0.5 * self.step * grad / denom
                loss_val, grad = loss_and_grad(phase)
        return self._result(
            phase,
            mode,
            {
                "seed": self.seed,
                "iterations": self.iterations,
                "step": self.step,
                "damping": self.damping,
                "loss": float(loss_val.item()),
                "algorithm_family": "newton_type_diagonal",
                "note": "offline extension; upstream Newton-Raphson only covers InShaPe",
            },
        )

    def recover_phase(
        self,
        intensity: np.ndarray,
        *,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        return self._fit(intensity, source_intensity, Mode.RECOVER)

    def design_phase(
        self,
        target_intensity: np.ndarray,
        source_intensity: np.ndarray | None = None,
    ) -> PhaseResult:
        return self._fit(target_intensity, source_intensity, Mode.DESIGN)


ADAPTER_REGISTRY: dict[str, type[_BaseAdapter]] = {
    "fourier_gsnet": FourierGSNetAdapter,
    "gs_direct_unrolling": GSDirectUnrollingAdapter,
    "sisprnet": SiSPRNetAdapter,
    "deep_cdi": DeepCDIAdapter,
    "gradient_descent": GradientDescentAdapter,
    "newton_raphson": NewtonRaphsonAdapter,
}

# Stable order matching the six methods in the task plan.
ALGORITHM_ORDER: tuple[str, ...] = (
    "fourier_gsnet",
    "gs_direct_unrolling",
    "sisprnet",
    "deep_cdi",
    "gradient_descent",
    "newton_raphson",
)


def build_adapter(name: str, **kwargs: Any) -> _BaseAdapter:
    """Construct an adapter by stable identifier."""
    try:
        cls = ADAPTER_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown phase-retrieval algorithm: {name}") from exc
    return cls(**kwargs)
