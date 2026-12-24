"""Shared utilities for the offline GS/DL routes benchmark (2026-12-25).

The benchmark lives entirely offline.  The synthetic forward is the compact
``FrozenDefocusForward`` + ``PupilGate`` pair already validated in the
repository; it is used only as a data generator and is NOT a claim about the
physical bench.

Task: single-shot phase retrieval / shaping.  A sample carries a far-field
target shape ``T`` and an aberration screen ``phi_ab`` (Zernike or turbulence
family, fixed RMS strength).  A GS command phase for ``T`` is added, giving
``phi_true = phi_ab + phi_cmd`` and the measured frame
``I_meas = |F(A exp(i phi_true))|^2``.  Every route receives ``I_meas`` and
predicts a pupil phase; the evaluation compares the resulting far field with
``T`` (frozen shaping metrics) and with ``I_meas`` (measurement error), plus
diagnostic phase RMS against the GS label.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
)
from ao_shaping.utils.wavefront.fraunhofer import focal_field, focal_intensity
from ao_shaping.utils.wavefront.pupil_gate import PupilGate

LANE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = LANE_DIR / "config.json"
DATASET_DIR = LANE_DIR / "dataset"
RESULTS_DIR = LANE_DIR / "results"
WEIGHTS_DIR = LANE_DIR / "weights"
FIGURES_DIR = LANE_DIR / "figures"

ALL_SHAPES = ("square", "circle", "triangle", "ring", "star", "cross", "ellipse")


def load_config(path: Path | str | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def derive_seed(master: int, *parts: object) -> int:
    key = "|".join([str(master)] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()
    return int(digest[:8], 16)


def resolve_device(spec: str) -> torch.device:
    if spec == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(spec)


class OpticalSystem:
    """Compact forward model shared by every route."""

    def __init__(self, config: dict, device: str | torch.device = "cuda") -> None:
        self.config = config
        self.device = torch.device(device) if isinstance(device, str) else device
        n = int(config["grid_size"])
        self.n = n
        pitch = 1920.0 / n
        raw = {
            "defocus_diopter": float(config["optics"]["defocus_diopter"]),
            "origin": list(config["optics"]["origin"]),
            "amplitude_center": list(config["optics"]["amplitude_center"]),
            "amplitude_width": list(config["optics"]["amplitude_width"]),
            "residual_noll_radians": dict(config["optics"]["residual_noll_radians"]),
            "gain": float(config["optics"]["gain"]),
            "background": float(config["optics"]["background"]),
            "sigma_ccd_px": float(config["optics"]["sigma_ccd_px"]),
        }
        ramp = [[n * pitch, 0.0], [0.0, n * pitch]]
        params = FrozenDefocusParameters.from_dicts(
            raw, ramp, fft_size=int(config["optics"]["fft_size"]),
            pixel_samples=int(config["optics"]["pixel_samples"]), grid_size=n,
        ).effective_parameters()
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        xy = np.stack([xx - n // 2, yy - n // 2], axis=-1)
        self.gate = PupilGate(
            centre_xy_px=tuple(config["pupil_gate"]["centre_xy_px"]),
            radius_px=float(config["pupil_gate"]["radius_px"]),
            panel_shape=tuple(config["panel_shape"]) if "panel_shape" in config else (1200, 1920),
        )
        self.forward_model = FrozenDefocusForward(
            params, xy, device=str(self.device), pupil_gate=self.gate, amplitude_gate=self.gate,
        )
        mask_bool = self.gate.grid_mask(self.forward_model.panel_x, self.forward_model.panel_y)
        self.mask = mask_bool.to(self.device).float()
        self.mask_bool = self.mask > 0.5
        self.amplitude = (
            self.forward_model.amplitude
            * self.gate.grid_mask(self.forward_model.panel_x, self.forward_model.panel_y).to(
                self.forward_model.amplitude.dtype
            )
        )
        self.pupil_energy = float(self.amplitude.pow(2).sum())
        self.pupil_pixels = int(self.mask_bool.sum())

    # -- forward ---------------------------------------------------------
    def intensity(self, phase: torch.Tensor) -> torch.Tensor:
        """Far-field intensity for a batch ``(B, N, N)`` (or single) phase."""
        squeeze = phase.ndim == 2
        if squeeze:
            phase = phase[None]
        phase = phase.to(self.device).float()
        field = self.amplitude[None] * torch.exp(1j * (phase * self.mask[None]))
        out = focal_intensity(field, self.n)
        return out[0] if squeeze else out

    # -- GS ----------------------------------------------------------------
    def gs_refine(
        self,
        init_phase: torch.Tensor,
        target_intensity: torch.Tensor,
        iters: int,
    ) -> torch.Tensor:
        """Batched GS amplitude projection starting from ``init_phase``.

        ``init_phase`` and ``target_intensity`` are batched ``(B, N, N)``.
        Returns the masked phase on the pupil.
        """
        init_phase = init_phase.to(self.device).float()
        sq = init_phase.ndim == 2
        if sq:
            init_phase = init_phase[None]
            target_intensity = target_intensity[None]
        target_intensity = target_intensity.to(self.device).float().clamp_min(0.0)
        amp = torch.sqrt(target_intensity)
        amp = amp / amp.flatten(1).pow(2).sum(1).sqrt().clamp_min(1e-12)[:, None, None]
        amp = amp * math.sqrt(self.pupil_energy)
        field = self.amplitude[None] * torch.exp(1j * init_phase)
        inv = torch.fft.ifftshift
        sh = torch.fft.fftshift
        for _ in range(int(iters)):
            spec = focal_field(field, self.n)
            spec = amp * spec / (spec.abs() + 1e-12)
            back = sh(torch.fft.ifft2(inv(spec, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
            field = self.amplitude[None] * torch.exp(1j * torch.angle(back))
        phase = (torch.angle(field) * self.mask[None]).float()
        return phase[0] if sq else phase

    def gs_random(
        self,
        target_intensity: torch.Tensor,
        iters: int,
        seed: int = 0,
    ) -> torch.Tensor:
        """GS from a uniform random phase with a fixed seed."""
        target_intensity = target_intensity.to(self.device).float()
        sq = target_intensity.ndim == 2
        if sq:
            target_intensity = target_intensity[None]
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        b = target_intensity.shape[0]
        init = torch.rand(b, self.n, self.n, generator=gen) * 2 * math.pi
        out = self.gs_refine(init.to(self.device), target_intensity, iters)
        return out[0] if sq else out


# ---------------------------------------------------------------------------
# shape targets and aberration screens (pure numpy, deterministic)
# ---------------------------------------------------------------------------
def shape_mask(name: str, rng: np.random.Generator, n: int = 64) -> np.ndarray:
    """Randomised far-field target shape on an ``n x n`` grid (float32 0/1)."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx = (n - 1) / 2 + rng.uniform(-0.5, 0.5)
    cy = (n - 1) / 2 + rng.uniform(-0.5, 0.5)
    dx = xx - cx
    dy = yy - cy
    if name == "square":
        s = rng.uniform(13.0, 18.0)
        mask = (np.abs(dx) <= s / 2) & (np.abs(dy) <= s / 2)
    elif name == "circle":
        r = rng.uniform(6.5, 9.0)
        mask = dx * dx + dy * dy <= r * r
    elif name == "triangle":
        s = rng.uniform(15.0, 19.0)
        h = s * 0.866
        y_top = cy - h * 2 / 3
        y_bot = cy + h / 3
        mask = (yy >= y_top) & (yy <= y_bot) & (
            np.abs(dx) <= (yy - y_top) * (s / 2) / (y_bot - y_top)
        )
    elif name == "ring":
        ro = rng.uniform(10.0, 12.0)
        ri = ro - 5.5
        d2 = dx * dx + dy * dy
        mask = (d2 <= ro * ro) & (d2 >= ri * ri)
    elif name == "star":
        ang = np.arctan2(dy, dx)
        rad = np.hypot(dx, dy)
        ro = rng.uniform(12.0, 13.5)
        ri = 5.5
        sector = (ang + math.pi / 2) % (2 * math.pi / 5)
        t = np.abs(sector - math.pi / 5) / (math.pi / 5)
        rr = ro + (ri - ro) * t
        mask = rad <= rr
    elif name == "cross":
        arm = rng.uniform(10.5, 12.0)
        width = 6.0
        mask = ((np.abs(dx) <= arm) & (np.abs(dy) <= width / 2)) | (
            (np.abs(dy) <= arm) & (np.abs(dx) <= width / 2)
        )
    elif name == "ellipse":
        a = rng.uniform(11.0, 12.0)
        b = 7.0
        ang = rng.uniform(0.0, math.pi)
        xr = dx * math.cos(ang) + dy * math.sin(ang)
        yr = -dx * math.sin(ang) + dy * math.cos(ang)
        mask = (xr / a) ** 2 + (yr / b) ** 2 <= 1
    else:
        raise ValueError(f"unknown shape {name!r}")
    return mask.astype(np.float32)


def _pupil_coords(mask_bool: np.ndarray) -> tuple[float, float, float, float]:
    idx = np.where(mask_bool)
    cy = (idx[0].min() + idx[0].max()) / 2.0
    cx = (idx[1].min() + idx[1].max()) / 2.0
    ry = (idx[0].max() - idx[0].min()) / 2.0
    rx = (idx[1].max() - idx[1].min()) / 2.0
    return cx, cy, rx, ry


def aberration_screen(
    family: str, strength: float, rng: np.random.Generator, mask_bool: np.ndarray,
) -> np.ndarray:
    """Zero-mean, RMS-normalised phase screen on the gated pupil."""
    n = mask_bool.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    cx, cy, rx, ry = _pupil_coords(mask_bool)
    u = (xx - cx) / max(rx, 1e-6)
    v = (yy - cy) / max(ry, 1e-6)
    r = np.minimum(np.hypot(u, v), 1.0)
    th = np.arctan2(v, u)
    if family == "zernike":
        bases = [
            2 * r * r - 1,
            r * r * np.cos(2 * th),
            r * r * np.sin(2 * th),
            (3 * r ** 3 - 2 * r) * np.cos(th),
            (3 * r ** 3 - 2 * r) * np.sin(th),
            r ** 3 * np.cos(3 * th),
            r ** 3 * np.sin(3 * th),
            6 * r ** 4 - 6 * r * r + 1,
            (4 * r ** 4 - 3 * r ** 2) * np.cos(2 * th),
            (4 * r ** 4 - 3 * r ** 2) * np.sin(2 * th),
            r ** 4 * np.cos(4 * th),
            r ** 4 * np.sin(4 * th),
        ]
        weights = rng.standard_normal(len(bases))
        z = sum(w * b for w, b in zip(weights, bases))
    elif family == "turbulence":
        noise = rng.standard_normal((n, n))
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.fftfreq(n)[None, :]
        f = np.hypot(fx, fy)
        f[0, 0] = 1.0 / n
        spec = np.fft.fft2(noise) * (f ** (-11.0 / 6.0))
        spec[0, 0] = 0.0
        z = np.fft.ifft2(spec).real
    else:
        raise ValueError(f"unknown phase family {family!r}")
    z = z * mask_bool
    z = (z - z[mask_bool].mean()) * mask_bool
    rms = float(np.sqrt(np.mean(z[mask_bool] ** 2)))
    z = z / max(rms, 1e-12) * float(strength)
    return (z * mask_bool).astype(np.float32)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def sum_normalise(intensity: np.ndarray) -> np.ndarray:
    intensity = np.asarray(intensity, dtype=np.float64)
    total = float(intensity.sum())
    return intensity / max(total, 1e-12)


def measurement_error(i_pred: np.ndarray, i_meas: np.ndarray) -> float:
    """Relative L2 error on sum-normalised intensities."""
    p = sum_normalise(i_pred)
    t = sum_normalise(i_meas)
    return float(np.linalg.norm(p - t) / max(np.linalg.norm(t), 1e-12))


def frame_for_metrics(intensity: np.ndarray) -> np.ndarray:
    """Peak-normalised frame fed to the frozen ``image_metrics`` layer."""
    arr = np.asarray(intensity, dtype=np.float64)
    peak = float(arr.max())
    return arr / peak if peak > 0 else arr


def phase_rms(phi_pred: torch.Tensor, phi_ref: torch.Tensor, mask: torch.Tensor) -> float:
    """Piston-aligned wrapped RMS difference on the pupil (radians)."""
    d = torch.remainder(phi_pred - phi_ref + math.pi, 2 * math.pi) - math.pi
    m = mask > 0.5
    d = d[m]
    d = d - d.mean()
    return float(torch.sqrt(d.pow(2).mean()))


def build_objectives(split: dict, indices: np.ndarray) -> list[ShapeObjective]:
    cache: dict[bytes, ShapeObjective] = {}
    objs = []
    for j in indices:
        t = split["targets"][j]
        key = t.tobytes()
        if key not in cache:
            cache[key] = ShapeObjective(t)
        objs.append(cache[key])
    return objs


def evaluate_phase_batch(
    system: OpticalSystem,
    phi_pred: torch.Tensor,
    split: dict,
    indices: np.ndarray,
    objectives: list[ShapeObjective] | None = None,
) -> dict[str, np.ndarray]:
    """Score predicted phases (``(B, N, N)``) against one split's samples."""
    i_meas = split["I_meas"][indices]
    phi_ref = torch.as_tensor(split["phi_label"][indices], device=system.device)
    phi_true = torch.as_tensor(split["phi_true"][indices], device=system.device)
    if objectives is None:
        objectives = build_objectives(split, indices)
    out: dict[str, list] = {
        k: [] for k in (
            "ee_roi", "cv", "target_pearson", "rel_intensity_error",
            "phase_rms_vs_label_rad", "phase_rms_vs_true_rad",
        )
    }
    with torch.no_grad():
        i_pred = system.intensity(phi_pred.to(system.device)).detach().cpu().numpy()
    mask_cpu = system.mask.cpu()
    for j in range(len(indices)):
        m = image_metrics(frame_for_metrics(i_pred[j]), objectives[j])
        out["ee_roi"].append(float(m["ee_roi"]))
        out["cv"].append(float(m["cv"]) if m["cv"] is not None else float("nan"))
        out["target_pearson"].append(float(m["target_pearson"]))
        out["rel_intensity_error"].append(measurement_error(i_pred[j], i_meas[j]))
        out["phase_rms_vs_label_rad"].append(
            phase_rms(phi_pred[j].detach().cpu(), phi_ref[j].detach().cpu(), mask_cpu)
        )
        out["phase_rms_vs_true_rad"].append(
            phase_rms(phi_pred[j].detach().cpu(), phi_true[j].detach().cpu(), mask_cpu)
        )
    return {k: np.asarray(v) for k, v in out.items()}


def summarise_metric_arrays(metrics: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(np.nanmean(v)) for k, v in metrics.items()}


# ---------------------------------------------------------------------------
# dataset I/O
# ---------------------------------------------------------------------------
def load_split(name: str) -> dict:
    path = DATASET_DIR / f"{name}.npz"
    data = np.load(path, allow_pickle=False)
    out = {k: data[k] for k in data.files}
    return out
