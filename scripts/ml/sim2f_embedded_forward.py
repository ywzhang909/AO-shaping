"""Offline embedded-forward experiment on measured 2f shaping captures.

The physics leg is :class:`ml.sim2f.optics.Sim2f` rebuilt from the recorded
session geometry with ``detector=False``.  The fitted calibration in
``runs/sim2f_fov_calib/calibration`` is deliberately **not** loaded: its
training phases overlap the held-out phases of this experiment, so the
agreed fallback route uses the unfitted session geometry.

A lightweight multi-layer CNN learns a residual correction on top of the
unit-energy physics frame.  Its inputs are the physics frame and the commanded
phase only -- the measured target frame is never an input.  The split is fixed
by the capture plan:

* zero phase: train only;
* ``calib_screen``: by id, first 16 train / next 4 val / last 4 test;
* ``probe``: Noll 4-7 train / 8-9 val / 10-11 test;
* non-zero ``shape``: ring, cross train / frame val / two_spot,
  two_spot_wide test.

Measured frames sharing one actual phase are averaged into a single
unit-energy sample (one phase, one vote).  Metrics are per-phase NRMSE,
Pearson correlation, centroid Euclidean error in CCD pixels and SSIM; the
epoch with the lowest validation macro-mean NRMSE is selected, and the test
split is scored once after that selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ml.sim2f.calibrate import _sim_config_from_bench  # noqa: E402
from ml.sim2f.config import Sim2fConfig  # noqa: E402
from ml.sim2f.optics import Sim2f  # noqa: E402

DEFAULT_FOV_DIR = ROOT / "runs" / "sim2f_fov"
DEFAULT_OUT_DIR = ROOT / "runs" / "embedded_forward_20261229"
DEFAULT_CALIB_DIR = ROOT / "runs" / "sim2f_fov_calib" / "calibration"

SCHEMA_SPLIT = "embedded_forward_split/v1"
SCHEMA_METRICS = "embedded_forward_metrics/v1"
SCHEMA_WEIGHTS = "embedded_forward_weights/v1"

GRID_PX = 128
CCD_PX = 256
DEFAULT_SEED = 0
DEFAULT_EPOCHS = 150
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
MODEL_CHANNELS = 8
MODEL_ARCHITECTURE = "lightweight_unet_residual_v1"


# ---------------------------------------------------------------------------
# Phase deduplication and split
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawRecord:
    """One recorded capture row from ``bench_session`` / capture plan."""

    row: int
    item_id: str
    kind: str
    condition: str
    phase_sha256: str
    phase: np.ndarray
    unit_image: np.ndarray
    target: str | None = None
    variant: str | None = None
    noll: int | None = None
    sign: str | None = None


@dataclass
class PhaseSample:
    """A unique measured phase with its one-vote averaged target frame."""

    sample_id: str
    phase_sha256: str
    phase: np.ndarray
    target: np.ndarray
    family: str
    split: str
    record_ids: list[str] = field(default_factory=list)
    source_rows: list[int] = field(default_factory=list)
    n_records: int = 0
    target_name: str | None = None
    variant: str | None = None
    noll: int | None = None
    sign: str | None = None

    def metadata(self) -> dict[str, Any]:
        """JSON-serialisable view without the arrays."""

        return {
            "id": self.sample_id,
            "split": self.split,
            "family": self.family,
            "phase_sha256": self.phase_sha256,
            "n_records": self.n_records,
            "record_ids": self.record_ids,
            "source_rows": self.source_rows,
            "target": self.target_name,
            "variant": self.variant,
            "noll": self.noll,
            "sign": self.sign,
        }


def array_sha256(array: np.ndarray) -> str:
    """Stable sha256 of an array's contiguous bytes (matches ``plan.json``)."""

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def unit_energy(image: np.ndarray) -> np.ndarray:
    """Return a float32 image normalised to unit sum."""

    data = np.asarray(image, dtype=np.float64)
    if data.shape != (CCD_PX, CCD_PX):
        raise ValueError(f"expected {(CCD_PX, CCD_PX)} image, got {data.shape}")
    if not np.all(np.isfinite(data)):
        raise ValueError("image contains non-finite values")
    total = float(data.sum())
    if total <= 0.0:
        raise ValueError(f"image has non-positive sum {total!r}")
    return (data / total).astype(np.float32)


def split_for_calib_screen(screen: int) -> str:
    """First 16 screens train, next 4 validate, last 4 test."""

    if not 0 <= screen <= 23:
        raise ValueError(f"calib_screen index out of range: {screen}")
    if screen < 16:
        return "train"
    if screen < 20:
        return "val"
    return "test"


def split_for_probe_noll(noll: int) -> str:
    """Noll 4-7 train, 8-9 validate, 10-11 test."""

    if 4 <= noll <= 7:
        return "train"
    if 8 <= noll <= 9:
        return "val"
    if 10 <= noll <= 11:
        return "test"
    raise ValueError(f"probe Noll index outside 4..11: {noll}")


def split_for_shape_target(target: str) -> str:
    """Non-zero shape targets: ring/cross train, frame val, spot patterns test."""

    if target in {"ring", "cross"}:
        return "train"
    if target == "frame":
        return "val"
    if target in {"two_spot", "two_spot_wide"}:
        return "test"
    raise ValueError(f"unknown shape target: {target!r}")


def _screen_index(item_id: str) -> int:
    suffix = item_id.rsplit("_", 1)[-1]
    if not suffix.isdigit():
        raise ValueError(f"cannot parse calib_screen id: {item_id!r}")
    return int(suffix)


def build_phase_samples(records: list[RawRecord]) -> list[PhaseSample]:
    """Deduplicate records by actual phase and average one vote per phase.

    The grouping key is the sha256 of the actual phase array bytes.  Within a
    group the unit-energy measured frames are averaged and renormalised.
    Split assignment is fixed by the family of the phase.  A zero phase always
    belongs to train regardless of the nominal target label recorded with it.
    """

    grouped: dict[str, list[RawRecord]] = {}
    for record in records:
        grouped.setdefault(record.phase_sha256, []).append(record)

    samples: list[PhaseSample] = []
    for digest, group in grouped.items():
        group = sorted(group, key=lambda r: r.row)
        phases = []
        for record in group:
            row_phase = record.phase
            if array_sha256(row_phase) != digest:
                raise ValueError(f"phase hash mismatch in group {digest[:12]}")
            phases.append(row_phase)
        phase = phases[0]
        for other in phases[1:]:
            if not np.array_equal(phase, other):
                raise ValueError("same hash but different phase arrays")

        stack = np.stack([record.unit_image.astype(np.float64) for record in group], axis=0)
        target = stack.mean(axis=0)
        target = target / float(target.sum())
        target32 = target.astype(np.float32)

        is_zero = bool(np.max(np.abs(phase)) == 0.0)
        kinds = {record.kind for record in group}
        representative = group[0]
        target_name = representative.target
        variant = representative.variant
        noll = representative.noll
        sign = representative.sign

        if is_zero:
            family = "zero"
            split = "train"
            sample_id = "zero_phase"
        else:
            if len(kinds) != 1:
                raise ValueError(f"non-zero phase mixes kinds {sorted(kinds)}")
            kind = next(iter(kinds))
            if kind == "calib_screen":
                family = "calib_screen"
                screen = _screen_index(representative.item_id)
                split = split_for_calib_screen(screen)
                sample_id = representative.item_id
            elif kind == "probe":
                family = "probe"
                if noll is None:
                    raise ValueError("probe record lacks noll")
                split = split_for_probe_noll(int(noll))
                sample_id = representative.item_id
            elif kind == "shape":
                family = "shape"
                if target_name is None:
                    raise ValueError("shape record lacks target")
                split = split_for_shape_target(target_name)
                sample_id = representative.item_id
            else:
                raise ValueError(f"unexpected kind for non-zero phase: {kind!r}")

        samples.append(
            PhaseSample(
                sample_id=sample_id,
                phase_sha256=digest,
                phase=np.asarray(phase, dtype=np.float32),
                target=target32,
                family=family,
                split=split,
                record_ids=[record.item_id for record in group],
                source_rows=[record.row for record in group],
                n_records=len(group),
                target_name=target_name,
                variant=variant,
                noll=noll,
                sign=sign,
            )
        )

    samples.sort(key=lambda s: (("train", "val", "test").index(s.split), s.family, s.sample_id))
    return samples


def load_unique_samples(fov_dir: Path = DEFAULT_FOV_DIR) -> tuple[list[PhaseSample], dict[str, Any]]:
    """Load the capture plan, sidecars and CSV; verify phases; dedupe-average."""

    fov_dir = Path(fov_dir)
    plan = json.loads((fov_dir / "plan.json").read_text(encoding="utf-8"))
    items = plan["items"]
    rows_path = fov_dir / "process_data" / "bench_session.csv"
    with rows_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(items):
        raise ValueError(f"plan has {len(items)} items but CSV has {len(rows)} rows")

    sidecars = fov_dir / "process_data" / "bench_session_sidecars"
    records: list[RawRecord] = []
    verified_phase_bytes = 0
    verified_sidecar_c = 0
    for row_index, (row, item) in enumerate(zip(rows, items)):
        if row["kind"] != item["kind"] or row["condition"] != item["condition"]:
            raise ValueError(f"plan/CSV mismatch at row {row_index}")
        phase = np.load(fov_dir / item["phase"])
        if phase.shape != (GRID_PX, GRID_PX):
            raise ValueError(f"phase {item['id']} has shape {phase.shape}")
        digest = array_sha256(phase)
        if digest != item["phase_sha256"]:
            raise ValueError(f"phase hash does not match plan for {item['id']}")
        verified_phase_bytes += 1

        sidecar_c = np.load(sidecars / f"bench_session__c_{row_index:04d}.npy")
        if not np.array_equal(phase, sidecar_c):
            raise ValueError(f"sidecar _c differs from phase file at row {row_index}")
        verified_sidecar_c += 1

        image = np.load(sidecars / f"bench_session__img_{row_index:04d}.npy")
        records.append(
            RawRecord(
                row=row_index,
                item_id=str(item["id"]),
                kind=str(item["kind"]),
                condition=str(item["condition"]),
                phase_sha256=digest,
                phase=np.asarray(phase, dtype=np.float32),
                unit_image=unit_energy(image),
                target=item.get("target"),
                variant=item.get("variant"),
                noll=int(item["noll"]) if item.get("noll") is not None else None,
                sign=item.get("sign"),
            )
        )

    samples = build_phase_samples(records)
    info = {
        "plan_sha256": plan.get("plan_sha256"),
        "records": len(records),
        "unique_phases": len(samples),
        "verified_phase_bytes": verified_phase_bytes,
        "verified_sidecar_c": verified_sidecar_c,
        "split_counts": {
            name: sum(1 for sample in samples if sample.split == name)
            for name in ("train", "val", "test")
        },
    }
    return samples, info


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _as_float64(image: np.ndarray) -> np.ndarray:
    return np.asarray(image, dtype=np.float64)


def nrmse(prediction: np.ndarray, target: np.ndarray) -> float:
    """L2 relative error ``||pred - target|| / ||target||``."""

    pred = _as_float64(prediction)
    tgt = _as_float64(target)
    denominator = float(np.linalg.norm(tgt))
    if denominator <= 0.0:
        raise ValueError("target image has zero norm")
    return float(np.linalg.norm(pred - tgt) / denominator)


def pearson(prediction: np.ndarray, target: np.ndarray) -> float:
    """Pearson correlation coefficient between flattened images."""

    pred = _as_float64(prediction).ravel()
    tgt = _as_float64(target).ravel()
    pred_c = pred - pred.mean()
    tgt_c = tgt - tgt.mean()
    denom = float(np.linalg.norm(pred_c) * np.linalg.norm(tgt_c))
    if denom <= 0.0:
        return 1.0 if np.allclose(pred, tgt) else 0.0
    return float(np.dot(pred_c, tgt_c) / denom)


def centroid(image: np.ndarray) -> tuple[float, float]:
    """Intensity-weighted ``(x, y)`` centroid in pixel coordinates."""

    data = _as_float64(image)
    total = float(data.sum())
    if total <= 0.0:
        raise ValueError("image has non-positive sum")
    height, width = data.shape
    ys = np.arange(height, dtype=np.float64)[:, None]
    xs = np.arange(width, dtype=np.float64)[None, :]
    return float((data * xs).sum() / total), float((data * ys).sum() / total)


def centroid_error(prediction: np.ndarray, target: np.ndarray) -> float:
    """Euclidean distance between intensity centroids in CCD pixels."""

    px, py = centroid(prediction)
    tx, ty = centroid(target)
    return float(math.hypot(px - tx, py - ty))


def ssim(prediction: np.ndarray, target: np.ndarray) -> float:
    """Gaussian-window SSIM on the target-peak-normalised images.

    Both images are divided by the target peak before the comparison so the
    structural term is not dominated by the unit-energy dynamic range.
    """

    pred = _as_float64(prediction)
    tgt = _as_float64(target)
    peak = float(tgt.max())
    if peak <= 0.0:
        peak = 1.0
    x = pred / peak
    y = tgt / peak
    sigma = 1.5
    truncate = 3.5
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = gaussian_filter(x, sigma=sigma, truncate=truncate)
    mu_y = gaussian_filter(y, sigma=sigma, truncate=truncate)
    sigma_x = gaussian_filter(x * x, sigma=sigma, truncate=truncate) - mu_x * mu_x
    sigma_y = gaussian_filter(y * y, sigma=sigma, truncate=truncate) - mu_y * mu_y
    sigma_xy = gaussian_filter(x * y, sigma=sigma, truncate=truncate) - mu_x * mu_y
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(np.mean(numerator / denominator))


def phase_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """All four per-phase metrics in one dict."""

    return {
        "nrmse": nrmse(prediction, target),
        "pearson": pearson(prediction, target),
        "centroid_px": centroid_error(prediction, target),
        "ssim": ssim(prediction, target),
    }


def _mean_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        raise ValueError("cannot average empty metric rows")
    keys = ("nrmse", "pearson", "centroid_px", "ssim")
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def score_predictions(
    predictions: torch.Tensor,
    sample_indices: list[int],
    samples: list[PhaseSample],
) -> dict[str, Any]:
    """Compute per-phase, macro and by-family metrics for one split."""

    per_phase: list[dict[str, Any]] = []
    for position, sample_index in enumerate(sample_indices):
        sample = samples[sample_index]
        pred = predictions[position, 0].detach().cpu().numpy()
        row: dict[str, Any] = {
            "id": sample.sample_id,
            "family": sample.family,
            "phase_sha256": sample.phase_sha256,
            **phase_metrics(pred, sample.target),
        }
        per_phase.append(row)

    families = sorted({row["family"] for row in per_phase})
    by_family = {
        family: _mean_metrics([row for row in per_phase if row["family"] == family])
        for family in families
    }
    return {
        "n_phases": len(per_phase),
        "macro": _mean_metrics(per_phase),
        "by_family": by_family,
        "per_phase": per_phase,
    }


# ---------------------------------------------------------------------------
# Physics leg and CNN correction
# ---------------------------------------------------------------------------


def session_sim_config(session_path: Path) -> Sim2fConfig:
    """Rebuild the recorded session's :class:`Sim2fConfig` from its bench block."""

    session = json.loads(Path(session_path).read_text(encoding="utf-8"))
    return _sim_config_from_bench(session["bench"])


def build_physics(session_path: Path, device: str = "cpu") -> Sim2f:
    """Unfitted Sim2f on the recorded session geometry (detector off at call)."""

    return Sim2f(session_sim_config(session_path), device=device, dtype=torch.float32)


@torch.no_grad()
def physics_unit_frames(
    sim: Sim2f,
    phases: torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    """Run ``Sim2f`` with ``detector=False`` and normalise each frame to unit sum."""

    if phases.ndim == 2:
        phases = phases.unsqueeze(0)
    frames = sim.forward(phases.to(device), detector=False)
    if frames.ndim == 3:
        frames = frames.unsqueeze(1)
    totals = frames.flatten(1).sum(dim=1).view(-1, 1, 1, 1).clamp_min(1e-12)
    return frames / totals


class EmbeddedForwardCNN(nn.Module):
    """Lightweight U-Net style CNN predicting a residual on the physics frame.

    Input channels are the peak-normalised physics frame, ``sin(phase)`` and
    ``cos(phase)``.  No measured frame is accepted by :meth:`forward`.  The
    downsampling stages give the residual a global receptive field (pedestal
    and spot relocation), skip connections keep the full-resolution detail,
    and the output layer is zero-initialised so an untrained model returns
    exactly the unit-energy physics prediction.  The final frame is
    non-negative and normalised to unit sum.
    """

    def __init__(self, channels: int = MODEL_CHANNELS) -> None:
        super().__init__()
        self.channels = int(channels)
        c = self.channels
        self.enc1 = nn.Sequential(nn.Conv2d(3, c, 3, padding=1), nn.GELU())
        self.enc2 = nn.Sequential(nn.Conv2d(c, 2 * c, 3, padding=1), nn.GELU())
        self.enc3 = nn.Sequential(nn.Conv2d(2 * c, 4 * c, 3, padding=1), nn.GELU())
        self.enc4 = nn.Sequential(nn.Conv2d(4 * c, 4 * c, 3, padding=1), nn.GELU())
        self.dec3 = nn.Sequential(nn.Conv2d(8 * c, 2 * c, 3, padding=1), nn.GELU())
        self.dec2 = nn.Sequential(nn.Conv2d(4 * c, c, 3, padding=1), nn.GELU())
        self.dec1 = nn.Sequential(nn.Conv2d(2 * c, c, 3, padding=1), nn.GELU())
        self.out_conv = nn.Conv2d(c, 1, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, physics_unit: torch.Tensor, phase_rad: torch.Tensor) -> torch.Tensor:
        """Return the corrected unit-energy frame from physics + phase only."""

        if physics_unit.ndim != 4 or physics_unit.shape[1] != 1:
            raise ValueError("physics_unit must be (B, 1, H, W)")
        if phase_rad.ndim != 3 or phase_rad.shape[0] != physics_unit.shape[0]:
            raise ValueError("phase_rad must be (B, grid, grid)")
        peak = physics_unit.flatten(1).amax(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
        physics_norm = physics_unit / peak
        sin_phase = torch.sin(phase_rad).unsqueeze(1)
        cos_phase = torch.cos(phase_rad).unsqueeze(1)
        target_size = physics_unit.shape[-2:]
        if tuple(sin_phase.shape[-2:]) != tuple(target_size):
            sin_phase = F.interpolate(
                sin_phase, size=target_size, mode="bilinear", align_corners=False
            )
            cos_phase = F.interpolate(
                cos_phase, size=target_size, mode="bilinear", align_corners=False
            )
        inputs = torch.cat([physics_norm, sin_phase, cos_phase], dim=1)

        e1 = self.enc1(inputs)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))
        u3 = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        h3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(h3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        h2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(h2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        h1 = self.dec1(torch.cat([u1, e1], dim=1))

        delta = self.out_conv(h1)
        corrected = torch.relu(physics_unit + peak * delta)
        totals = corrected.flatten(1).sum(dim=1).view(-1, 1, 1, 1).clamp_min(1e-12)
        return corrected / totals


def model_metadata(model: EmbeddedForwardCNN) -> dict[str, Any]:
    """Architecture description stored next to the state dict."""

    return {
        "architecture": MODEL_ARCHITECTURE,
        "channels": model.channels,
        "input_channels": 3,
        "input": "peak-normalised physics unit frame + sin(phase) + cos(phase)",
        "output": "unit-energy corrected frame",
    }


def build_model(metadata: dict[str, Any] | None = None) -> EmbeddedForwardCNN:
    """Construct the CNN from saved metadata (or defaults)."""

    meta = metadata or {}
    architecture = str(meta.get("architecture", MODEL_ARCHITECTURE))
    if architecture != MODEL_ARCHITECTURE:
        raise ValueError(f"unsupported model architecture: {architecture!r}")
    channels = int(meta.get("channels", MODEL_CHANNELS))
    return EmbeddedForwardCNN(channels=channels)


def save_model(path: Path, model: EmbeddedForwardCNN, extra: dict[str, Any] | None = None) -> None:
    """Write a standalone-reloadable checkpoint (architecture + state dict)."""

    payload: dict[str, Any] = {
        "schema": SCHEMA_WEIGHTS,
        "model": model_metadata(model),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_model(path: Path, device: str = "cpu") -> EmbeddedForwardCNN:
    """Reload the CNN from a checkpoint without needing training artifacts."""

    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"not an embedded forward checkpoint: {path}")
    model = build_model(payload.get("model"))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def infer_phase(
    model: EmbeddedForwardCNN,
    sim: Sim2f,
    phase: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Phase-only inference entry: phase radians -> corrected unit frame."""

    phase_array = np.asarray(phase, dtype=np.float32)
    if phase_array.shape != (GRID_PX, GRID_PX):
        raise ValueError(f"expected phase shape {(GRID_PX, GRID_PX)}, got {phase_array.shape}")
    model.eval()
    phase_tensor = torch.from_numpy(phase_array)[None]
    physics = physics_unit_frames(sim, phase_tensor, device=device)
    corrected = model(physics, phase_tensor.to(device))
    return corrected[0, 0].detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


def _tensor_nrmse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    diff = prediction - target
    numerator = diff.flatten(1).norm(dim=1)
    denominator = target.flatten(1).norm(dim=1).clamp_min(1e-12)
    return float((numerator / denominator).mean().item())


def _indices_by_split(samples: list[PhaseSample]) -> dict[str, list[int]]:
    return {
        name: [index for index, sample in enumerate(samples) if sample.split == name]
        for name in ("train", "val", "test")
    }


def train_experiment(
    fov_dir: Path = DEFAULT_FOV_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    epochs: int = DEFAULT_EPOCHS,
    seed: int = DEFAULT_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    device: str = "cpu",
    calibration_dir: Path = DEFAULT_CALIB_DIR,
) -> dict[str, Any]:
    """Run the offline embedded-forward training and one-shot test evaluation."""

    fov_dir = Path(fov_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    samples, load_info = load_unique_samples(fov_dir)
    splits = _indices_by_split(samples)
    logger.info(
        "Loaded {} records -> {} unique phases; split train/val/test = {}/{}/{}",
        load_info["records"],
        load_info["unique_phases"],
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )
    if load_info["unique_phases"] != 49:
        raise ValueError(f"expected 49 unique phases, got {load_info['unique_phases']}")
    if [len(splits[name]) for name in ("train", "val", "test")] != [29, 10, 10]:
        raise ValueError(f"unexpected split sizes: { {k: len(v) for k, v in splits.items()} }")

    session_path = fov_dir / "session.json"
    sim = build_physics(session_path, device=device)

    phases_np = np.stack([sample.phase for sample in samples], axis=0)
    targets_np = np.stack([sample.target for sample in samples], axis=0)
    phases_t = torch.from_numpy(phases_np)
    targets_t = torch.from_numpy(targets_np).unsqueeze(1)

    physics_t = physics_unit_frames(sim, phases_t, device=device).detach().cpu()
    physics_t = physics_t / physics_t.flatten(1).sum(dim=1).view(-1, 1, 1, 1).clamp_min(1e-12)

    split_payload = {
        "schema": SCHEMA_SPLIT,
        "seed": seed,
        "source": {
            "fov_dir": str(fov_dir),
            "plan_sha256": load_info["plan_sha256"],
            "records": load_info["records"],
            "unique_phases": load_info["unique_phases"],
            "verified_phase_bytes": load_info["verified_phase_bytes"],
            "verified_sidecar_c": load_info["verified_sidecar_c"],
            "target_normalisation": "unit energy (sum=1) per image, then per-phase mean",
            "one_phase_one_vote": True,
        },
        "physics": {
            "source": "uncalibrated_session_geometry_sim2f",
            "detector": False,
            "calibration_used": False,
            "calibration_dir_present": Path(calibration_dir).exists(),
            "fallback_reason": (
                "recorded calibration training phases overlap held-out phases "
                "(byte-level intersection reported as 46 phase kinds); external "
                "calibration weights are forbidden, so unfitted Sim2f on session "
                "geometry is used"
            ),
        },
        "rules": {
            "zero_phase": "train only",
            "calib_screen": "sorted by id: 0-15 train, 16-19 val, 20-23 test",
            "probe": "Noll 4-7 train, 8-9 val, 10-11 test",
            "shape_nonzero": "ring/cross train, frame val, two_spot/two_spot_wide test",
        },
        "counts": {
            "unique_phases": len(samples),
            "splits": {name: len(splits[name]) for name in ("train", "val", "test")},
        },
        "samples": [sample.metadata() for sample in samples],
    }
    split_path = out_dir / "split.json"
    split_path.write_text(json.dumps(split_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    zero_indices = [i for i in splits["train"] if samples[i].family == "zero"]
    if len(zero_indices) != 1:
        raise ValueError(f"expected one zero-phase training sample, got {zero_indices}")
    flat_mean = targets_t[zero_indices[0]].clone()
    train_mean = targets_t[splits["train"]].mean(dim=0)
    train_mean = train_mean / train_mean.flatten(1).sum(dim=1).view(-1, 1, 1, 1).clamp_min(1e-12)

    def expanded(image: torch.Tensor, count: int) -> torch.Tensor:
        return image.expand(count, -1, -1, -1)

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    train_indices = splits["train"]
    val_indices = splits["val"]
    history: list[dict[str, Any]] = []
    best_val = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_indices), generator=generator).tolist()
        shuffled = [train_indices[i] for i in permutation]
        running_loss = 0.0
        seen = 0
        for start in range(0, len(shuffled), batch_size):
            batch_indices = shuffled[start:start + batch_size]
            batch_index_t = torch.tensor(batch_indices, dtype=torch.long)
            physics_batch = physics_t[batch_index_t].to(device)
            phase_batch = phases_t[batch_index_t].to(device)
            target_batch = targets_t[batch_index_t].to(device)
            prediction = model(physics_batch, phase_batch)
            per_sample = (
                (prediction - target_batch).flatten(1).pow(2).sum(dim=1)
                / target_batch.flatten(1).pow(2).sum(dim=1).clamp_min(1e-12)
            )
            loss = per_sample.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_indices)
            seen += len(batch_indices)

        model.eval()
        with torch.no_grad():
            val_index_t = torch.tensor(val_indices, dtype=torch.long)
            val_prediction = model(
                physics_t[val_index_t].to(device),
                phases_t[val_index_t].to(device),
            ).cpu()
            val_nrmse = _tensor_nrmse(val_prediction, targets_t[val_index_t])
        history.append(
            {
                "epoch": epoch,
                "train_loss_nrmse2": running_loss / max(1, seen),
                "val_macro_nrmse": val_nrmse,
            }
        )
        if val_nrmse < best_val - 1e-12:
            best_val = val_nrmse
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            logger.info(
                "epoch {:3d}/{} train_nrmse2={:.5f} val_macro_nrmse={:.5f} best_epoch={}",
                epoch,
                epochs,
                running_loss / max(1, seen),
                val_nrmse,
                best_epoch,
            )

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()

    # Test is scored exactly once, after the best epoch was chosen on val.
    with torch.no_grad():
        val_index_t = torch.tensor(val_indices, dtype=torch.long)
        test_indices = splits["test"]
        test_index_t = torch.tensor(test_indices, dtype=torch.long)
        cnn_val = model(
            physics_t[val_index_t].to(device), phases_t[val_index_t].to(device)
        ).cpu()
        cnn_test = model(
            physics_t[test_index_t].to(device), phases_t[test_index_t].to(device)
        ).cpu()

    evaluations = {
        "train_flat_mean": {
            "val": score_predictions(expanded(flat_mean, len(val_indices)), val_indices, samples),
            "test": score_predictions(expanded(flat_mean, len(test_indices)), test_indices, samples),
        },
        "train_mean": {
            "val": score_predictions(expanded(train_mean, len(val_indices)), val_indices, samples),
            "test": score_predictions(expanded(train_mean, len(test_indices)), test_indices, samples),
        },
        "physics": {
            "val": score_predictions(physics_t[val_indices], val_indices, samples),
            "test": score_predictions(physics_t[test_indices], test_indices, samples),
        },
        "cnn": {
            "val": score_predictions(cnn_val, val_indices, samples),
            "test": score_predictions(cnn_test, test_indices, samples),
        },
    }

    weights_path = out_dir / "weights.pt"
    save_model(
        weights_path,
        model,
        extra={
            "seed": seed,
            "selected_epoch": best_epoch,
            "val_macro_nrmse": best_val,
            "training": {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "weight_decay": weight_decay,
                "optimizer": "Adam",
                "loss": "per-sample squared NRMSE",
            },
        },
    )
    history_path = out_dir / "train_history.json"
    history_path.write_text(
        json.dumps(
            {
                "schema": "embedded_forward_history/v1",
                "seed": seed,
                "selection_metric": "val_macro_nrmse",
                "selected_epoch": best_epoch,
                "best_val_macro_nrmse": best_val,
                "epochs": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics_payload = {
        "schema": SCHEMA_METRICS,
        "seed": seed,
        "selection": {
            "metric": "val_macro_nrmse",
            "selected_epoch": best_epoch,
            "best_val_macro_nrmse": best_val,
            "epochs_run": epochs,
            "test_evaluated_once_after_selection": True,
        },
        "data": {
            **load_info,
            "split_rules": split_payload["rules"],
            "physics_source": split_payload["physics"]["source"],
            "calibration_used": False,
        },
        "metric_definitions": {
            "nrmse": "||pred-target||_2 / ||target||_2 on unit-energy frames",
            "pearson": "Pearson correlation of flattened frames",
            "centroid_px": "Euclidean distance of intensity centroids in CCD pixels",
            "ssim": "Gaussian-window (sigma=1.5, 11x11) SSIM after scaling both frames by target peak",
            "macro": "unweighted mean over unique phases (one phase, one vote)",
        },
        "methods": {
            "physics": "unfitted Sim2f on session geometry, detector=False, unit energy",
            "train_flat_mean": "training zero-phase average frame, repeated for every phase",
            "train_mean": "mean of all training unit frames, repeated for every phase",
            "cnn": "EmbeddedForwardCNN residual correction on physics + phase",
        },
        "metrics": evaluations,
        "artifacts": {
            "split": str(split_path),
            "weights": str(weights_path),
            "history": str(history_path),
        },
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Selected epoch {} (val macro NRMSE {:.5f}); test macro NRMSE: physics={:.5f} "
        "flat={:.5f} train_mean={:.5f} cnn={:.5f}",
        best_epoch,
        best_val,
        evaluations["physics"]["test"]["macro"]["nrmse"],
        evaluations["train_flat_mean"]["test"]["macro"]["nrmse"],
        evaluations["train_mean"]["test"]["macro"]["nrmse"],
        evaluations["cnn"]["test"]["macro"]["nrmse"],
    )
    return metrics_payload


def run_inference(
    phase_path: Path,
    weights_path: Path = DEFAULT_OUT_DIR / "weights.pt",
    session_path: Path = DEFAULT_FOV_DIR / "session.json",
    out_path: Path | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """Load weights + session geometry and infer from a single phase file."""

    phase = np.load(Path(phase_path))
    model = load_model(weights_path, device=device)
    sim = build_physics(session_path, device=device)
    prediction = infer_phase(model, sim, phase, device=device)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, prediction)
    return prediction


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="run the offline training experiment")
    train_parser.add_argument("--fov-dir", type=Path, default=DEFAULT_FOV_DIR)
    train_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    train_parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    train_parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    train_parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)

    infer_parser = subparsers.add_parser("infer", help="phase-only inference")
    infer_parser.add_argument("--phase", type=Path, required=True)
    infer_parser.add_argument("--weights", type=Path, default=DEFAULT_OUT_DIR / "weights.pt")
    infer_parser.add_argument("--session", type=Path, default=DEFAULT_FOV_DIR / "session.json")
    infer_parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "train":
        train_experiment(
            fov_dir=args.fov_dir,
            out_dir=args.out_dir,
            epochs=args.epochs,
            seed=args.seed,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        return 0
    if args.command == "infer":
        prediction = run_inference(
            phase_path=args.phase,
            weights_path=args.weights,
            session_path=args.session,
            out_path=args.out,
        )
        logger.info(
            "Inference complete: shape={} sum={:.6f} max={:.6f}",
            tuple(prediction.shape),
            float(prediction.sum()),
            float(prediction.max()),
        )
        return 0
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
