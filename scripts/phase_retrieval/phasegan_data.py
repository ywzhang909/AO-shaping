"""Shared PhaseGAN (X-ray near-field) loading utilities for issue #270.

Data stay read-only under
``data/debug/yan2026_phase_retrieval/datasets/PhaseGAN_data``. Manifests
list every file with its SHA-256 and a status flag.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "debug" / "yan2026_phase_retrieval"
PHASEGAN_ROOT = DATA_ROOT / "datasets" / "PhaseGAN_data"
OUT_ROOT = DATA_ROOT / "repro"
UPSTREAM_ROOT = DATA_ROOT / "upstream" / "FourierGSNet"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_files(split: str, *, use_all_readable: bool = True) -> list[Path]:
    """Return ordered h5 files for ``train`` (240) or ``test`` (100).

    The frozen test manifest currently marks the first three files as
    ``skip`` from an earlier partial download check, although the files are
    present, readable and hash-distinct from the training set. When
    ``use_all_readable`` is true (default, matching the frozen 100-sample
    test protocol) every readable file is returned; the skipped-entry fact is
    recorded in the evaluation output metadata instead of silently dropping
    three of the 100 frozen test samples.
    """
    manifest = json.loads(
        (DATA_ROOT / "datasets" / f"phasegan_manifest_{split}.json").read_text(
            encoding="utf-8"
        )
    )
    base = PHASEGAN_ROOT / "test" if split == "test" else PHASEGAN_ROOT
    paths: list[Path] = []
    for name in manifest:
        p = base / name
        if not p.exists():
            continue
        if not use_all_readable and manifest[name].get("status") != "ok":
            continue
        paths.append(p)
    return paths


@dataclass
class PhaseGanArrays:
    intensity: torch.Tensor  # (N, 256, 256) float32
    real: torch.Tensor
    imag: torch.Tensor

    @property
    def phase(self) -> torch.Tensor:
        return torch.atan2(self.imag, self.real)


def load_split(
    split: str, *, limit: int | None = None, device: str | torch.device = "cpu"
) -> PhaseGanArrays:
    paths = manifest_files(split)
    if limit is not None:
        paths = paths[: int(limit)]
    n = len(paths)
    intensity = np.empty((n, 256, 256), dtype=np.float32)
    real = np.empty((n, 256, 256), dtype=np.float32)
    imag = np.empty((n, 256, 256), dtype=np.float32)
    for i, path in enumerate(paths):
        with h5py.File(path, "r") as handle:
            intensity[i] = handle["ph/intensity"][:].astype(np.float32)
            real[i] = handle["ph/real"][:].astype(np.float32)
            imag[i] = handle["ph/imag"][:].astype(np.float32)
    dev = torch.device(device)
    return PhaseGanArrays(
        intensity=torch.as_tensor(intensity, device=dev),
        real=torch.as_tensor(real, device=dev),
        imag=torch.as_tensor(imag, device=dev),
    )


def dataset_hashes(split: str) -> dict[str, dict[str, str | int]]:
    manifest = json.loads(
        (DATA_ROOT / "datasets" / f"phasegan_manifest_{split}.json").read_text(
            encoding="utf-8"
        )
    )
    base = PHASEGAN_ROOT / "test" if split == "test" else PHASEGAN_ROOT
    out: dict[str, dict[str, str | int]] = {}
    for name, meta in manifest.items():
        p = base / name
        out[name] = {
            "sha256": meta.get("sha256"),
            "status": meta.get("status"),
            "size": p.stat().st_size if p.exists() else -1,
        }
    return out
