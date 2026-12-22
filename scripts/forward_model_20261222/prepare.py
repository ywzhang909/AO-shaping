"""按冻结划分把重复帧合成为唯一图样样本，并生成冻结仿真源。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.forward_model_20261222 import models as M
from scripts.forward_model_20261222 import run_meta
from scripts.forward_model_20261222 import splits

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "debug" / "forward_model_20261222"
OUT = WORK / "dataset"
SIM_SEED = 20261222
SIM_COUNT = 256


def unique_frames(domain: str, indices: list[int], data: np.lib.npyio.NpzFile, meta: dict[str, Any], *, group_field: str = "gray_sha256") -> dict[str, np.ndarray]:
    """Average repeat frames within each unique command in ``indices``."""
    records = [meta[domain]["records"][i] for i in indices]
    grouped: dict[str, list[int]] = defaultdict(list)
    for local, rec in enumerate(records):
        grouped[str(rec[group_field])].append(indices[local])
    phase_pupil = np.stack([data[f"{domain}_phase_pupil"][idxs].mean(0) for idxs in grouped.values()])
    phase_full = np.stack([data[f"{domain}_phase_full"][idxs].mean(0) for idxs in grouped.values()])
    image = np.stack([data[f"{domain}_image"][idxs].mean(0) for idxs in grouped.values()])
    exposure = np.array([float(records[indices.index(idxs[0])]["exposure_ms"]) for idxs in grouped.values()], dtype=np.float32)
    keys = sorted(grouped)
    return {
        "phase_pupil": phase_pupil.astype(np.float32),
        "phase_full": phase_full.astype(np.float32),
        "image": image.astype(np.float32),
        "exposure_ms": exposure,
        "keys": np.array(keys),
    }


def holdout_samples(data: np.lib.npyio.NpzFile, meta: dict[str, Any], holdout: dict[str, list[int]]) -> dict[str, np.ndarray]:
    """Average the 6 frames of each of the 30 independent holdout patterns."""
    ids = sorted(int(k) for k in holdout)
    phase = np.stack([data["A_phase_pupil"][holdout[str(i)][0]] for i in ids])
    full = np.stack([data["A_phase_full"][holdout[str(i)][0]] for i in ids])
    image = np.stack([data["A_image"][holdout[str(i)]].mean(0) for i in ids])
    half_a = np.stack([data["A_image"][holdout[str(i)][:3]].mean(0) for i in ids])
    half_b = np.stack([data["A_image"][holdout[str(i)][3:]].mean(0) for i in ids])
    exposure = np.array([float(meta["A"]["records"][holdout[str(i)][0]]["exposure_ms"]) for i in ids], dtype=np.float32)
    return {
        "phase_pupil": phase.astype(np.float32),
        "phase_full": full.astype(np.float32),
        "image": image.astype(np.float32),
        "half_a": half_a.astype(np.float32),
        "half_b": half_b.astype(np.float32),
        "exposure_ms": exposure,
        "probe_ids": np.array(ids),
    }


def _zernike_like(rng: np.random.Generator, size: int, count: int) -> np.ndarray:
    """Random low-order radial/angular polynomial phases on the pupil grid."""
    coord = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coord, coord, indexing="ij")
    r = np.hypot(yy, xx)
    theta = np.arctan2(yy, xx)
    out = []
    for _ in range(count):
        field = np.zeros((size, size), dtype=np.float32)
        for n, m in ((2, 0), (2, 2), (3, 1), (3, 3), (4, 0), (4, 2), (4, 4)):
            coeff = float(rng.uniform(-0.08, 0.08))
            radial = r**n
            angular = np.cos(m * theta) if m % 2 == 0 else np.sin(m * theta)
            field += coeff * radial * angular
        out.append(field)
    return np.stack(out)


def simulation_source(count: int = SIM_COUNT, seed: int = SIM_SEED) -> dict[str, np.ndarray]:
    """Generate frozen simulation pairs using the same Fourier physics primitive."""
    rng = np.random.default_rng(seed)
    zernike = _zernike_like(rng, 128, count // 2)
    coord = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
    yy, xx = np.meshgrid(coord, coord, indexing="ij")
    gratings = []
    for _ in range(count - count // 2):
        kx = float(rng.uniform(2.0, 12.0))
        ky = float(rng.uniform(-6.0, 6.0))
        amp = float(rng.uniform(0.02, 0.25))
        gratings.append(amp * np.sin(kx * xx + ky * yy))
    phase = np.concatenate((zernike, np.stack(gratings))).astype(np.float32)
    # Nominal simulation ground truth has a small parameter offset from the bench P model.
    sim_physics = M.PhysicsForward(learnable=True)
    with torch.no_grad():
        sim_physics.phase_gain.fill_(1.1)
        sim_physics.defocus.fill_(0.15)
        sim_physics.psf_log_sigma.fill_(float(np.log(1.2)))
        sim_physics.alpha_raw.fill_(float(np.log(0.25 / 0.75)))
        tgt = sim_physics(torch.as_tensor(phase), torch.full((count,), 0.02)).numpy()
    rng_noise = np.random.default_rng(seed + 1)
    noise = 1.0 + rng_noise.normal(0.0, 0.01, size=tgt.shape)
    tgt = np.clip(tgt * noise, 1e-8, None)
    tgt = tgt / tgt.sum(axis=(-2, -1), keepdims=True)
    phase_full = torch.nn.functional.interpolate(
        torch.from_numpy(phase)[:, None],
        size=(96, 128),
        mode="bilinear",
        align_corners=False,
    )[:, 0].numpy().astype(np.float32)
    return {
        "phase_pupil": phase,
        "phase_full": phase_full,
        "image": tgt.astype(np.float32),
        "exposure_ms": np.full((count,), 0.02, dtype=np.float32),
        "probe_ids": np.arange(count),
    }


def main() -> None:
    """Write averaged unique samples for all domains plus the frozen simulation source."""
    meta = splits.load_meta()
    s = splits.build(meta)
    data = np.load(OUT / "dataset.npz")
    payload: dict[str, Any] = {
        "holdout": holdout_samples(data, meta, s["holdout"]),
        "sim": simulation_source(),
    }
    for domain in "ABCD":
        payload[f"{domain}_train"] = unique_frames(domain, s[f"{domain}_train"], data, meta)
        if domain != "A":
            payload[f"{domain}_test"] = unique_frames(domain, s[f"{domain}_test"], data, meta)
    payload["A_val"] = unique_frames("A", s["A_val"], data, meta)
    arrays: dict[str, np.ndarray] = {}
    counts: dict[str, Any] = {
        **run_meta.record(OUT / "samples.npz", OUT / "samples_meta.json"),
        "sim_seed": SIM_SEED,
        "domains": {},
    }
    for name, group in payload.items():
        for key, value in group.items():
            arrays[f"{name}__{key}"] = value
        counts["domains"][name] = {k: (len(v) if hasattr(v, "__len__") else v) for k, v in group.items()}
    np.savez_compressed(OUT / "samples.npz", **arrays)
    (OUT / "samples_meta.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, group in payload.items():
        print(f"{name}: {len(group['image'])} unique samples")
    print(f"written: {OUT / 'samples.npz'}")


if __name__ == "__main__":
    main()
