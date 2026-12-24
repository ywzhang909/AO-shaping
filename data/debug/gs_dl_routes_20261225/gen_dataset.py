"""Generate the offline synthetic datasets for the GS/DL routes benchmark.

Outputs ``dataset/<split>.npz`` plus ``dataset/meta.json``.  Splits are defined
by *shape family* (seen vs unseen) and *aberration strength* (seen vs OOD), never
by pixel-level random splitting.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from bench import (
    CONFIG_PATH,
    DATASET_DIR,
    OpticalSystem,
    aberration_screen,
    derive_seed,
    load_config,
    resolve_device,
    shape_mask,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

SPLITS = ("train", "val", "test_id", "test_ood_shape", "test_ood_strength")


def _chunked_gs(system: OpticalSystem, intensities: torch.Tensor, iters: int, seed: int,
                chunk: int = 64) -> torch.Tensor:
    out = torch.empty_like(intensities, dtype=torch.float32)
    for start in range(0, intensities.shape[0], chunk):
        stop = min(start + chunk, intensities.shape[0])
        out[start:stop] = system.gs_random(intensities[start:stop], iters=iters, seed=seed)
    return out


def _chunked_intensity(system: OpticalSystem, phases: torch.Tensor, chunk: int = 64) -> np.ndarray:
    chunks = []
    for start in range(0, phases.shape[0], chunk):
        with torch.no_grad():
            chunks.append(system.intensity(phases[start:start + chunk]).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def build_split(system: OpticalSystem, config: dict, split_name: str) -> dict:
    cfg_splits = config["splits"]
    spec = cfg_splits["sets"][split_name]
    shapes = (cfg_splits["seen_shapes"] if spec["shapes"] == "seen"
              else cfg_splits["unseen_shapes"])
    strengths = (cfg_splits["seen_strengths"] if spec["strengths"] == "seen"
                 else [cfg_splits["ood_strength"]])
    families = cfg_splits["phase_families"]
    n_variants = int(spec["variants"])
    n_aberr = int(spec["aberr_seeds"])
    master = int(config["seed"])
    n = system.n
    mask_bool = system.mask_bool.cpu().numpy()

    # 1) targets: one per (shape, variant)
    targets = []
    shape_names = []
    variant_ids = []
    for shape in shapes:
        for variant in range(n_variants):
            rng = np.random.default_rng(derive_seed(master, "shape", split_name, shape, variant))
            target = shape_mask(shape, rng, n)
            try:
                ShapeObjective(target)
            except ValueError as exc:
                raise RuntimeError(
                    f"invalid shape target for {split_name}/{shape}/variant {variant}: {exc}"
                ) from exc
            targets.append(target)
            shape_names.append(shape)
            variant_ids.append(variant)
    targets_arr = np.stack(targets).astype(np.float32)
    t_targets = torch.as_tensor(targets_arr, device=system.device)
    t0 = time.time()
    phi_cmd = _chunked_gs(
        system, t_targets, config["signal_generation"]["command_gs_iters"],
        derive_seed(master, "cmd_gs", split_name),
    )
    print(f"[{split_name}] command GS for {len(targets_arr)} targets: {time.time() - t0:.1f}s")

    # 2) samples: target x family x strength x aberr_seed
    sample_targets, sample_shapes, sample_families = [], [], []
    sample_strengths, sample_variants, sample_seeds, sample_phi_true = [], [], [], []
    for ti, target in enumerate(targets_arr):
        for family in families:
            for strength in strengths:
                for aberr_seed in range(n_aberr):
                    rng_ab = np.random.default_rng(
                        derive_seed(master, "aberr", split_name, shape_names[ti],
                                    variant_ids[ti], family, f"{strength:.3f}", aberr_seed)
                    )
                    ab = aberration_screen(family, float(strength), rng_ab, mask_bool)
                    phi_true = (phi_cmd[ti].detach().cpu().numpy() + ab) * mask_bool
                    sample_targets.append(target)
                    sample_shapes.append(shape_names[ti])
                    sample_families.append(family)
                    sample_strengths.append(float(strength))
                    sample_variants.append(variant_ids[ti])
                    sample_seeds.append(aberr_seed)
                    sample_phi_true.append(phi_true.astype(np.float32))
    phi_true_arr = np.stack(sample_phi_true).astype(np.float32)
    targets_rep = np.stack(sample_targets).astype(np.float32)

    t0 = time.time()
    t_phi = torch.as_tensor(phi_true_arr, device=system.device)
    i_meas = _chunked_intensity(system, t_phi)
    sums = i_meas.sum(axis=(1, 2), keepdims=True).clip(min=1e-12)
    i_meas = (i_meas / sums).astype(np.float32)
    print(f"[{split_name}] forward for {len(phi_true_arr)} samples: {time.time() - t0:.1f}s")

    # 3) GS labels from the measured intensity (what DD is trained to imitate)
    t0 = time.time()
    t_meas = torch.as_tensor(i_meas, device=system.device)
    phi_label = _chunked_gs(
        system, t_meas, config["signal_generation"]["label_gs_iters"],
        derive_seed(master, "label_gs", split_name),
    ).detach().cpu().numpy().astype(np.float32)
    print(f"[{split_name}] label GS for {len(i_meas)} samples: {time.time() - t0:.1f}s")

    return {
        "I_meas": i_meas,
        "phi_label": phi_label,
        "phi_true": phi_true_arr,
        "targets": targets_rep,
        "shape": np.asarray(sample_shapes),
        "phase_family": np.asarray(sample_families),
        "strength": np.asarray(sample_strengths, dtype=np.float32),
        "variant": np.asarray(sample_variants, dtype=np.int32),
        "aberr_seed": np.asarray(sample_seeds, dtype=np.int32),
    }


def main() -> None:
    config = load_config()
    device = resolve_device(config["device"])
    system = OpticalSystem(config, device)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device={device} grid={system.n} pupil_px={system.pupil_pixels} "
          f"pupil_energy={system.pupil_energy:.3f}")

    meta: dict = {
        "config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "splits": {},
    }
    for split_name in SPLITS:
        t0 = time.time()
        split = build_split(system, config, split_name)
        path = DATASET_DIR / f"{split_name}.npz"
        np.savez(path, **split)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        meta["splits"][split_name] = {
            "path": str(path.relative_to(DATASET_DIR.parent)),
            "samples": int(split["I_meas"].shape[0]),
            "shapes": sorted(set(split["shape"].tolist())),
            "phase_families": sorted(set(split["phase_family"].tolist())),
            "strengths": sorted({float(v) for v in split["strength"].tolist()}),
            "sha256": digest,
        }
        print(f"[{split_name}] wrote {path.name}: {split['I_meas'].shape[0]} samples "
              f"in {time.time() - t0:.1f}s")
    with open(DATASET_DIR / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    print("meta written:", DATASET_DIR / "meta.json")


if __name__ == "__main__":
    main()
