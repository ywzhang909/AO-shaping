"""Offline A5/A6 diagnostics on the archived 13-frame panel experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import zoom
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from jepa_weight_store import load_arm
from ml.jepa.bench.arms_a import ArmsAConfig
from ml.jepa.bench.bench_forward import BenchForward, BenchForwardConfig
from ml.jepa.bench.task_a import TaskAConfig, TaskAEnv
from ml.jepa.probe import predict
from ml.phase_retrieval import bench_physics as bp

ROOT = Path(__file__).resolve().parents[3]
CAPTURE = ROOT / "data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z"
WEIGHTS = ROOT / "report/shape_trials/jepa_offline_supplement_20261219/weights"
OUT = ROOT / "data/debug/jepa/sim2real_20261221/probe.json"
PROBES = ("half", "zern", "rand_lp", "rand_hp")


def restore(name: str, env: TaskAEnv) -> Any:
    manifest = json.loads((WEIGHTS / "manifest_seed0.json").read_text(encoding="utf8"))
    entry = next(w for w in manifest["weights"] if w["arm"] == name)
    path = WEIGHTS / f"{name}_seed0.bin"
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Weight digest mismatch for {name}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ArmsAConfig(**dict(saved["cfg"], device="cpu"))
    return load_arm(path, cfg, env)


def measured(
    config: dict[str, Any], size: int, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Common CCD axis and footprint. Subtract median dark before thresholding."""

    def read(stem: str) -> np.ndarray:
        return np.stack([np.load(p) for p in sorted(CAPTURE.glob(f"{stem}_*.npy"))])

    black = np.median(read("black"), axis=0)
    side = config["crop_side"]
    x, y = 1308, 1148
    # Pad beyond the sensor rather than wrapping or shifting the optical axis.
    frames = []
    for name in PROBES:
        data = np.maximum(read(name).mean(axis=0) - black - threshold, 0)
        crop = np.zeros((side, side))
        top, left = y - side // 2, x - side // 2
        visible = data[top : top + side, left : left + side]
        crop[: visible.shape[0], : visible.shape[1]] = visible
        frames.append(crop)
    counts = np.array([frame.sum() for frame in frames])
    if np.any(counts <= 0):
        raise ValueError("Empty probe after dark correction")
    return np.stack(
        [BenchForward._frozen_crop(f, crop_side=side, grid=size) for f in frames]
    ), counts


def phases(config: dict[str, Any], n: int, radius: float) -> np.ndarray:
    """Sample the actual panel codes at fixed physical coordinates, keeping wraps intact."""
    info = config["slm"]
    offsets = ((np.arange(n) + 0.5) / n * 2 - 1) * radius
    y, x = [
        np.rint(info[f"pupil_center_{axis}"] + offsets).astype(int) for axis in "yx"
    ]
    panels = []
    for name in PROBES:
        panel = np.load(CAPTURE / "panels" / f"{name}.npy")
        patch = panel[
            np.ix_(y.clip(0, panel.shape[0] - 1), x.clip(0, panel.shape[1] - 1))
        ]
        codes = np.where((y[:, None] >= 0) & (y[:, None] < panel.shape[0]), patch, 0)
        radians = codes.astype(float) * (2 * np.pi / info["two_pi_grayscale"])
        panels.append(np.angle(np.exp(1j * radians)))
    return np.stack(panels)


def transition(
    model: Any, observations: torch.Tensor, actions: torch.Tensor
) -> dict[str, Any]:
    """One common starting frame, with identity, zero-action and wrong-action controls."""
    start = model.encode(observations[:1]).expand(len(actions), -1)
    target = model.target_latent(observations[1:])
    result = {}
    for key, latent in [
        ("action", model.predict(start, actions)),
        ("zero", model.predict(start, torch.zeros_like(actions))),
        ("permuted", model.predict(start, actions.roll(1, 0))),
        ("identity", start),
    ]:
        result[key] = (latent - target).double().square().mean(1).tolist()
    result["target_spread"] = float(target.double().var(0, unbiased=False).mean())
    return result


def representation(a5: Any, a6: Any, obs: torch.Tensor) -> dict[str, np.ndarray]:
    coeff = predict(a5.probe, obs).numpy() * a5.scale
    return {
        "A5": np.clip(coeff, a5.coeff_lo, a5.coeff_hi),
        "A6": a6.model.encode(obs).numpy(),
    }


@torch.inference_mode()
def run() -> dict[str, Any]:
    torch.set_num_threads(2)
    config = json.loads((CAPTURE / "config.json").read_text(encoding="utf8"))
    env = TaskAEnv(TaskAConfig(n_train=1, n_val=1, n_test=1), device="cpu")
    a5 = restore("A5_jepa_probe", env)
    a6 = restore("A6_jepa_world_model", env)
    size = env.sim.ccd_px
    pupil = phases(config, env.sim.grid, config["slm"]["pupil_radius"])
    # Half is constant within the pupil. Remove piston before projecting the three commands.
    mask = a6.mask_np.astype(bool)
    samples = pupil[1:, mask]
    samples = samples - samples.mean(1, keepdims=True)
    design = a6.basis[:, mask].T.astype(float)
    design -= design.mean(0)
    coeffs = np.linalg.lstsq(design, samples.T, rcond=None)[0].T
    residual = np.linalg.norm(samples - coeffs @ design.T, axis=1) / np.linalg.norm(
        samples, axis=1
    )
    actions = torch.tensor(coeffs, dtype=torch.float32)
    simulated = env.observe(
        env.frames(
            np.tensordot(
                np.vstack([np.zeros_like(coeffs[:1]), coeffs]).astype("f"),
                a6.basis,
                axes=1,
            )
        )
    )
    out = {
        "probes": PROBES,
        "actions": coeffs.tolist(),
        "relative_residual": residual.tolist(),
        "native": transition(a6.model, simulated, actions),
        "reference": {},
        "measured": {},
    }
    variants = {"native": simulated}
    panel = phases(config, size, config["slm"]["panel_w"] / 2)
    for label, radius in [("frozen", None), ("bench262", 262), ("bench235", 235)]:
        cfg = (
            BenchForwardConfig()
            if radius is None
            else BenchForwardConfig(
                gate_pupil_radius_px=radius,
                encode=bp.EncodeMode.LINEAR1023,
                camera=bp.CameraModel(grid_out=size),
                defocus_diopter=0.559,
            )
        )
        forward = BenchForward(cfg, grid=size)
        images = np.stack(
            [forward.forecast_fourier(p, crop_side=config["crop_side"]) for p in panel]
        )
        variants[label] = env.observe(torch.tensor(images[:, None]))
    for label, obs in variants.items():
        out["reference"][label] = {
            k: pdist(v).tolist() for k, v in representation(a5, a6, obs).items()
        }
    for threshold in (8, 0):
        frames, counts = measured(config, size, threshold)
        obs = env.observe(torch.tensor(frames[:, None]))
        distances = {
            k: pdist(v).tolist() for k, v in representation(a5, a6, obs).items()
        }
        correlations = {
            label: {
                k: float(spearmanr(d, ref[k]).statistic) for k, d in distances.items()
            }
            for label, ref in out["reference"].items()
        }
        out["measured"][str(threshold)] = {
            "counts": counts.tolist(),
            "distances": distances,
            "spearman": correlations,
            "transition": transition(a6.model, obs, actions),
        }
    return out


if __name__ == "__main__":
    result = run()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(OUT)
