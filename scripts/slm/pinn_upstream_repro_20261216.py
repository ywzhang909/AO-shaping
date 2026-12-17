"""Independent reproduction of the upstream PINN-shaper far-field examples.

Upstream: https://github.com/rafael-fuente/pinn-shaper
Pinned commit: fc0339866bbe3dac3ad537e3c2ead5230476296f (libs/pinn-shapre).

This script mirrors the two far-field notebooks (DT letters and star) without
editing the upstream package:

* ``--stage pretrained``: load the author's saved weights, reconstruct the
  spline phase, propagate with ``diffractsim.MonochromaticField`` and compute
  the notebook's RMS / flux metrics on the natural FFT grid.
* ``--stage gs``: reproduce the DT notebook's Gerchberg-Saxton baseline and
  also run the same ported GS procedure for the star target (documented port).
* ``--stage train``: independently train a fresh FCNN with the notebook's
  Adam + L-BFGS schedule and save the weights + log.
* ``--stage all``: run all of the above.

The script never touches SLM/CCD hardware.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "libs" / "pinn-shapre"
UPSTREAM_COMMIT = "fc0339866bbe3dac3ad537e3c2ead5230476296f"
OUT_DEFAULT = ROOT / "data" / "debug" / "pinn_upstream_repro_20261216"

TARGETS = {
    "dt": {
        "image": "images/DT.png",
        "weights": "saved_models/DT_flat-top-farfield_model.pth",
        "hidden_layers": 4,
        "lbfgs_iters": (4000, 2800),
    },
    "star": {
        "image": "images/star.png",
        "weights": "saved_models/star_flat-top-farfield_model.pth",
        "hidden_layers": 3,
        "lbfgs_iters": (1000, 800),
    },
}

COMMON = {
    "extent_source_um": 1000.0,
    "w_I_um": 50.6 / 100.0 * 1000.0 / 2.0,
    "wavelength_um": 1.0,
    "integration_points": 5000,
    "num_features": 150,
    "phi_scale": 8,
    "residual_power": 1.5,
    "loss_weights": [100.0, 1.0, 1.0],
    "effective_noise_adam": 0.0,
    "num_test_interior": 1000,
    "num_test_boundary": 200,
    "adam_phase1": {"iterations": 1000, "num_domain": 1000, "num_boundary": 100, "lr": 0.001},
    "adam_phase2": {"iterations": 2000, "num_domain": 15000, "num_boundary": 1000, "lr": 0.0001},
    "lbfgs_phase3_noise": 0.001,
    "lbfgs_phase4_noise": 0.0,
    "lbfgs_num_domain": 22500,
    "lbfgs_num_boundary": 1500,
    "lbfgs_lr": 1.0,
    "gs_num_iter": 60,
    "gs_random_seed": 1,
    "fft_n": 2048,
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _upstream_head() -> str:
    import subprocess

    out = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    return out


def _prepare_upstream() -> None:
    """Enter the pinned upstream checkout so notebook-relative image paths work."""
    head = _upstream_head()
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(f"upstream commit mismatch: {head} != {UPSTREAM_COMMIT}")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    os.chdir(UPSTREAM)


def build_solver(target: str, device: str):
    import torch
    from scipy.ndimage import gaussian_filter as scipy_gaussian_filter
    from pinn_shaper import Farfield_PINN, create_interpolator, load_image, um

    spec = TARGETS[target]
    extent_source = COMMON["extent_source_um"] * um
    w_I = COMMON["w_I_um"] * um
    wavelength = COMMON["wavelength_um"] * um

    def I_fun_torch(x, y):
        r = torch.sqrt(x ** 2 + y ** 2)
        return torch.exp(-(r / w_I) ** 2) ** 2

    image = np.asarray(
        scipy_gaussian_filter(load_image(spec["image"]), 10, mode="nearest", cval=0),
        dtype=np.float32,
    )
    Irad_fun = create_interpolator(
        torch.tensor(image).to(device),
        mode="bilinear",
        region=[-1, 1, -1, 1],
        align_corners=True,
    )

    def constrain_fn(points):
        return points[:, 0:1] ** 2 + points[:, 1:2] ** 2

    solver = Farfield_PINN(
        I_fun_torch,
        Irad_fun,
        extent_source,
        wavelength,
        integration_points=COMMON["integration_points"],
        hidden_layers=spec["hidden_layers"],
        num_features=COMMON["num_features"],
        constrain=True,
        symmetry=None,
        constrain_fn=constrain_fn,
    )
    if device != "cpu":
        solver.net.to(device)
    return solver, image


def I_fun_numpy(x, y):
    w_I = COMMON["w_I_um"]
    r = np.sqrt(x ** 2 + y ** 2)
    return np.exp(-(r / w_I) ** 2) ** 2


def evaluate_target_on_alpha_beta_grid(solver, alpha, beta, chunk_rows=128):
    import torch

    device = next(solver.net.parameters()).device
    alpha_t = torch.as_tensor(np.asarray(alpha, dtype=np.float32), device=device)
    beta_np = np.asarray(beta, dtype=np.float32)
    rows = []
    with torch.no_grad():
        for j0 in range(0, len(beta_np), chunk_rows):
            beta_chunk = torch.as_tensor(beta_np[j0 : j0 + chunk_rows], device=device)
            AA, BB = torch.meshgrid(alpha_t, beta_chunk, indexing="xy")
            vals = solver.Irad_fun_norm(AA, BB).detach().cpu().numpy()
            rows.append(vals)
    return np.vstack(rows)


def propagate_phase(solver, phi_grid, n: int = 2048):
    """Propagate a source-plane phase through diffractsim, as in the notebooks."""
    from diffractsim import MonochromaticField

    wavelength = COMMON["wavelength_um"]
    extent = COMMON["extent_source_um"]
    F = MonochromaticField(wavelength=wavelength, extent_x=extent, extent_y=extent, Nx=n, Ny=n)
    phi_eval = phi_grid(F.x, F.y) if callable(phi_grid) else phi_grid
    F.E = np.sqrt(I_fun_numpy(F.xx, F.yy)) * np.exp(1j * phi_eval)
    alpha, beta, radiant = F.get_farfield()
    return F, np.asarray(alpha), np.asarray(beta), np.asarray(radiant)


def gs_phase_retrieval(source_intensity, target_intensity, dx, dy, num_iter=60, random_seed=1):
    """Notebook cell 24 (DT) Gerchberg-Saxton, jax float64 (jax_enable_x64)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    rng = np.random.default_rng(random_seed)
    source_amplitude = np.sqrt(np.maximum(source_intensity, 0.0))
    target_amplitude = np.sqrt(np.maximum(target_intensity, 0.0)) / (dx * dy)
    source_amplitude_j = jnp.asarray(np.fft.ifftshift(source_amplitude))
    target_amplitude_j = jnp.asarray(np.fft.ifftshift(target_amplitude))
    initial_phase = rng.uniform(-np.pi, np.pi, size=source_intensity.shape)
    U_p = source_amplitude_j * jnp.exp(1j * jnp.asarray(np.fft.ifftshift(initial_phase)))
    errors = []
    for it in range(num_iter):
        U = source_amplitude_j * jnp.exp(1j * jnp.angle(U_p))
        Uf = jnp.fft.fft2(U)
        Uf_p = target_amplitude_j * jnp.exp(1j * jnp.angle(Uf))
        U_p = jnp.fft.ifft2(Uf_p)
        diff = jnp.abs(Uf) - target_amplitude_j
        errors.append(float(jnp.sqrt(jnp.mean(diff ** 2))))
        if (it + 1) % max(1, num_iter // 10) == 0:
            print(f"GS iteration {it + 1:4d}/{num_iter}: Fourier-amplitude RMS = {errors[-1]:.6e}", flush=True)
    retrieved = np.fft.fftshift(np.asarray(jnp.angle(U_p)))
    return retrieved, errors


def least_squares_rescale(pred, target, mask):
    p = np.asarray(pred, dtype=np.float64)[mask]
    t = np.asarray(target, dtype=np.float64)[mask]
    denom = float(np.sum(p * p))
    scale = 0.0 if denom == 0 else float(np.sum(p * t) / denom)
    return scale * np.asarray(pred, dtype=np.float64), scale


def farfield_metrics(pred, target, alpha, beta, incident_flux):
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    alpha_mask = (alpha >= -1.0) & (alpha <= 1.0)
    beta_mask = (beta >= -1.0) & (beta <= 1.0)
    region_mask = np.outer(beta_mask, alpha_mask)
    scaled, scale = least_squares_rescale(pred, target, region_mask)
    rms = float(np.sqrt(np.mean((scaled[region_mask] - target[region_mask]) ** 2)))
    target_rms = float(np.sqrt(np.mean(target[region_mask] ** 2)))
    threshold = 1e-3 * float(np.nanmax(target))
    support = region_mask & (target > threshold)
    d_alpha = float(np.abs(np.mean(np.diff(alpha))))
    d_beta = float(np.abs(np.mean(np.diff(beta))))
    target_flux = float(np.sum(np.where(support, pred, 0.0)) * d_alpha * d_beta)
    eta = float(target_flux / incident_flux) if incident_flux != 0 else float("nan")
    return {
        "rms": rms,
        "rel_rms": rms / target_rms,
        "scale": scale,
        "target_rms": target_rms,
        "eta": eta,
        "target_flux": target_flux,
        "support_area": float(support.sum() * d_alpha * d_beta),
        "target_max": float(np.nanmax(target)),
    }


def save_figures(out_dir: Path, label: str, phi, pred, target, alpha, beta, errors=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    extent = [-0.5, 0.5, -0.5, 0.5]
    im0 = axs[0].imshow(phi, origin="lower", cmap="hsv", extent=extent)
    axs[0].set_title(f"{label} phase (wrapped)")
    axs[0].set_xlabel("x [mm]")
    axs[0].set_ylabel("y [mm]")
    axs[0].set_xlim(-0.2, 0.2)
    axs[0].set_ylim(-0.2, 0.2)
    fig.colorbar(im0, ax=axs[0], fraction=0.045)
    im1 = axs[1].imshow(pred, origin="lower", cmap="inferno", extent=[alpha[0], alpha[-1], beta[0], beta[-1]], aspect="auto")
    axs[1].set_title(f"{label} far field")
    axs[1].set_xlim(-1, 1)
    axs[1].set_ylim(-1, 1)
    fig.colorbar(im1, ax=axs[1], fraction=0.045)
    im2 = axs[2].imshow(target, origin="lower", cmap="inferno", extent=[alpha[0], alpha[-1], beta[0], beta[-1]], aspect="auto")
    axs[2].set_title(f"{label} target (normalized)")
    axs[2].set_xlim(-1, 1)
    axs[2].set_ylim(-1, 1)
    fig.colorbar(im2, ax=axs[2], fraction=0.045)
    fig.tight_layout()
    fig.savefig(out_dir / f"{label}_summary.png", dpi=130)
    plt.close(fig)

    mid = len(beta) // 2
    fig, ax = plt.subplots(figsize=(7, 3.5))
    theta = np.arcsin(np.clip(alpha, -1, 1)) * 180 / np.pi
    ax.plot(theta, pred[mid, :], label="prediction")
    ax.plot(theta, target[mid, :], "--", label="target")
    ax.set_xlim(-90, 90)
    ax.set_xlabel("theta [deg]")
    ax.set_ylabel("radiant intensity / cos")
    ax.set_title(f"{label} cross-section beta=0")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{label}_cross_section.png", dpi=130)
    plt.close(fig)

    if errors is not None:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(np.arange(1, len(errors) + 1), errors)
        ax.set_xlabel("GS iteration")
        ax.set_ylabel("Fourier-amplitude RMS")
        ax.set_title(f"{label} GS convergence")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"{label}_gs_convergence.png", dpi=130)
        plt.close(fig)


def phase_grid_from_spline(solver, n: int = 1000):
    phi_spline = solver.get_phi_spline(shape=(n, n))
    x = np.linspace(-solver.M, solver.M, n)
    y = np.linspace(-solver.M, solver.M, n)
    grid = phi_spline(x, y)
    return np.asarray(grid, dtype=np.float64), phi_spline


def run_pretrained(target: str, out_dir: Path, device: str):
    import torch

    torch.set_default_device(device)
    solver, _ = build_solver(target, device)
    state = torch.load(UPSTREAM / TARGETS[target]["weights"], map_location=device, weights_only=True)
    result = solver.net.load_state_dict(state)
    print(f"[{target}] load_state_dict: {result}", flush=True)
    phi, phi_spline = phase_grid_from_spline(solver)
    F, alpha, beta, pred = propagate_phase(solver, phi_spline, COMMON["fft_n"])
    target_grid = evaluate_target_on_alpha_beta_grid(solver, alpha, beta)
    incident_flux = float(np.sum(I_fun_numpy(F.xx, F.yy)) * F.dx * F.dy)
    metrics = farfield_metrics(pred, target_grid, alpha, beta, incident_flux)
    out = {"target": target, "source": "pretrained", "weights": TARGETS[target]["weights"],
           "weights_sha256": _sha256(UPSTREAM / TARGETS[target]["weights"]),
           "metrics": metrics, "incident_flux": incident_flux}
    print(json.dumps(out, indent=2), flush=True)
    np.savez_compressed(
        out_dir / f"{target}_pretrained.npz",
        phi=phi.astype(np.float32),
        alpha=alpha, beta=beta,
        pred=pred.astype(np.float32),
        target=target_grid.astype(np.float32),
    )
    save_figures(out_dir, f"{target}_pretrained", phi % (2 * np.pi), pred, target_grid, alpha, beta)
    return out, solver, alpha, beta, pred, target_grid, incident_flux, F


def run_gs(target: str, out_dir: Path, solver, alpha, beta, target_grid, F, incident_flux, device: str):
    import torch

    torch.set_default_device(device)
    dx, dy = F.dx, F.dy
    source_intensity = I_fun_numpy(F.xx, F.yy)
    # For star the upstream notebook has no GS; the same DT procedure is ported.
    retrieved_phase, errors = gs_phase_retrieval(
        source_intensity, target_grid, dx, dy,
        num_iter=COMMON["gs_num_iter"], random_seed=COMMON["gs_random_seed"],
    )
    E_gs = np.sqrt(np.maximum(source_intensity, 0.0)) * np.exp(1j * retrieved_phase)
    # Recreate a fresh diffractsim field so E can be assigned directly (no spline).
    from diffractsim import MonochromaticField

    F2 = MonochromaticField(
        wavelength=COMMON["wavelength_um"],
        extent_x=COMMON["extent_source_um"],
        extent_y=COMMON["extent_source_um"],
        Nx=COMMON["fft_n"], Ny=COMMON["fft_n"],
    )
    F2.E = np.asarray(E_gs, dtype=np.complex128)
    alpha_gs, beta_gs, pred_gs = F2.get_farfield()
    alpha_gs = np.asarray(alpha_gs)
    beta_gs = np.asarray(beta_gs)
    pred_gs = np.asarray(pred_gs)
    max_a_diff = float(np.max(np.abs(np.asarray(alpha) - alpha_gs)))
    max_b_diff = float(np.max(np.abs(np.asarray(beta) - beta_gs)))
    metrics = farfield_metrics(pred_gs, target_grid, alpha_gs, beta_gs, incident_flux)
    out = {"target": target, "source": "gs", "gs_port": "DT notebook cell 24; ported to star" if target == "star" else "DT notebook cell 24",
           "max_alpha_diff_vs_pinn": max_a_diff, "max_beta_diff_vs_pinn": max_b_diff,
           "gs_error_first": errors[0], "gs_error_last": errors[-1],
           "gs_error_curve": [float(x) for x in errors],
           "metrics": metrics}
    print(json.dumps(out, indent=2), flush=True)
    np.savez_compressed(
        out_dir / f"{target}_gs.npz",
        phase=retrieved_phase.astype(np.float32),
        alpha=alpha_gs, beta=beta_gs,
        pred=pred_gs.astype(np.float32),
        errors=np.asarray(errors, dtype=np.float64),
    )
    save_figures(out_dir, f"{target}_gs", np.asarray(retrieved_phase) % (2 * np.pi), pred_gs, target_grid, alpha_gs, beta_gs, errors)
    return out


class _TeeLogger:
    def __init__(self, path: Path):
        self.file = path.open("w", encoding="utf8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def run_train(target: str, out_dir: Path, device: str, seed: int):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_default_device(device)

    solver, _ = build_solver(target, device)
    spec = TARGETS[target]
    log_path = out_dir / f"{target}_train_seed{seed}.log"
    tee = _TeeLogger(log_path)
    sys.stdout = tee  # type: ignore[assignment]
    t0 = time.time()
    try:
        print(f"[{target}] independent training seed={seed} device={device}", flush=True)
        p1 = COMMON["adam_phase1"]
        solver.run_phase(
            optimizer_type="adam",
            iterations=p1["iterations"],
            num_domain=p1["num_domain"],
            num_boundary=p1["num_boundary"],
            residual_power=COMMON["residual_power"],
            loss_weights=COMMON["loss_weights"],
            effective_noise=COMMON["effective_noise_adam"],
            num_test_interior=COMMON["num_test_interior"],
            num_test_boundary=COMMON["num_test_boundary"],
            lr=p1["lr"],
        )
        p2 = COMMON["adam_phase2"]
        solver.run_phase(
            optimizer_type="adam",
            iterations=p2["iterations"],
            num_domain=p2["num_domain"],
            num_boundary=p2["num_boundary"],
            residual_power=COMMON["residual_power"],
            loss_weights=COMMON["loss_weights"],
            effective_noise=COMMON["effective_noise_adam"],
            num_test_interior=COMMON["num_test_interior"],
            num_test_boundary=COMMON["num_test_boundary"],
            lr=p2["lr"],
        )
        solver.run_phase(
            optimizer_type="lbfgs",
            num_domain=COMMON["lbfgs_num_domain"],
            num_boundary=COMMON["lbfgs_num_boundary"],
            residual_power=COMMON["residual_power"],
            loss_weights=COMMON["loss_weights"],
            effective_noise=COMMON["lbfgs_phase3_noise"],
            num_test_interior=COMMON["num_test_interior"],
            num_test_boundary=COMMON["num_test_boundary"],
            max_iterations_lbfgs=spec["lbfgs_iters"][0],
            lr_lbfgs=COMMON["lbfgs_lr"],
        )
        solver.run_phase(
            optimizer_type="lbfgs",
            num_domain=COMMON["lbfgs_num_domain"],
            num_boundary=COMMON["lbfgs_num_boundary"],
            residual_power=COMMON["residual_power"],
            loss_weights=COMMON["loss_weights"],
            effective_noise=COMMON["lbfgs_phase4_noise"],
            num_test_interior=COMMON["num_test_interior"],
            num_test_boundary=COMMON["num_test_boundary"],
            max_iterations_lbfgs=spec["lbfgs_iters"][1],
            lr_lbfgs=COMMON["lbfgs_lr"],
        )
        solver.print_final_test_loss(
            COMMON["num_test_interior"], COMMON["num_test_boundary"],
            COMMON["residual_power"], COMMON["loss_weights"],
            COMMON["effective_noise_adam"],
        )
    finally:
        sys.stdout = tee.stdout
        tee.close()
    elapsed = time.time() - t0
    weight_path = out_dir / f"{target}_independent_seed{seed}.pth"
    torch.save(solver.net.state_dict(), weight_path)
    phi, phi_spline = phase_grid_from_spline(solver)
    from diffractsim import MonochromaticField

    F = MonochromaticField(
        wavelength=COMMON["wavelength_um"],
        extent_x=COMMON["extent_source_um"], extent_y=COMMON["extent_source_um"],
        Nx=COMMON["fft_n"], Ny=COMMON["fft_n"],
    )
    F.E = np.sqrt(I_fun_numpy(F.xx, F.yy)) * np.exp(1j * phi_spline(F.x, F.y))
    alpha, beta, pred = F.get_farfield()
    alpha, beta, pred = np.asarray(alpha), np.asarray(beta), np.asarray(pred)
    target_grid = evaluate_target_on_alpha_beta_grid(solver, alpha, beta)
    incident_flux = float(np.sum(I_fun_numpy(F.xx, F.yy)) * F.dx * F.dy)
    metrics = farfield_metrics(pred, target_grid, alpha, beta, incident_flux)
    # Compare the independently trained phase/field against the author's pretrained weights.
    ref_npz = out_dir / f"{target}_pretrained.npz"
    compare = {}
    if ref_npz.exists():
        ref = np.load(ref_npz)
        dphi = np.asarray(phi) - ref["phi"].astype(np.float64)
        wrap = np.angle(np.exp(1j * dphi))
        compare = {
            "phase_wrapped_diff_rms_rad": float(np.sqrt(np.mean(wrap ** 2))),
            "phase_wrapped_diff_mean_abs_rad": float(np.mean(np.abs(wrap))),
            "farfield_pearson": float(np.corrcoef(pred.ravel(), ref["pred"].ravel())[0, 1]),
        }
    out = {
        "target": target, "source": "independent_train", "seed": seed,
        "elapsed_s": elapsed, "device": device,
        "torch_version": torch.__version__, "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "weights": str(weight_path.relative_to(ROOT)),
        "weights_sha256": _sha256(weight_path),
        "config": {**COMMON, **{k: v for k, v in spec.items() if k != "weights"}},
        "metrics": metrics,
        "vs_pretrained": compare,
        "train_log": str(log_path.relative_to(ROOT)),
    }
    print(json.dumps(out, indent=2), flush=True)
    np.savez_compressed(
        out_dir / f"{target}_independent_seed{seed}.npz",
        phi=phi.astype(np.float32), alpha=alpha, beta=beta,
        pred=pred.astype(np.float32), target=target_grid.astype(np.float32),
    )
    save_figures(out_dir, f"{target}_independent_seed{seed}", phi % (2 * np.pi), pred, target_grid, alpha, beta)
    return out, solver, alpha, beta, pred, target_grid, incident_flux


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["dt", "star", "both"], default="both")
    parser.add_argument("--stage", choices=["pretrained", "gs", "train", "all"], default="all")
    parser.add_argument("--device", default="cuda" if _cuda_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _prepare_upstream()

    targets = ["dt", "star"] if args.target == "both" else [args.target]
    summary: dict[str, Any] = {
        "schema": "pinn-upstream-repro/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_commit": UPSTREAM_COMMIT,
        "common_config": COMMON,
        "results": {},
    }

    for target in targets:
        tres: dict[str, Any] = {}
        if args.stage in ("pretrained", "all", "gs"):
            out, solver, alpha, beta, pred, target_grid, incident_flux, F = run_pretrained(target, out_dir, args.device)
            tres["pretrained"] = out
            if args.stage in ("gs", "all"):
                tres["gs"] = run_gs(target, out_dir, solver, alpha, beta, target_grid, F, incident_flux, args.device)
        if args.stage in ("train", "all"):
            out, *_ = run_train(target, out_dir, args.device, args.seed)
            tres["independent_train"] = out
        summary["results"][target] = tres

    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf8"))
        prev_results = prev.get("results", {})
        for t, tres in summary["results"].items():
            prev_results.setdefault(t, {}).update(tres)
        summary["results"] = prev_results
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"wrote {summary_path}", flush=True)
    return 0


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
