"""Evaluate every route on every split and write results/results.json.

Routes evaluated:
  gs_label             200-iter GS label stored with the dataset
  gs_random_30         30-iter GS from random init (H3 baseline)
  gs_random_matched    GS random init given the same wall time as hybrid
  dd                   CNN trained on GS labels
  tpd                  physics-loss trained CNN (single forward)
  tpd_refine           tPD + 30 Adam refinement steps per sample
  upd                  untrained per-sample Adam optimisation (300 steps)
  physennet_pretrain   DD-style pretrain of PhysenNet
  physennet            pretrain + physics-consistency fine-tune
  hybrid               light ResNeXt init + 30 GS iterations
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch

import bench
import routes
from bench import (
    CONFIG_PATH,
    RESULTS_DIR,
    WEIGHTS_DIR,
    OpticalSystem,
    load_config,
    resolve_device,
)

EVAL_SPLITS = ("val", "test_id", "test_ood_shape", "test_ood_strength")
ROUTE_METRICS = (
    "ee_roi", "cv", "target_pearson", "rel_intensity_error",
    "phase_rms_vs_label_rad", "phase_rms_vs_true_rad",
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_ms(fn, n_samples: int, repeats: int = 5) -> tuple[object, float]:
    """Median wall time per sample over warm repeats (excludes first-call setup)."""
    out = fn()
    _sync()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        _sync()
        samples.append(time.perf_counter() - t0)
    return out, float(np.median(samples)) / max(n_samples, 1) * 1000.0


def batch_predict(model: torch.nn.Module, x: torch.Tensor, mask: torch.Tensor,
                  chunk: int = 128) -> torch.Tensor:
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, x.shape[0], chunk):
            outs.append(model(x[s:s + chunk]) * mask)
    return torch.cat(outs, 0)


def refine_phase(system: OpticalSystem, phi_init: torch.Tensor, i_meas: torch.Tensor,
                 steps: int, lr: float) -> torch.Tensor:
    phi = phi_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([phi], lr=lr)
    for _ in range(int(steps)):
        loss = routes.measurement_loss(system, phi, i_meas)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return phi.detach() * system.mask


def upd_optimise(system: OpticalSystem, i_meas: torch.Tensor, steps: int, lr: float,
                 seed: int) -> tuple[torch.Tensor, list[float]]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    init = (torch.rand(i_meas.shape, generator=gen) * 2 * math.pi).to(system.device)
    phi = (init * system.mask).detach().requires_grad_(True)
    opt = torch.optim.Adam([phi], lr=lr)
    curve: list[float] = []
    for _ in range(int(steps)):
        loss = routes.measurement_loss(system, phi, i_meas)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return (phi.detach() * system.mask), curve


def gs_snapshots(system: OpticalSystem, i_meas: torch.Tensor, iters_list: list[int],
                 seed: int) -> dict[int, torch.Tensor]:
    """Run GS from random phase and capture phases at the requested iterations."""
    i_meas = i_meas.to(system.device).float()
    amp = torch.sqrt(i_meas.clamp_min(0.0))
    amp = amp / amp.flatten(1).pow(2).sum(1).sqrt().clamp_min(1e-12)[:, None, None]
    amp = amp * math.sqrt(system.pupil_energy)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    init = torch.rand(i_meas.shape, generator=gen).to(system.device) * 2 * math.pi
    field = system.amplitude[None] * torch.exp(1j * init)
    targets = set(int(i) for i in iters_list)
    snaps: dict[int, torch.Tensor] = {}
    inv, sh = torch.fft.ifftshift, torch.fft.fftshift
    with torch.no_grad():
        for it in range(1, max(targets) + 1):
            spec = bench.focal_field(field, system.n)
            spec = amp * spec / (spec.abs() + 1e-12)
            back = sh(torch.fft.ifft2(inv(spec, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
            field = system.amplitude[None] * torch.exp(1j * torch.angle(back))
            if it in targets:
                snaps[it] = (torch.angle(field) * system.mask[None]).detach().clone()
    return snaps


def eval_split(
    system: OpticalSystem,
    config: dict,
    split_name: str,
    models: dict[str, torch.nn.Module],
    raw_metrics: dict[str, np.ndarray],
) -> dict:
    split = bench.load_split(split_name)
    indices = np.arange(len(split["I_meas"]))
    n = len(indices)
    objectives = bench.build_objectives(split, indices)
    x = routes.network_input(torch.as_tensor(split["I_meas"], device=system.device).float())
    i_meas = torch.as_tensor(split["I_meas"], device=system.device).float()
    phi_label = torch.as_tensor(split["phi_label"], device=system.device).float()

    out: dict[str, dict] = {}

    # warm up cuFFT plans / kernels so every route is timed fairly
    with torch.no_grad():
        system.gs_refine(torch.zeros_like(i_meas[:4]), i_meas[:4], iters=2)
        for warm_model in models.values():
            warm_model(x[:4])
    refine_phase(system, phi_label[:4], i_meas[:4], 2, 0.02)
    upd_optimise(system, i_meas[:4], 5, 0.05, 0)

    def record(route: str, phi_pred: torch.Tensor, ms: float) -> None:
        m = bench.evaluate_phase_batch(system, phi_pred, split, indices, objectives)
        summary = bench.summarise_metric_arrays(m)
        summary["milliseconds_per_sample"] = float(ms)
        for key in ROUTE_METRICS:
            summary[key + "_std"] = float(np.nanstd(m[key]))
            raw_metrics[f"{route}|{split_name}|{key}"] = m[key].astype(np.float32)
        out[route] = summary

    # GS reference points ------------------------------------------------
    gs_cfg = config["gs_baselines"]
    phi_gs30, gs30_ms = timed_ms(
        lambda: system.gs_random(i_meas, iters=gs_cfg["random_init_30_iters"],
                                 seed=int(config["seed"])),
        n,
    )
    gs_ms_per_iter = gs30_ms / gs_cfg["random_init_30_iters"]
    record("gs_label", phi_label, gs_ms_per_iter * config["signal_generation"]["label_gs_iters"])
    record("gs_random_30", phi_gs30, gs30_ms)

    # DL routes -----------------------------------------------------------
    for route_name in ("dd", "tpd", "physennet_pretrain", "physennet"):
        if route_name not in models:
            continue
        preds, ms = timed_ms(
            lambda r=route_name: batch_predict(models[r], x, system.mask), n,
        )
        record(route_name, preds, ms)

    # tPDr ----------------------------------------------------------------
    if "tpd" in models:
        tpd_phi = batch_predict(models["tpd"], x, system.mask)
        tpd_forward_ms = out["tpd"]["milliseconds_per_sample"] if "tpd" in out else 0.0
        rcfg = config["pd"]["tpd_refine"]
        phi_tpdr, refine_ms = timed_ms(
            lambda: refine_phase(system, tpd_phi, i_meas, rcfg["steps"], rcfg["lr"]),
            n, repeats=2,
        )
        record("tpd_refine", phi_tpdr, refine_ms + tpd_forward_ms)

    # uPD -----------------------------------------------------------------
    ucfg = config["pd"]["upd"]
    (phi_upd, upd_curve), upd_ms = timed_ms(
        lambda: upd_optimise(
            system, i_meas, ucfg["steps"], ucfg["lr"],
            bench.derive_seed(config["seed"], "upd_init", split_name),
        ),
        n, repeats=2,
    )
    record("upd", phi_upd, upd_ms)

    # hybrid + matched-time GS -------------------------------------------
    if "hybrid" in models:
        hcfg = config["hybrid"]
        cnn_phi, cnn_ms = timed_ms(
            lambda: batch_predict(models["hybrid"], x, system.mask), n, repeats=7,
        )
        phi_hy, gs_elapsed_ms = timed_ms(
            lambda: system.gs_refine(cnn_phi, i_meas, iters=hcfg["gs_iters"]), n, repeats=3,
        )
        hy_ms = cnn_ms + gs_elapsed_ms
        record("hybrid", phi_hy, hy_ms)
        matched_iters = int(round(hy_ms / max(gs_ms_per_iter, 1e-9)))
        matched_iters = max(1, min(matched_iters, 400))
        phi_matched, matched_ms = timed_ms(
            lambda: system.gs_random(i_meas, iters=matched_iters, seed=int(config["seed"])),
            n, repeats=5,
        )
        record("gs_random_matched", phi_matched, matched_ms)
        out["hybrid"]["matched_time_gs_iters"] = int(matched_iters)

    return {"n": int(n), "routes": out, "upd_curve_end": float(upd_curve[-1])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="*", default=list(EVAL_SPLITS))
    parser.add_argument("--no-convergence", action="store_true")
    args = parser.parse_args()

    config = load_config()
    device = resolve_device(config["device"])
    system = OpticalSystem(config, device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # load available model checkpoints
    models: dict[str, torch.nn.Module] = {}
    ckpt_specs = [
        ("dd", "dd", "dd"),
        ("tpd", "tpd", "tpd"),
        ("physennet", "physennet", "physennet"),
        ("physennet_pretrain", "physennet", "physennet_pretrain"),
        ("hybrid", "hybrid", "hybrid"),
    ]
    for name, kind, ckpt_name in ckpt_specs:
        path = WEIGHTS_DIR / f"{ckpt_name}.pt"
        if not path.exists():
            print(f"[skip] no checkpoint for {name}: {path.name}")
            continue
        model = routes.build_model(kind, config)
        routes.load_checkpoint(path, model, device)
        model.eval()
        models[name] = model
        print(f"[model] {name}: {sum(p.numel() for p in model.parameters())} params")

    raw_metrics: dict[str, np.ndarray] = {}
    split_results: dict[str, dict] = {}
    for split_name in args.splits:
        t0 = time.time()
        split_results[split_name] = eval_split(
            system, config, split_name, models, raw_metrics,
        )
        print(f"[eval] {split_name} done in {time.time() - t0:.1f}s")
        for route_name, summary in split_results[split_name]["routes"].items():
            print(f"   {route_name:20s} ee={summary['ee_roi']:.3f} cv={summary['cv']:.3f} "
                  f"pearson={summary['target_pearson']:.3f} "
                  f"rel={summary['rel_intensity_error']:.3f} "
                  f"rms_label={summary['phase_rms_vs_label_rad']:.3f} "
                  f"ms={summary['milliseconds_per_sample']:.2f}")

    # convergence curves (val subset) -------------------------------------
    convergence = {}
    if not args.no_convergence:
        val = bench.load_split("val")
        sub = np.arange(0, min(32, len(val["I_meas"])))
        objectives = bench.build_objectives(val, sub)
        i_meas = torch.as_tensor(val["I_meas"][sub], device=device).float()
        iters_list = [int(v) for v in config["gs_baselines"]["convergence_curve_iters"]]
        snaps = gs_snapshots(
            system, i_meas, iters_list,
            bench.derive_seed(config["seed"], "gs_convergence"),
        )
        gs_conv = {}
        for it in iters_list:
            m = bench.evaluate_phase_batch(system, snaps[it], val, sub, objectives)
            gs_conv[str(it)] = bench.summarise_metric_arrays(m)
        convergence["gs"] = gs_conv
        # uPD convergence on the same subset
        ucfg = config["pd"]["upd"]
        _, curve = upd_optimise(
            system, i_meas, ucfg["steps"], ucfg["lr"],
            bench.derive_seed(config["seed"], "upd_convergence"),
        )
        checkpoints = [s for s in (0, 1, 2, 5, 10, 20, 50, 100, 200, 300) if s < len(curve)]
        convergence["upd_rel_error"] = {
            str(s): float(np.mean(curve[s])) if s > 0 else None for s in checkpoints
        }
        convergence["subset_samples"] = int(len(sub))

    environment = {
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "grid_size": system.n,
        "pupil_pixels": system.pupil_pixels,
        "pupil_energy": system.pupil_energy,
        "param_counts": {k: int(sum(p.numel() for p in m.parameters())) for k, m in models.items()},
    }
    payload = {
        "environment": environment,
        "splits": {k: v for k, v in split_results.items()},
        "convergence": convergence,
    }
    with open(RESULTS_DIR / "results.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    np.savez_compressed(RESULTS_DIR / "raw_metrics.npz", **raw_metrics)
    print(f"wrote {RESULTS_DIR / 'results.json'} and raw_metrics.npz")


if __name__ == "__main__":
    main()
