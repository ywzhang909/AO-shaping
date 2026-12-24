"""Generate all figures under figures/ from results/ and saved checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import bench
import routes
from bench import FIGURES_DIR, RESULTS_DIR, WEIGHTS_DIR, OpticalSystem, load_config, resolve_device

ROUTES = [
    "gs_label", "gs_random_30", "gs_random_matched", "dd", "tpd", "tpd_refine",
    "physennet_pretrain", "physennet", "upd", "hybrid",
]
LABELS = {
    "gs_label": "GS label (200)",
    "gs_random_30": "GS random (30)",
    "gs_random_matched": "GS random (matched)",
    "dd": "DD",
    "tpd": "tPD",
    "tpd_refine": "tPDr",
    "physennet_pretrain": "PhysenNet pre",
    "physennet": "PhysenNet",
    "upd": "uPD (300)",
    "hybrid": "Hybrid (CNN+GS30)",
}
SPLIT_COLORS = {
    "val": "#4c72b0", "test_id": "#dd8452",
    "test_ood_shape": "#55a868", "test_ood_strength": "#c44e52",
}
ROUTE_COLORS = {
    "dd": "#c44e52", "tpd": "#4c72b0", "tpd_refine": "#8c8cb8",
    "physennet": "#8172b3", "physennet_pretrain": "#ccb974",
    "upd": "#55a868", "hybrid": "#dd8452",
    "gs_label": "#333333", "gs_random_30": "#888888", "gs_random_matched": "#bbbbbb",
}


def load_results() -> dict:
    with open(RESULTS_DIR / "results.json", encoding="utf-8") as handle:
        return json.load(handle)


def fig_metrics(results: dict) -> None:
    splits = list(results["splits"].keys())
    metrics = [
        ("ee_roi", "EE_ROI (higher better)"),
        ("target_pearson", "Target Pearson (higher better)"),
        ("rel_intensity_error", "Relative measurement error (lower better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), sharey=True)
    y = np.arange(len(ROUTES))
    height = 0.8 / max(len(splits), 1)
    for ax, (key, title) in zip(axes, metrics):
        for si, split in enumerate(splits):
            vals = [results["splits"][split]["routes"].get(r, {}).get(key, np.nan) for r in ROUTES]
            ax.barh(y + (si - (len(splits) - 1) / 2) * height, vals, height=height,
                    color=SPLIT_COLORS.get(split, None), label=split)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[r] for r in ROUTES])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Offline GS/DL routes benchmark: metrics by split")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_metrics_by_split.png", dpi=160)
    plt.close(fig)


def fig_convergence(results: dict) -> None:
    conv = results["convergence"]
    iters = [int(k) for k in conv["gs"].keys()]
    rel = [conv["gs"][str(i)]["rel_intensity_error"] for i in iters]
    ee = [conv["gs"][str(i)]["ee_roi"] for i in iters]
    pear = [conv["gs"][str(i)]["target_pearson"] for i in iters]
    upd = conv["upd_rel_error"]
    upd_steps = sorted(int(k) for k in upd.keys() if int(k) > 0)
    upd_vals = [upd[str(k)] for k in upd_steps]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].plot(iters, rel, "o-")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("GS iterations")
    axes[0].set_ylabel("Relative measurement error")
    axes[0].set_title("GS amplitude error (random init)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(iters, ee, "o-", color="#55a868")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("GS iterations")
    axes[1].set_ylabel("EE_ROI")
    axes[1].set_title("GS EE_ROI vs target")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(iters, pear, "o-", color="#dd8452")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("GS iterations")
    axes[2].set_ylabel("Target Pearson")
    axes[2].set_title("GS target Pearson")
    axes[2].grid(True, alpha=0.3)
    axes[3].plot(upd_steps, upd_vals, "o-", color="#8172b3")
    axes[3].set_xscale("log")
    axes[3].set_xlabel("uPD Adam steps")
    axes[3].set_ylabel("Relative measurement error")
    axes[3].set_title("uPD per-sample optimisation loss")
    axes[3].grid(True, alpha=0.3)
    fig.suptitle(f"Convergence on val subset (n={conv['subset_samples']})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_convergence.png", dpi=160)
    plt.close(fig)


def fig_training(results: dict) -> None:
    names = ["dd", "tpd", "physennet", "hybrid"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for name in names:
        path = RESULTS_DIR / f"history_{name}.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            hist = json.load(handle)
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        axes[0].plot(ep, hist["train_loss"], label=LABELS[name])
        axes[1].plot(np.arange(1, len(hist["val_rel_intensity_error"]) + 1),
                     hist["val_rel_intensity_error"], label=LABELS[name])
        if name == "physennet" and "pretrain" in hist:
            pre = hist["pretrain"]
            axes[0].plot(np.arange(1, len(pre["train_loss"]) + 1), pre["train_loss"],
                         linestyle="--", alpha=0.6, label="PhysenNet pre")
            axes[1].plot(np.arange(1, len(pre["val_rel_intensity_error"]) + 1),
                         pre["val_rel_intensity_error"], linestyle="--", alpha=0.6,
                         label="PhysenNet pre")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training loss")
    axes[0].set_title("Training loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation relative measurement error")
    axes[1].set_title("Validation measurement error")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_training_curves.png", dpi=160)
    plt.close(fig)


def fig_examples(results: dict) -> None:
    config = load_config()
    device = resolve_device(config["device"])
    system = OpticalSystem(config, device)
    split = bench.load_split("test_id")
    idx = 0
    x = routes.network_input(torch.as_tensor(split["I_meas"][idx:idx + 1], device=device).float())
    i_meas = torch.as_tensor(split["I_meas"][idx:idx + 1], device=device).float()
    target = split["targets"][idx]
    phi_true = torch.as_tensor(split["phi_true"][idx:idx + 1], device=device)
    phi_label = torch.as_tensor(split["phi_label"][idx:idx + 1], device=device)

    preds = {}
    for name, kind, ckpt in [
        ("dd", "dd", "dd"), ("tpd", "tpd", "tpd"), ("hybrid", "hybrid", "hybrid"),
    ]:
        model = routes.build_model(kind, config)
        routes.load_checkpoint(WEIGHTS_DIR / f"{ckpt}.pt", model, device)
        model.eval()
        with torch.no_grad():
            phi = model(x) * system.mask
        if name == "hybrid":
            phi = system.gs_refine(phi, i_meas, iters=int(config["hybrid"]["gs_iters"]))
        preds[name] = phi
    ucfg = config["pd"]["upd"]
    torch.manual_seed(0)
    phi = (torch.rand(1, system.n, system.n, device=device) * 2 * np.pi)
    phi = (phi * system.mask).detach().requires_grad_(True)
    opt = torch.optim.Adam([phi], lr=float(ucfg["lr"]))
    for _ in range(int(ucfg["steps"])):
        loss = routes.measurement_loss(system, phi, i_meas)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    preds["upd"] = (phi.detach() * system.mask)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes[0, 0].imshow(target, cmap="gray")
    axes[0, 0].set_title("Target shape")
    axes[0, 1].imshow(i_meas[0].cpu().numpy(), cmap="inferno")
    axes[0, 1].set_title("I_meas (normalised)")
    axes[0, 2].imshow(phi_true[0].cpu().numpy(), cmap="twilight")
    axes[0, 2].set_title("phi_true (pupil)")
    axes[0, 3].imshow(phi_label[0].cpu().numpy(), cmap="twilight")
    axes[0, 3].set_title("phi_label (GS 200)")
    for j, name in enumerate(["dd", "tpd", "upd"]):
        phi = preds[name]
        with torch.no_grad():
            img = system.intensity(phi)[0].cpu().numpy()
        axes[1, j].imshow((phi * system.mask)[0].cpu().numpy(), cmap="twilight")
        axes[1, j].set_title(f"{LABELS[name]} phase")
        axes[2, j].imshow(bench.frame_for_metrics(img), cmap="inferno")
        axes[2, j].set_title(f"{LABELS[name]} far field")
    phi = preds["hybrid"]
    with torch.no_grad():
        img = system.intensity(phi)[0].cpu().numpy()
    axes[1, 3].imshow((phi * system.mask)[0].cpu().numpy(), cmap="twilight")
    axes[1, 3].set_title(f"{LABELS['hybrid']} phase")
    axes[2, 3].imshow(bench.frame_for_metrics(img), cmap="inferno")
    axes[2, 3].set_title(f"{LABELS['hybrid']} far field")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Qualitative example on test_id[0]")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_examples.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    fig_metrics(results)
    fig_convergence(results)
    fig_training(results)
    fig_examples(results)
    print("figures written to", FIGURES_DIR)


if __name__ == "__main__":
    main()
