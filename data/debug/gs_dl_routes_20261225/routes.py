"""Models, losses and training helpers for DD / PD / hybrid routes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import bench
from bench import OpticalSystem

# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


class ConvDeconvNet(nn.Module):
    """Reference DD architecture: 12 conv (first 5x5, rest 3x3) + 3 deconv."""

    def __init__(self, base: int = 24) -> None:
        super().__init__()
        c0 = int(base)
        self.conv1 = nn.Conv2d(1, c0, 5, padding=2)
        self.conv2 = nn.Conv2d(c0, c0, 3, padding=1)
        self.conv3 = nn.Conv2d(c0, 2 * c0, 3, padding=1)
        self.conv4 = nn.Conv2d(2 * c0, 2 * c0, 3, padding=1)
        self.conv5 = nn.Conv2d(2 * c0, 4 * c0, 3, padding=1)
        self.conv6 = nn.Conv2d(4 * c0, 4 * c0, 3, padding=1)
        self.conv7 = nn.Conv2d(4 * c0, 8 * c0, 3, padding=1)
        self.conv8 = nn.Conv2d(8 * c0, 8 * c0, 3, padding=1)
        self.deconv1 = nn.ConvTranspose2d(8 * c0, 4 * c0, 3, stride=2, padding=1, output_padding=1)
        self.conv9 = nn.Conv2d(8 * c0, 4 * c0, 3, padding=1)
        self.deconv2 = nn.ConvTranspose2d(4 * c0, 2 * c0, 3, stride=2, padding=1, output_padding=1)
        self.conv10 = nn.Conv2d(4 * c0, 2 * c0, 3, padding=1)
        self.deconv3 = nn.ConvTranspose2d(2 * c0, c0, 3, stride=2, padding=1, output_padding=1)
        self.conv11 = nn.Conv2d(2 * c0, c0, 3, padding=1)
        self.conv12 = nn.Conv2d(c0, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x[:, None]
        x2 = F.relu(self.conv2(F.relu(self.conv1(x))))
        x4 = F.relu(self.conv4(F.relu(self.conv3(F.max_pool2d(x2, 2)))))
        x6 = F.relu(self.conv6(F.relu(self.conv5(F.max_pool2d(x4, 2)))))
        x8 = F.relu(self.conv8(F.relu(self.conv7(F.max_pool2d(x6, 2)))))
        u = F.relu(self.conv9(torch.cat([F.relu(self.deconv1(x8)), x6], 1)))
        u = F.relu(self.conv10(torch.cat([F.relu(self.deconv2(u)), x4], 1)))
        u = F.relu(self.conv11(torch.cat([F.relu(self.deconv3(u)), x2], 1)))
        return self.conv12(u)[:, 0]


class ResNeXtBlock(nn.Module):
    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, groups=groups)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x)))


class HybridResNeXt(nn.Module):
    """Lightweight ResNeXt-style coarse-phase network (hybrid init)."""

    def __init__(self, channels: int = 16, groups: int = 4, blocks: int = 3) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, int(channels), 5, padding=2)
        self.blocks = nn.Sequential(
            *[ResNeXtBlock(int(channels), int(groups)) for _ in range(int(blocks))]
        )
        self.head = nn.Conv2d(int(channels), 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x[:, None]
        h = F.relu(self.stem(x))
        for blk in self.blocks:
            h = F.relu(blk(h))
        return self.head(h)[:, 0]


def build_model(kind: str, config: dict) -> nn.Module:
    if kind in ("dd", "tpd", "physennet"):
        return ConvDeconvNet(base=int(config["models"]["dd_cnn"]["base_channels"]))
    if kind == "hybrid":
        spec = config["models"]["hybrid_cnn"]
        return HybridResNeXt(
            channels=int(spec["channels"]), groups=int(spec["groups"]),
            blocks=int(spec["blocks"]),
        )
    raise ValueError(f"unknown model kind {kind!r}")


# ---------------------------------------------------------------------------
# preprocessing and losses
# ---------------------------------------------------------------------------
def network_input(i_meas: torch.Tensor) -> torch.Tensor:
    """Per-frame max normalisation, shared by training and inference."""
    return i_meas / i_meas.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def sum_normalise_tensor(intensity: torch.Tensor) -> torch.Tensor:
    return intensity / intensity.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def measurement_loss(
    system: OpticalSystem, phi_pred: torch.Tensor, i_meas: torch.Tensor,
) -> torch.Tensor:
    """Relative L2 error between predicted and measured sum-normalised intensity."""
    pred = sum_normalise_tensor(system.intensity(phi_pred * system.mask))
    target = sum_normalise_tensor(i_meas)
    diff = (pred - target).flatten(1)
    return diff.norm(dim=1).div(target.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()


def phasor_loss(phi_pred: torch.Tensor, phi_label: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
    """Piston-free, wrap-free phase loss on the gated pupil.

    The wrapped difference is aligned to its circular mean per sample, so a
    constant phase offset (piston) or 2*pi wrapping costs nothing.
    """
    d = (phi_pred * mask) - (phi_label * mask)
    m = (mask > 0.5).float()
    denom = (m.sum() * d.shape[0]).clamp_min(1.0)
    c = (torch.cos(d) * m).sum(dim=(-2, -1), keepdim=True) / m.sum().clamp_min(1.0)
    s = (torch.sin(d) * m).sum(dim=(-2, -1), keepdim=True) / m.sum().clamp_min(1.0)
    piston = torch.atan2(s, c)
    d = d - piston
    return ((1.0 - torch.cos(d)) * m).sum() / denom


# ---------------------------------------------------------------------------
# data tensors
# ---------------------------------------------------------------------------
def load_split_tensors(name: str, system: OpticalSystem) -> dict:
    raw = bench.load_split(name)
    dev = system.device
    out = {
        "x": network_input(torch.as_tensor(raw["I_meas"], device=dev).float()),
        "i_meas": torch.as_tensor(raw["I_meas"], device=dev).float(),
        "phi_label": torch.as_tensor(raw["phi_label"], device=dev).float(),
        "targets": torch.as_tensor(raw["targets"], device=dev).float(),
    }
    out["num"] = int(raw["I_meas"].shape[0])
    return out


def batched_predict_phase(
    model: nn.Module, x: torch.Tensor, mask: torch.Tensor, chunk: int = 128,
) -> torch.Tensor:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, x.shape[0], chunk):
            outs.append(model(x[start:start + chunk]) * mask)
    return torch.cat(outs, dim=0)


def save_checkpoint(path: Path, model: nn.Module, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: Path, model: nn.Module, device: torch.device) -> dict:
    model.to(device)
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    return blob.get("meta", {})


# ---------------------------------------------------------------------------
# supervised / physics training loop shared by DD, tPD, PhysenNet, hybrid
# ---------------------------------------------------------------------------
def train_model(
    *,
    kind: str,
    model: nn.Module,
    system: OpticalSystem,
    train_set: dict,
    val_set: dict,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    label_weight: float = 1.0,
    physics_weight: float = 0.0,
    ckpt_path: Path | None = None,
    fine_tune_from: Path | None = None,
) -> dict:
    """Train with a mix of label-phasor loss and measurement-domain loss."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    model.to(system.device)
    if fine_tune_from is not None:
        load_checkpoint(fine_tune_from, model, system.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_train = train_set["num"]
    history = {"train_loss": [], "val_loss": [], "val_rel_intensity_error": []}
    best_val = float("inf")
    best_state = None
    start = time.time()
    for epoch in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_train, generator=gen).to(system.device)
        running, batches = 0.0, 0
        for start_i in range(0, n_train, int(batch_size)):
            idx = perm[start_i:start_i + int(batch_size)]
            x = train_set["x"][idx]
            phi_label = train_set["phi_label"][idx]
            i_meas = train_set["i_meas"][idx]
            phi_pred = model(x) * system.mask
            loss = torch.zeros((), device=system.device)
            if label_weight > 0:
                loss = loss + label_weight * phasor_loss(phi_pred, phi_label, system.mask)
            if physics_weight > 0:
                loss = loss + physics_weight * measurement_loss(system, phi_pred, i_meas)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        model.eval()
        with torch.no_grad():
            val_phi = model(val_set["x"]) * system.mask
            val_err = float(measurement_loss(system, val_phi, val_set["i_meas"]))
            val_loss = 0.0
            if label_weight > 0:
                val_loss += label_weight * float(
                    phasor_loss(val_phi, val_set["phi_label"], system.mask)
                )
            if physics_weight > 0:
                val_loss += physics_weight * val_err
        history["train_loss"].append(running / max(batches, 1))
        history["val_loss"].append(val_loss)
        history["val_rel_intensity_error"].append(val_err)
        if val_err < best_val:
            best_val = val_err
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epochs >= 10 and (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"  epoch {epoch + 1}/{epochs} train_loss={history['train_loss'][-1]:.4f} "
                  f"val_loss={val_loss:.4f} val_rel_err={val_err:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_rel_intensity_error"] = float(best_val)
    history["elapsed_s"] = float(time.time() - start)
    history["kind"] = kind
    history["epochs"] = int(epochs)
    history["label_weight"] = float(label_weight)
    history["physics_weight"] = float(physics_weight)
    if ckpt_path is not None:
        save_checkpoint(ckpt_path, model, {
            "kind": kind, "epochs": int(epochs), "best_val_rel_intensity_error": float(best_val),
            "label_weight": float(label_weight), "physics_weight": float(physics_weight),
            "elapsed_s": history["elapsed_s"],
        })
    return history
