"""Checkpoint helpers for the frozen JEPA offline arms.

The frozen runners train in memory and never wrote model weights.  This module
adds only a *delivery and transfer* layer: it serialises the exact modules and
calibration constants an arm needs, and rebuilds the same arm object from a
checkpoint without calling ``prepare`` (so no retraining happens at eval time).

Nothing here changes the frozen arm logic, split, metrics or budgets.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ml.jepa.acjepa import ActionJEPA
from ml.jepa.bench.arms_a import (
    ACTION_MODES,
    MODE_INDICES,
    ArmsAConfig,
    JepaProbeArm,
    JepaWorldModelArm,
    SupervisedUNetArm,
    _TransitionModel,
    _encoder_config,
    build_arm,
)
from ml.jepa.bench.arms_b import (
    MODEL_SIZE,
    _WorldModel,
    _encoder_config as _b_encoder_config,
)
from ml.jepa.config import ActionJepaConfig, IJepaConfig
from ml.jepa.ijepa import IJepa
from ml.jepa.probe import FrozenProbe, ProbeConfig
from ml.sim2f.config import Sim2fConfig, TrainConfig
from ml.sim2f.model import build_unet


def _device(cfg: Any) -> torch.device:
    return torch.device("cuda" if str(getattr(cfg, "device", "cpu")) == "cuda" and torch.cuda.is_available() else "cpu")


def _unet_config(cfg: ArmsAConfig, env: Any) -> TrainConfig:
    return TrainConfig(
        width=int(cfg.unet_width),
        depth=int(cfg.unet_depth),
        batch_size=int(cfg.unet_batch),
        steps=int(cfg.unet_steps),
        lr=float(cfg.unet_lr),
        w_sup=float(cfg.unet_w_sup),
        w_phy=float(cfg.unet_w_phy),
        val_every=int(cfg.unet_val_every),
        seed=int(cfg.seed),
        device=str(cfg.device),
    )


def _arrays(d: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in d.items()}


def save_arm(arm: Any, cfg: Any, env: Any, path: Path, *, seed: int) -> dict[str, Any]:
    """Save one trained arm.  ``path`` is a file with a ``.bin`` suffix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    device = _device(cfg)
    payload: dict[str, Any] = {
        "arm": arm.name,
        "seed": int(seed),
        "cfg": asdict(cfg),
        "split_sha256": env.split_sha256(),
        "arrays": {},
        "state": {},
        "meta": {},
    }
    if isinstance(arm, SupervisedUNetArm):
        payload["state"]["net"] = arm.net.state_dict()
        payload["arrays"]["context"] = arm.context.detach().cpu().numpy()
        payload["meta"] = {
            "selected_step": int(arm.selected_step),
            "val_mse": float(arm.val_mse),
            "train_wall_s": float(arm.train_wall_s),
            "sim": {"grid": int(env.sim.grid), "ccd_px": int(env.sim.ccd_px)},
        }
    elif isinstance(arm, JepaProbeArm):
        payload["state"]["encoder"] = arm.probe.encoder.state_dict()
        payload["state"]["probe"] = arm.probe.state_dict()
        payload["arrays"].update(
            {
                "basis": arm.basis_np,
                "mask": arm.mask_np,
                "scale": arm.scale,
                "coeff_lo": arm.coeff_lo,
                "coeff_hi": arm.coeff_hi,
            }
        )
        payload["meta"] = {
            "pretrain_wall_s": float(arm.pretrain_wall_s),
            "probe_wall_s": float(arm.probe_wall_s),
            "image_size": int(arm.probe.encoder.context_encoder.img_size)
            if hasattr(arm.probe.encoder.context_encoder, "img_size")
            else int(arm.probe.encoder.context_encoder.image_size),
        }
    elif isinstance(arm, JepaWorldModelArm):
        payload["state"]["model"] = arm.model.state_dict()
        payload["arrays"].update({"basis": arm.basis, "mask": arm.mask_np})
        ref = arm.residual
        payload["meta"]["residual"] = {
            "teacher_mean": ref.teacher_mean,
            "teacher_std": ref.teacher_std,
            "family_span": float(ref.family_span),
            "corr_target": float(ref.corr_target),
            "n_fit": int(ref.n_fit),
            "overall_mean": float(ref.overall_mean),
            "baseline": ref.baseline,
            "baseline_path": str(ref.baseline_path),
        }
        payload["meta"]["train_wall_s"] = float(arm.train_wall_s)
    elif hasattr(arm, "model") and hasattr(arm, "goal"):
        # B3/B4 share _LatentPlannerArm.
        payload["state"]["net"] = arm.model.net.state_dict()
        payload["arrays"]["goal"] = arm.goal.detach().cpu().numpy()
        payload["meta"] = {
            "fit_info": arm.fit_info,
            "use_action": bool(arm.use_action),
            "action_dim": int(arm.model.action_dim),
        }
    else:
        raise TypeError(f"unsupported arm {type(arm).__name__}")
    torch.save(payload, path)
    return {
        "arm": arm.name,
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
        "seed": int(seed),
        "split_sha256": payload["split_sha256"],
    }


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_arm(path: Path, cfg: Any, env: Any) -> Any:
    """Rebuild an arm from a checkpoint; no call to ``prepare`` is made."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    device = _device(cfg)
    name = str(payload["arm"])
    arrays = _arrays(payload["arrays"])
    arm = build_arm(name, cfg) if name.startswith("A") else _build_b_arm(name, cfg)
    if isinstance(arm, SupervisedUNetArm):
        tc = _unet_config(cfg, env)
        sim = Sim2fConfig(grid=int(arrays["context"].shape[-1]), ccd_px=int(arrays["context"].shape[-1]))
        # The context is a CCD frame; keep the grid from the manifest metadata.
        sim = Sim2fConfig(
            grid=int(payload["meta"]["sim"]["grid"]),
            ccd_px=int(payload["meta"]["sim"]["ccd_px"]),
        )
        context = torch.as_tensor(arrays["context"], dtype=torch.float32)
        arm.context = context
        arm.net = build_unet(tc, sim, device=device, context=context)
        arm.net.load_state_dict(payload["state"]["net"])
        arm.net.to(device).eval()
        arm.selected_step = int(payload["meta"]["selected_step"])
        arm.val_mse = float(payload["meta"]["val_mse"])
        arm.train_wall_s = float(payload["meta"]["train_wall_s"])
    elif isinstance(arm, JepaProbeArm):
        image_size = int(payload["meta"]["image_size"])
        encoder = IJepa(IJepaConfig(encoder=_encoder_config(cfg, image_size=image_size)))
        encoder.load_state_dict(payload["state"]["encoder"])
        probe = FrozenProbe(
            encoder,
            ProbeConfig(
                output_dim=len(MODE_INDICES),
                hidden_dim=int(cfg.probe_hidden),
                pooling="cls",
                epochs=int(cfg.probe_epochs),
                batch_size=64,
                lr=1e-3,
            ),
        )
        probe.load_state_dict(payload["state"]["probe"])
        arm.model = encoder.to(device).eval()
        arm.probe = probe.to(device).eval()
        arm.basis_np = arrays["basis"]
        arm.mask_np = arrays["mask"]
        arm.scale = arrays["scale"]
        arm.coeff_lo = arrays["coeff_lo"]
        arm.coeff_hi = arrays["coeff_hi"]
        arm.pretrain_wall_s = float(payload["meta"]["pretrain_wall_s"])
        arm.probe_wall_s = float(payload["meta"]["probe_wall_s"])
    elif isinstance(arm, JepaWorldModelArm):
        encoder = _encoder_config(cfg, image_size=int(env.sim.ccd_px))
        model = _TransitionModel(cfg, encoder, action_dim=ACTION_MODES).to(device)
        model.load_state_dict(payload["state"]["model"])
        arm.model = model.eval()
        arm.basis = arrays["basis"]
        arm.mask_np = arrays["mask"]
        ref_data = payload["meta"]["residual"]
        from ml.jepa.bench.arms_a import _TeacherReference

        ref = _TeacherReference()
        ref.teacher_mean = ref_data["teacher_mean"]
        ref.teacher_std = ref_data["teacher_std"]
        ref.family_span = float(ref_data["family_span"])
        ref.corr_target = float(ref_data["corr_target"])
        ref.n_fit = int(ref_data["n_fit"])
        ref.overall_mean = float(ref_data["overall_mean"])
        ref.baseline = ref_data["baseline"]
        ref.baseline_path = str(ref_data["baseline_path"])
        arm.residual = ref
        arm.train_wall_s = float(payload["meta"]["train_wall_s"])
    else:
        action_dim = int(payload["meta"]["action_dim"])
        model = _WorldModel(
            cfg,
            action_dim=action_dim,
            use_action=bool(payload["meta"]["use_action"]),
            device=device,
        )
        model.net.load_state_dict(payload["state"]["net"])
        model.net.to(device).eval()
        arm.model = model
        arm.goal = torch.as_tensor(arrays["goal"], dtype=torch.float32, device=device)
        arm.fit_info = dict(payload["meta"]["fit_info"])
    return arm


def _build_b_arm(name: str, cfg: Any) -> Any:
    from ml.jepa.bench.arms_b import AcJepaArm, NoActionAblationArm

    if name == "B3_acjepa":
        return AcJepaArm(cfg)
    if name == "B4_ablation_no_action":
        return NoActionAblationArm(cfg)
    raise ValueError(f"unknown learned arm {name!r}")
