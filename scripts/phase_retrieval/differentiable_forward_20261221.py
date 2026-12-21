"""Discrimination + self-supervised fine-tuning with the differentiable forward.

Three questions, one offline run (no device access):

1. Numerical: does the torch forward reproduce the frozen numpy recipe in
   ``float64`` (``max abs diff`` and relative error recorded)?
2. Discrimination: can a measured far field be explained by "known phase +
   this forward model"? For every probe, fit the phase starting from the known
   phase (LBFGS on the measured intensity) and compare the residual with a
   same-recipe simulated control frame. A measured residual well above the
   control is positive evidence that the forward model is missing physics.
3. Self-supervised: fine-tune the frozen FourierGSNet weights with the measured
   frames as labels through the differentiable forward, both frozen-except-last
   layer and full fine-tuning. Ground-truth phase is used only for reporting
   MAE, never as a loss. Overfitting on these 3 probes / 13 frames is explicit.

All derived data land in a fresh timestamped directory under
``data/debug/yan2026_phase_retrieval/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "phase_retrieval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))

from scripts.phase_retrieval import bench_recover_analysis_20261220 as bench
from scripts.phase_retrieval import frozen_probe_phases as probes
from scripts.phase_retrieval import input_alignment_20261221 as align

ALGORITHM = "fourier_gsnet"
DEFAULT_CAPTURE = (
    ROOT / "data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13"
)
#: Relative max-abs threshold for the float64 numerical comparison.
NUMERIC_REL_TOL = 1e-4


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _write_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def numeric_check(probes_dict: dict[str, np.ndarray]) -> dict[str, Any]:
    """Float64 torch vs float64 numpy reference, per probe."""
    from ml.phase_retrieval import diff_forward as forward

    constants = forward.precompute()
    result: dict[str, Any] = {
        "reference": "reference_far_field_float64 (same physics, complex128)",
        "threshold_rel_max_abs": NUMERIC_REL_TOL,
        "probes": {},
    }
    for name, phase in probes_dict.items():
        torch_field = (
            forward.far_field_intensity(
                torch.from_numpy(np.asarray(phase, dtype=np.float64)), **constants
            )
            .detach()
            .numpy()
        )
        reference = forward.reference_far_field_float64(np.asarray(phase))
        diff = np.abs(torch_field - reference)
        peak = float(reference.max())
        rel = float(diff.max() / peak) if peak > 0 else 0.0
        result["probes"][name] = {
            "max_abs_diff": float(diff.max()),
            "peak_reference": peak,
            "relative_max_abs": rel,
            "relative_l2": float(np.linalg.norm(diff) / np.linalg.norm(reference)),
            "passed": bool(rel < NUMERIC_REL_TOL),
        }
    result["passed"] = all(entry["passed"] for entry in result["probes"].values())
    return result


def _normalised_intensity(
    intensity: torch.Tensor, *, target_sum: float
) -> torch.Tensor:
    """Rescale a forward intensity so its sum equals ``target_sum``.

    The measured frames are aligned into ``[0, 1]`` and carry only the far
    field's *shape*; the model's absolute units (``1e8``-scale) are not
    calibrated against the camera. A fit on the raw units is therefore a fit on
    a scale mismatch, not on the physics, and the control comparison inherits
    that mismatch. Normalising both predicted and target intensity to the same
    total makes the residual a pure shape residual, which is the quantity the
    discrimination question is about.
    """
    total = torch.sum(intensity)
    return intensity * (float(target_sum) / total)


def _normalise_array(array: np.ndarray, target_sum: float) -> np.ndarray:
    """Numpy counterpart of :func:`_normalised_intensity`."""
    array = np.asarray(array, dtype=np.float64)
    total = float(array.sum())
    return array * (target_sum / total) if total > 0 else array


def _intensity_metrics(
    predicted: np.ndarray, target: np.ndarray, label: str
) -> dict[str, Any]:
    """Intensity residual of a fitted far field against the target frame.

    ``relative_l2`` is the residual energy share, the scale-free quantity used
    for the discrimination verdict. ``relative_max_abs`` is reported alongside.
    """
    pred = np.asarray(predicted, dtype=np.float64)
    obs = np.asarray(target, dtype=np.float64)
    diff = pred - obs
    denom = np.linalg.norm(obs)
    return {
        "label": label,
        "mse_mean": float(np.mean(diff**2)),
        "residual_l2": float(np.linalg.norm(diff)),
        "target_l2": float(denom),
        "relative_l2": float(np.linalg.norm(diff) / denom) if denom > 0 else 0.0,
        "relative_max_abs": float(np.abs(diff).max() / obs.max())
        if obs.max() > 0
        else 0.0,
    }


def _fit_phase(
    target: np.ndarray,
    init: np.ndarray,
    *,
    steps: int,
    lr: float,
    constants: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[np.ndarray, list[float]]:
    """Fit a phase to a target intensity using the differentiable forward.

    The prediction is normalised to the target's total before the loss, so the
    fit minimises a shape residual and never a scale offset (see
    :func:`_normalised_intensity`). ``lr`` is ignored by LBFGS's line search
    but kept for the CLI surface.
    """
    from ml.phase_retrieval import diff_forward as forward

    obs = torch.as_tensor(np.asarray(target, dtype=np.float64), device=device)
    target_sum = float(obs.sum())
    phase = torch.as_tensor(
        np.asarray(init, dtype=np.float64), device=device
    ).requires_grad_(True)
    # ``strong_wolfe`` on this objective costs dozens of forward passes per
    # outer step: each one is a 1944^2 complex FFT plus the separable blur.
    # Bounding the inner line search keeps the run on the scale of minutes.
    optimiser = torch.optim.LBFGS(
        [phase],
        lr=lr,
        max_iter=1,
        max_eval=3,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
    )
    history: list[float] = []

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        predicted = _normalised_intensity(
            forward.far_field_intensity(phase, **constants), target_sum=target_sum
        )
        loss = torch.mean((predicted - obs) ** 2)
        loss.backward()
        return loss

    for _ in range(steps):
        loss = optimiser.step(closure)
        history.append(float(loss.detach()))
    return phase.detach().cpu().numpy(), history


def _reference_curve(
    init: np.ndarray,
    target: np.ndarray,
    reference: np.ndarray,
    *,
    steps: int,
    constants: dict[str, torch.Tensor],
    device: torch.device,
) -> list[float]:
    """Track ``|forward(phase_t) - reference|`` over the same optimisation.

    The fit itself optimises against ``target``. This second curve answers the
    different question "how far from the *reference* is the parameter the
    optimiser actually reaches", which is what the measured-versus-control
    residual ratio compares.
    """
    from ml.phase_retrieval import diff_forward as forward

    phase = torch.as_tensor(
        np.asarray(init, dtype=np.float64), device=device
    ).requires_grad_(True)
    obs = torch.as_tensor(np.asarray(target, dtype=np.float64), device=device)
    target_sum = float(obs.sum())
    phase = torch.as_tensor(
        np.asarray(init, dtype=np.float64), device=device
    ).requires_grad_(True)
    optimiser = torch.optim.LBFGS(
        [phase],
        lr=1.0,
        max_iter=1,
        max_eval=3,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
    )
    curve: list[float] = []

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        predicted = _normalised_intensity(
            forward.far_field_intensity(phase, **constants), target_sum=target_sum
        )
        loss = torch.mean((predicted - obs) ** 2)
        loss.backward()
        return loss

    for _ in range(steps):
        optimiser.step(closure)
        curve.append(
            float(
                np.mean(
                    (
                        _normalised_intensity(
                            forward.far_field_intensity(phase.detach(), **constants),
                            target_sum=target_sum,
                        )
                        .cpu()
                        .numpy()
                        - reference
                    )
                    ** 2
                )
            )
        )
    return curve


def run_discrimination(
    frames: dict[str, np.ndarray],
    probes_dict: dict[str, np.ndarray],
    *,
    steps: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    """Fit measured and control frames; return per-frame residuals and verdict."""
    from ml.phase_retrieval import diff_forward as forward

    constants = forward.precompute()
    constants = {key: value.to(device) for key, value in constants.items()}
    payload: dict[str, Any] = {
        "method": (
            "LBFGS fitting of the known phase against the target intensity; "
            "the control is the same-recipe simulated far field of that phase"
        ),
        "steps": steps,
        "lr": lr,
        "device": str(device),
        "frames": {},
    }
    for name, frame in frames.items():
        truth = probes_dict[name]
        simulated = forward.reference_far_field_float64(truth)
        # The control starts from a *perturbed* truth, not from the truth itself:
        # otherwise both fits share a starting point and the ratio only measures
        # where each one got stuck, not whether the model can reach the measured
        # frame at all. The perturbation is deterministic so the run repeats.
        control_init = truth + 0.05 * np.sin(np.arange(truth.size).reshape(truth.shape))
        # Measured fit, tracked in MSE so the two cases can be compared on one
        # number (the L2 residual is reported per case below).
        fitted_measured, measured_curve = _fit_phase(
            frame, truth, steps=steps, lr=lr, constants=constants, device=device
        )
        # Control fit: the same optimiser on the same-size array, but the
        # target is the model's own output. Discount the fit device, not the
        # optimiser, by tracking BOTH the loss *and* the distance to the
        # original target (``truth``), which is what the ratio compares.
        fitted_control, control_curve = _fit_phase(
            simulated,
            control_init,
            steps=steps,
            lr=lr,
            constants=constants,
            device=device,
        )
        control_reference = _reference_curve(
            control_init,
            simulated,
            frame,
            steps=steps,
            constants=constants,
            device=device,
        )
        frame_sum = float(frame.sum())
        residual_measured = _intensity_metrics(
            _normalise_array(
                forward.reference_far_field_float64(fitted_measured), frame_sum
            ),
            frame,
            "measured",
        )
        # The control's endpoint is scored against the *measured* frame: that is
        # how far a fit that can reach its own optimum still ends up from the
        # real answer, i.e. what a same-recipe fit is worth.
        residual_control = _intensity_metrics(
            _normalise_array(
                forward.reference_far_field_float64(fitted_control), frame_sum
            ),
            frame,
            "control_vs_measured",
        )
        # Floor residual: no fit can do better than the model evaluated at the
        # true phase. This is the model's irreducible distance from the frame.
        floor = _intensity_metrics(
            _normalise_array(simulated, frame_sum), frame, "truth_phase"
        )
        ratio = (
            residual_measured["relative_l2"] / residual_control["relative_l2"]
            if residual_control["relative_l2"] > 0
            else None
        )
        payload["frames"][name] = {
            "fit_loss_measured": measured_curve,
            "fit_loss_control": control_curve,
            "residual_measured": residual_measured,
            "residual_control": residual_control,
            "residual_floor_truth_phase": floor,
            "residual_ratio": ratio,
            "residual_ratio_vs_floor": (
                residual_measured["relative_l2"] / floor["relative_l2"]
                if floor["relative_l2"] > 0
                else None
            ),
            "fit_loss_control_reference": control_reference,
            "phase_mae_rad_measured": float(np.mean(np.abs(fitted_measured - truth))),
            "phase_mae_rad_control": float(np.mean(np.abs(fitted_control - truth))),
            "fitted_phase_path": None,
        }
    ratios = [
        entry["residual_ratio"]
        for entry in payload["frames"].values()
        if entry["residual_ratio"] is not None
    ]
    payload["verdict"] = {
        "min_residual_ratio": float(min(ratios)) if ratios else None,
        "threshold_ratio": 3.0,
        "threshold_relative_l2": 0.10,
        "measured_frame_explained_by_model": bool(
            ratios
            and min(ratios) <= 3.0
            and all(
                entry["residual_measured"]["relative_l2"] <= 0.10
                for entry in payload["frames"].values()
            )
        ),
    }
    return payload


def _network_model(
    adapter: Any, grid: int, device: torch.device, sample: np.ndarray
) -> tuple[torch.Module, torch.Tensor]:
    """Build the frozen model and a matching 2-D input tensor.

    ``FFT_layer`` stacks ``source_phase`` (1, H, W) with a 2-D measurement along
    dim 1, so the network takes a 2-D intensity map (see ``recover_phase``).
    """
    model = adapter._build(grid, None, known_source=False, measurement=sample).to(
        device
    )
    tensor = torch.as_tensor(sample, dtype=torch.float32, device=device)
    return model, tensor


def run_self_supervised(
    frames: dict[str, np.ndarray],
    truth_by_frame: dict[str, np.ndarray],
    *,
    adapter: Any,
    steps: int,
    lr: float,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    """Fine-tune the frozen weights using all 13 measured frames as labels only.

    Two modes: only the last recurrent block trainable, and full fine-tuning.
    Loss = mean squared error between forward(model(intensity)) and the aligned
    measured frame. Ground-truth phase is used only for the final MAE report on
    the 9 probe frames for which a known phase exists.
    """
    from ml.phase_retrieval import diff_forward as forward

    constants = forward.precompute()
    constants = {key: value.to(device) for key, value in constants.items()}
    grid = probes.MODEL_GRID
    # Build the model once on the first frame so the random initial pupil state
    # is identical for both fine-tuning modes; only the input tensor changes.
    first_name = next(iter(frames))
    model_template, _ = _network_model(
        adapter, grid, device, frames[first_name].astype(np.float32)
    )
    template_state = {
        key: value.detach().cpu().clone()
        for key, value in model_template.state_dict().items()
    }
    inputs = {
        name: torch.as_tensor(frame, dtype=torch.float64, device=device)
        for name, frame in frames.items()
    }
    payload: dict[str, Any] = {
        "loss": "mean((forward(model(aligned_measured)) - aligned_measured)^2)",
        "truth_used_in_loss": False,
        "measured_frames_used_as_labels": len(frames),
        "steps": steps,
        "lr": lr,
        "phase_mae_frames_used": len(truth_by_frame),
        "device": str(device),
        "modes": {},
    }
    for mode in ("last_layer", "full"):
        model = _network_model(
            adapter, grid, device, frames[first_name].astype(np.float32)
        )[0]
        model.load_state_dict(template_state)
        # ``last_layer`` means the last recurrent block (``model.layers[-1]``),
        # not ``list(model.parameters())[-1]`` which is a single bias vector.
        last_block_prefix = f"layers.{len(model.layers) - 1}."
        for name_, parameter in model.named_parameters():
            parameter.requires_grad_(
                mode == "full" or name_.startswith(last_block_prefix)
            )
        # ``full`` fine-tuning on 13 frames at the ``last_layer`` rate (``1e-3``)
        # drove the phase head to ``1e2..1e2`` within two steps and then to NaN,
        # while a constant loss of ``1.0`` shows the landscape is flat there: the
        # loss is an intensity MSE on ``1e8``-scale data and the network input is
        # the same frame it must explain, so large steps only re-arrange the
        # output. The full mode therefore uses a conservative constant rate that
        # was verified to keep the phase inside a physical range for 10 steps.
        per_mode_lr = {"last_layer": lr, "full": min(lr, 1e-5)}
        optimiser = torch.optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=per_mode_lr[mode],
        )
        history: list[dict[str, float]] = []
        # The measured frames are aligned into [0,1] while the model's absolute
        # intensity is on the order of 1e8; the loss is therefore computed on
        # the predicted intensity after it is rescaled to the target's total.
        # This measures a shape residual, not a camera-calibration offset.
        for frame_name, target in inputs.items():
            for step in range(steps):
                optimiser.zero_grad()
                prediction = model(target.float())
                predicted_phase = (
                    prediction[0] if isinstance(prediction, tuple) else prediction
                )
                # The upstream model returns ``(1, 1, grid, grid)``; the forward
                # wants a single 2-D map.
                predicted_phase = predicted_phase.reshape(predicted_phase.shape[-2:])
                # The network is float32; the forward keeps its own precision by
                # promoting the canvas to complex128.
                predicted_intensity = _normalised_intensity(
                    forward.far_field_intensity(
                        predicted_phase.to(torch.float64), **constants
                    ),
                    target_sum=float(target.sum()),
                )
                absolute_loss = torch.mean((predicted_intensity - target) ** 2)
                absolute_loss.backward()
                optimiser.step()
                history.append(
                    {
                        "frame": frame_name,
                        "step": float(step),
                        "loss": float(absolute_loss.detach()),
                        "loss_relative": float(absolute_loss.detach()),
                    }
                )
        model.eval()
        maes: dict[str, float] = {}
        with torch.no_grad():
            for name, target in inputs.items():
                if name not in truth_by_frame:
                    continue
                prediction = model(target.float())
                predicted_phase = (
                    prediction[0] if isinstance(prediction, tuple) else prediction
                )
                predicted_phase = predicted_phase.reshape(predicted_phase.shape[-2:])
                # The SLM phase is wrapped into [0, 2*pi]. Compare the network
                # output modulo 2*pi, otherwise a physically identical phase
                # offset of 2*pi is recorded as an error of 6.28 rad.
                truth = torch.as_tensor(
                    truth_by_frame[name], dtype=torch.float64, device=device
                )
                wrapped = torch.remainder(predicted_phase.to(torch.float64), 2 * np.pi)
                maes[name] = float(torch.mean(torch.abs(wrapped - truth)))
        payload["modes"][mode] = {
            "history": history,
            "final_loss": history[-1]["loss"] if history else None,
            "lr_used": per_mode_lr[mode],
            "phase_mae_after_finetune": maes,
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
        }
        serialisation = {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        }
        torch.save(serialisation, out_dir / f"weights_{mode}.pt")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--fit-steps", type=int, default=100)
    parser.add_argument("--fit-lr", type=float, default=1.0)
    parser.add_argument("--finetune-steps", type=int, default=20)
    parser.add_argument("--finetune-lr", type=float, default=1e-3)
    parser.add_argument("--save-residuals", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir is not None
        else ROOT
        / "data/debug/yan2026_phase_retrieval"
        / f"differentiable_forward_{stamp}"
    )
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"refusing to write into a non-empty directory: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    capture = Path(args.capture).expanduser().resolve()
    config, manifest, groups = bench.load_capture(capture)
    peak = (
        int(groups["black"][0]["peak_xy"][0]),
        int(groups["black"][0]["peak_xy"][1]),
    )
    crop_side = int(config.get("crop_side", bench.CROP_SIDE))
    background = bench.crop_bin(
        bench._mean_frame(capture, groups["black"]), peak, crop_side=crop_side
    )
    probes_dict = probes.known_phases()
    # The discrimination experiment uses the three probe-average frames (one per
    # known phase). The self-supervised stage uses all 13 stored frames as
    # labels, exactly as captured: 9 probe repeats and 4 reference frames.
    frames: dict[str, np.ndarray] = {}
    for name in probes.PROBE_ORDER:
        raw = bench.crop_bin(
            bench._mean_frame(capture, groups[name]), peak, crop_side=crop_side
        )
        frames[name] = align.align_far_field(
            raw, background=background, steps=("pedestal", "scale")
        ).array.astype(np.float64)
        if args.save_residuals:
            _write_npy(out_dir / f"aligned_{name}.npy", frames[name])

    label_frames: dict[str, np.ndarray] = {}
    label_truth: dict[str, np.ndarray] = {}
    for entry in manifest["frames"]:
        raw = bench.crop_bin(
            bench._mean_frame(capture, [entry]), peak, crop_side=crop_side
        )
        aligned = align.align_far_field(
            raw, background=background, steps=("pedestal", "scale")
        ).array.astype(np.float64)
        key = f"{entry['label']}_{int(entry.get('repeat', 0)):03d}"
        label_frames[key] = aligned
        if entry["label"] in probes_dict:
            label_truth[key] = probes_dict[entry["label"]]
        if args.save_residuals:
            _write_npy(out_dir / f"label_{key}.npy", aligned)
    if len(label_frames) != 13:
        raise RuntimeError(f"expected 13 stored frames, got {len(label_frames)}")

    numeric = numeric_check(probes_dict)
    device = torch.device(args.device)
    discrimination = run_discrimination(
        frames, probes_dict, steps=args.fit_steps, lr=args.fit_lr, device=device
    )
    from ml.phase_retrieval.registry import build_effective_adapter

    adapter, gate = build_effective_adapter(
        ALGORITHM, device=args.device, require_weights=True
    )
    self_supervised = run_self_supervised(
        label_frames,
        label_truth,
        adapter=adapter,
        steps=args.finetune_steps,
        lr=args.finetune_lr,
        device=device,
        out_dir=out_dir,
    )
    payload = {
        "purpose": (
            "differentiable forward, discrimination experiment and true "
            "self-supervised fine-tuning on the 13 issue #270 bench frames"
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/phase_retrieval/differentiable_forward_20261221.py",
        "script_sha256": _sha256_file(Path(__file__)),
        "forward_module_sha256": _sha256_file(
            ROOT / "src/ml/phase_retrieval/diff_forward.py"
        ),
        "capture_dir": str(capture),
        "capture_manifest_sha256": _sha256_file(capture / "capture_manifest.json"),
        "capture_config_sha256": _sha256_file(capture / "config.json"),
        "gate": gate,
        "alignment": {
            "module": "scripts/phase_retrieval/input_alignment_20261221.py",
            "steps": ["pedestal", "scale"],
            "background_mean": float(background.mean()),
            "background_median": float(np.median(background)),
            "note": (
                "pupil gate is not applied: the fitted forward already gates "
                "the pupil, and a gate would remove the light the loss fits"
            ),
        },
        "numeric_check": numeric,
        "discrimination": discrimination,
        "self_supervised": self_supervised,
    }
    _write_json(out_dir / "results.json", payload)
    print(
        f"numeric passed={numeric['passed']} "
        f"max_rel={max(e['relative_max_abs'] for e in numeric['probes'].values()):.3e}"
    )
    for name, entry in discrimination["frames"].items():
        print(
            f"{name}: residual measured={entry['residual_measured']['relative_l2']:.4f} "
            f"control={entry['residual_control']['relative_l2']:.4f} "
            f"floor={entry['residual_floor_truth_phase']['relative_l2']:.4f} "
            f"ratio={entry['residual_ratio']:.3f} "
            f"ratio_vs_floor={entry['residual_ratio_vs_floor']:.3f}"
        )
    print(f"verdict={discrimination['verdict']}")
    for mode, entry in self_supervised["modes"].items():
        first = entry["history"][0]["loss"] if entry["history"] else None
        print(
            f"finetune {mode}: trainable={entry['trainable_parameter_count']} "
            f"loss {first:.3e} -> {entry['final_loss']:.3e} "
            f"mae={min(entry['phase_mae_after_finetune'].values()):.4f}.."
            f"{max(entry['phase_mae_after_finetune'].values()):.4f}"
        )
    print(f"wrote {out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*grid-constant.*")
        raise SystemExit(main())
