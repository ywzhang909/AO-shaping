"""Input-domain ablation for the frozen ``fourier_gsnet`` model on real bench frames.

Question
--------
The frozen effective model recovers phase on the PhaseGAN split, but on the
2026-12-20 known-phase bench capture it returned "recovered" phases whose
low-frequency content does not follow the phase that was on the SLM. That result
cannot distinguish "the algorithm does not transfer" from "the measurement was
fed to it outside its input domain" (a camera frame with a 15-count pedestal and
peak/mean ~10^2 vs a training map with mean 0.81 and peak/mean ~3.7).

This script isolates the second explanation. It feeds **the same 13 real frames**
to the same frozen weights under four increasingly in-domain input preparations
and reports, for each:

1. blank-null and upstream-source null references (``null_rec^0`` and
   ``simulated_control``), so a recovery number is never read against itself;
2. the low-order-stripped circular phase MAE ``phase_mae_rad`` (the frozen
   bench-recovery definition, unchanged);
3. "freeze-3" forward metrics -- ``EE_ROI`` and core ``CV`` on the recovered
   phase's *model forward* far field against that phase's measured far field,
   and ``target_pearson`` of that model far field against the measured far
   field. These are computed exactly as
   ``scripts/slm/eval_forward_prediction_baseline_20261210.py::_metrics`` does
   (same helpers, sample-total denominators, affine gain only when ``> 0``).

None of these numbers rejudge a frozen shaping gate. ``freeze-3`` is a forward
*fidelity* check ("does the model, when given this phase, predict the light that
was measured"), not a shaping-quality verdict, and every output carries that
label.

A true in-domain positive control
---------------------------------
The same frozen model is additionally run on three PhaseGAN *test-split* samples
-- real training-domain intensity maps with the phase recovered from the stored
field -- so the run contains a case where the input domain is known to match. If
the model recovers there and not on any aligned bench frame, the remaining gap is
the model/optics, not the input scale.

Offline only: no SLM, no camera, no device lock. All numbers are written under a
fresh timestamped directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "phase_retrieval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))

from scripts.phase_retrieval import bench_recover_analysis_20261220 as bench
from scripts.phase_retrieval import frozen_probe_phases as probes
from scripts.phase_retrieval import input_alignment_20261221 as align

ALGORITHM = "fourier_gsnet"
DEFAULT_CAPTURE = (
    ROOT / "data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13"
)
#: Positive-control samples (first N of the PhaseGAN test split).
POSITIVE_CONTROL_N = 3
#: Probe frames are the three repeated captures of each known phase.
ABLATION_LABELS: tuple[str, ...] = probes.PROBE_ORDER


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


def step_label(steps: tuple[str, ...]) -> str:
    """Stable human-readable label of one ablation step."""
    if not steps:
        return "status_quo"
    return "scale+pedestal+gate" if set(steps) == {"scale", "pedestal", "gate"} else "+".join(steps)


def freeze3(
    predicted_phase: np.ndarray,
    measured_intensity: np.ndarray,
    *,
    known_phase: np.ndarray | None = None,
    radius_frac: float = align.PUPIL_GATE_FRAC,
) -> dict[str, Any]:
    """Forward model of a recovered phase, scored exactly like ``eval_forward``.

    ``EE_ROI`` / ``CV`` use the pupil disk as the core and the whole map as the
    energy denominator; ``target_pearson`` correlates the model far field with the
    measured far field (the target *is* the measurement here -- there is no design
    target in a recovery task).

    ``known_phase`` is used only for one auxiliary number (Pearson of the model
    far field with the *truth* phase's far field), never for the three metrics.
    """
    from ao_shaping.algorithm.signal_processing.multishape_objective import target_pearson
    from ao_shaping.utils.image.beam_metrics import masked_cv, masked_energy_fraction

    model_far = bench.simulate_far_field(np.asarray(predicted_phase, dtype=np.float32))
    model_far = np.asarray(model_far, dtype=np.float64)
    measured = np.asarray(measured_intensity, dtype=np.float64)
    if model_far.shape != measured.shape:
        raise ValueError(f"shape mismatch: {model_far.shape} vs {measured.shape}")
    disk = align.pupil_disk(measured.shape, radius_frac)
    model_nonneg = np.clip(model_far, 0.0, None)
    # ``masked_cv`` applies no floor (unlike ``masked_energy_fraction``), so the
    # same < 1e-9 mean guard the metric source uses is applied here.
    core_cv_model = float(masked_cv(model_nonneg, disk))
    out: dict[str, Any] = {
        "ee_roi_model": float(
            masked_energy_fraction(model_nonneg, disk, floor=1e-9, nonnegative=True)
        ),
        "ee_roi_measured": float(masked_energy_fraction(measured, disk, floor=1e-9)),
        "core_cv_model": core_cv_model if core_cv_model >= 1e-9 else None,
        "core_cv_measured": float(masked_cv(measured, disk)),
        "target_pearson_model": target_pearson(model_nonneg, measured),
        "model_far_sha256": align.sha256_array(model_far.astype(np.float32)),
    }
    out["ee_gap"] = out["ee_roi_model"] - out["ee_roi_measured"]
    out["cv_ratio"] = (
        out["core_cv_model"] / out["core_cv_measured"]
        if out["core_cv_model"] is not None and out["core_cv_measured"] > 0.0
        else None
    )
    if known_phase is not None:
        truth_far = bench.simulate_far_field(np.asarray(known_phase, dtype=np.float32))
        out["model_pearson_vs_truth_far"] = target_pearson(model_nonneg, truth_far)
    return out


def _frames(capture: Path, entries: list[dict[str, Any]]) -> list[np.ndarray]:
    out = []
    for entry in entries:
        frame = np.load(bench._frame_path(capture, entry["path"]), allow_pickle=False)
        if probes.sha256_array(frame) != entry["sha256"]:
            raise RuntimeError(f"frame hash mismatch: {entry['path']}")
        out.append(frame)
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    from ml.phase_retrieval.adapters import FourierGSNetAdapter
    from ml.phase_retrieval.registry import build_effective_adapter

    capture = Path(args.capture).expanduser().resolve()
    config, manifest, groups = bench.load_capture(capture)
    peak = (int(groups["black"][0]["peak_xy"][0]), int(groups["black"][0]["peak_xy"][1]))
    crop_side = int(config.get("crop_side", bench.CROP_SIDE))
    background = bench.crop_bin(
        bench._mean_frame(capture, groups["black"]), peak, crop_side=crop_side
    )
    known = probes.known_phases()

    base_adapter, gate_info = build_effective_adapter(
        ALGORITHM, device=args.device, require_weights=True
    )
    adapter = FourierGSNetAdapter(
        seed=22,
        num_layers=10,
        weights=base_adapter.weights,
        device=args.device,
        init_amplitude=args.init_amplitude,
        pupil_clamp_max=None if args.no_clamp else 2.0,
    )

    payload: dict[str, Any] = {
        "issue": 270,
        "purpose": (
            "input-domain ablation on real bench frames: does aligning the measured "
            "far field into the training domain let the frozen model recover the "
            "phase that was on the SLM?"
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/phase_retrieval/input_domain_ablation_20261221.py",
        "script_sha256": _sha256_file(Path(__file__)),
        "alignment_module": "scripts/phase_retrieval/input_alignment_20261221.py",
        "alignment_module_sha256": _sha256_file(ROOT / "scripts/phase_retrieval/input_alignment_20261221.py"),
        "capture_dir": str(capture),
        "capture_manifest_sha256": _sha256_file(capture / "capture_manifest.json"),
        "capture_config_sha256": _sha256_file(capture / "config.json"),
        "gate": gate_info,
        "device": args.device,
        "adapter": {
            "algorithm": ALGORITHM,
            "init_amplitude": args.init_amplitude,
            "pupil_clamp_max": None if args.no_clamp else 2.0,
            "seed": 22,
            "num_layers": 10,
        },
        "geometry": {
            "axis_peak_xy": list(peak),
            "crop_side": crop_side,
            "model_grid": probes.MODEL_GRID,
            "background_mean": float(background.mean()),
            "background_median": float(np.median(background)),
        },
        "interpretation_guard": {
            "phase_mae_rad": (
                "low-order-stripped circular residual on the pupil disk; identical "
                "definition to bench_recover_analysis_20261220"
            ),
            "freeze3": (
                "forward fidelity of the recovered phase's model far field against "
                "the measured far field; metric are not a shaping-quality verdict "
                "and do not rejudge any frozen gate"
            ),
        },
        "ablation": {},
    }

    for name in ABLATION_LABELS:
        frames = _frames(capture, groups[name])
        mean_frame = np.mean(np.stack(frames, axis=0), axis=0).astype(np.float32)
        raw_crop = bench.crop_bin(mean_frame, peak, crop_side=crop_side)
        truth = known[name]
        null_control = bench.simulate_far_field(truth, crop_side=crop_side)
        entry: dict[str, Any] = {"frames": len(frames), "steps": {}}
        for steps in align.ABLATION_STEPS:
            label = step_label(steps)
            if not steps:
                # Status quo = exactly what the frozen analysis feeds the model,
                # replicated here so the first row IS the published baseline (the
                # ablation must not quietly change the reference).
                aligned = bench.normalise_intensity(raw_crop)
                params: dict[str, Any] = {
                    "legacy": "normalise_intensity(crop_bin(mean_frame)) / global max"
                }
                aligned_control = bench.normalise_intensity(null_control)
                control_aligned = align.align_far_field(
                    null_control, background=background, steps=steps
                ).array
            else:
                result = align.align_far_field(
                    raw_crop, background=background, steps=steps
                )
                aligned = result.array
                params = result.to_dict()
                # The simulated control is rewritten into the same input domain as
                # the measurement, otherwise the two recoveries are not comparable.
                control_aligned = align.align_far_field(
                    null_control, background=background, steps=steps
                ).array
            recovered = adapter.recover_phase(aligned)
            null_zero = adapter.recover_phase(np.zeros_like(aligned))
            null_control_rec = adapter.recover_phase(null_control)
            control_rec = adapter.recover_phase(control_aligned)
            entry["steps"][label] = {
                "alignment": params,
                "measured": bench.recovery_metrics(recovered.phase, truth),
                "null_rec_zero": bench.recovery_metrics(null_zero.phase, truth),
                "simulated_control": bench.recovery_metrics(control_rec.phase, truth),
                "beam_null_control": bench.recovery_metrics(null_control_rec.phase, truth),
                "freeze3": freeze3(recovered.phase, aligned, known_phase=truth),
                "freeze3_null_rec_zero": freeze3(null_zero.phase, aligned),
                "recovered_phase_sha256": align.sha256_array(recovered.phase),
                "input_sha256": align.sha256_array(aligned),
            }
        payload["ablation"][name] = entry

    payload["positive_control"] = _positive_control(adapter, args)
    return payload


def _positive_control(adapter: Any, args: argparse.Namespace) -> dict[str, Any]:
    """True in-domain control: PhaseGAN test-split intensity -> stored phase."""
    from phasegan_data import load_split

    split = load_split("test", limit=POSITIVE_CONTROL_N, device="cpu")
    intensity = split.intensity.numpy()
    truth = split.phase.numpy()
    rows: list[dict[str, Any]] = []
    for index in range(intensity.shape[0]):
        recovered = adapter.recover_phase(intensity[index])
        zero = adapter.recover_phase(np.zeros_like(intensity[index]))
        rows.append(
            {
                "sample": index,
                "intensity_sha256": align.sha256_array(intensity[index]),
                "mae_rad": bench.recovery_metrics(
                    recovered.phase, truth[index]
                ),
                "null_rec_zero": bench.recovery_metrics(zero.phase, truth[index]),
                "phase_mae_plain": float(
                    np.mean(np.abs(bench._wrap(recovered.phase - truth[index])))
                ),
                "phase_mae_plain_null_rec_zero": float(
                    np.mean(np.abs(bench._wrap(zero.phase - truth[index])))
                ),
                "phase_mae_plain_blank": float(np.mean(np.abs(bench._wrap(truth[index])))),
            }
        )
    return {
        "source": "PhaseGAN test split, first N samples (h5 keys ph/intensity, ph/real, ph/imag)",
        "phase_definition": "atan2(ph/imag, ph/real)",
        "n": len(rows),
        "rows": rows,
        "mean_phase_mae_plain": float(np.mean([r["phase_mae_plain"] for r in rows])),
        "mean_phase_mae_plain_null_rec_zero": float(
            np.mean([r["phase_mae_plain_null_rec_zero"] for r in rows])
        ),
        "mean_phase_mae_plain_blank": float(np.mean([r["phase_mae_plain_blank"] for r in rows])),
    }


def _summary(payload: dict[str, Any]) -> str:
    lines = [
        "probe      step                 phase_mae  (null_rec_zero)  EE_model (EE_meas)"
        "  CV_model (CV_meas)  pearson"
    ]
    for name, entry in payload["ablation"].items():
        for label, step in entry["steps"].items():
            m = step["measured"]
            n = step["null_rec_zero"]
            f = step["freeze3"]
            cv_model = f["core_cv_model"]
            pearson = f["target_pearson_model"]
            lines.append(
                f"{name:<10} {label:<20} {m['phase_mae_rad']:.4f}    ({n['phase_mae_rad']:.4f})"
                f"          {f['ee_roi_model']:.3f} ({f['ee_roi_measured']:.3f})"
                f"  {cv_model if cv_model is None else f'{cv_model:.3f}'}"
                f" ({f['core_cv_measured']:.3f})"
                f"  {pearson if pearson is None else f'{pearson:.3f}'}"
            )
    pc = payload["positive_control"]
    lines.append(
        f"positive control (PhaseGAN test n={pc['n']}): plain MAE "
        f"model {pc['mean_phase_mae_plain']:.4f} vs null_rec_zero "
        f"{pc['mean_phase_mae_plain_null_rec_zero']:.4f} vs blank "
        f"{pc['mean_phase_mae_plain_blank']:.4f}"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", default=str(DEFAULT_CAPTURE))
    parser.add_argument("--out-dir", default=None, help="output directory (must not exist)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--init-amplitude",
        default="uniform",
        choices=("uniform", "measured"),
        help="initial pupil intensity of the frozen model",
    )
    parser.add_argument(
        "--no-clamp",
        action="store_true",
        help="remove the upstream clamp(|pupil|^2, 0, 2) bound (recorded as deviation)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(
        args.out_dir
        or ROOT / "data/debug/yan2026_phase_retrieval" / f"input_domain_ablation_{stamp}"
    )
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"refusing to write into a non-empty directory: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    payload["out_dir"] = str(out_dir)
    _write_json(out_dir / "ablation.json", payload)
    print(_summary(payload))
    print(f"wrote {out_dir / 'ablation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
