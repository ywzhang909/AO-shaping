"""Offline repair of four bench-physics items before the full FourierGSNet bench run.

One command, four sections, no device access:

* ``P1`` grey-to-phase encoding: ``linear1023`` (historical) vs ``linear993`` (the
  device-measured ``gray_for_2pi``) vs the inverse LUT. The quantitative question
  is what each encoding does to the forward *prediction* of the very same phase,
  so the comparison is a forward-model difference, not an eyeball.
* ``P2`` pupil geometry: gate the phase to the illuminated pupil and leave the
  outside unmodulated, then rerun the discrimination residual at ``R=262`` and
  ``R=235``. This is the only experiment here that can say whether the pupil is
  the cause of the 6.61 floor.
* ``P3`` camera sampling: compare the forward assumption (crop side, resample,
  binning, exposure) against the measured capture, apply the detector model and
  report the with/without difference.
* ``P4`` propagation: anchor the forward PSF on the measured flat-field width,
  report the mismatch with the ideal model and the local slope around it.

Every arm records its own numbers; nothing here re-judges a frozen gate. All
output lands in ``data/debug/gsnet_bench_full_20261221/<UTC stamp>/``.

Example:
    python scripts/phase_retrieval/gsnet_bench_fixes_20261221.py --steps 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src", ROOT / "scripts" / "phase_retrieval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ml.phase_retrieval import bench_physics as physics
from ml.phase_retrieval import diff_forward as forward
from scripts.phase_retrieval import bench_recover_analysis_20261220 as bench
from scripts.phase_retrieval import frozen_probe_phases as probes

#: Frozen 13-frame bench capture used by every section. Nothing is re-captured.
DEFAULT_CAPTURE = (
    ROOT / "data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13"
)
DEFAULT_OUT = ROOT / "data/debug/gsnet_bench_full_20261221"

#: The two pupil radii under test. Both are *candidates taken from existing
#: evidence*, never refitted here: ``262`` is the frozen panel radius (stopped by
#: the 2026-12-11 decision record), ``235`` is the 2026-12-16/17 knife-edge value.
#: A third arm uses the frozen probes' own ``PUPIL_FRAC`` disk; it is what the
#: frozen forward already does in effect, so it separates "a gate at all" from
#: "which radius".
PUPIL_RADII: tuple[float, ...] = (262.0, 235.0)

#: SLM panel side in panel pixels; the phase is written on ``grid`` samples
#: spanning this side (see :func:`grid_radius`).
SLM_SIDE_PX = 1920


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")


def _rel_l2(prediction: np.ndarray, target: np.ndarray) -> float:
    """Relative L2 of two non-negative maps after matching their totals."""
    p = np.asarray(prediction, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.sum() <= 0:
        return float("inf")
    p = p * (t.sum() / p.sum())
    denom = float(np.linalg.norm(t))
    return float(np.linalg.norm(p - t) / denom) if denom > 0 else float("inf")


# --------------------------------------------------------------------------- #
# P1: grey -> phase encoding
# --------------------------------------------------------------------------- #


def encode_arm(
    truth: np.ndarray,
    mode: physics.EncodeMode,
    *,
    response: physics.EncodeMode | None = None,
) -> tuple[np.ndarray, physics.GrayEncoding, dict[str, float]]:
    """Send ``truth`` through one encoding and read it back as a device phase.

    Two distinct things decide what the panel imprints, and they are measured
    separately here:

    * *how the phase is written* -- :func:`physics.encode_phase_to_gray`, i.e. the
      grey map handed to the driver;
    * *how the panel answers* -- :func:`physics.gray_to_phase`, the response of
      the physical panel the driver talks to.

    The historical path writes with ``linear1023`` and the panel also answers
    linearly with its own ``2*pi``. The point of grading the response is that a
    linear answer with ``2*pi`` at 993 turns *every* linear-1023 grey map into a
    phase scaled by ``993 / 1023``, which is exactly the error a 1023 encoding
    would produce on this panel.

    Args:
        truth: designed phase in radians.
        mode: the grey encoding under test.
        response: device response law; defaults to ``linear993`` (the measured
            panel). Pass the same mode to model a *self-consistent* panel.

    Returns:
        ``(device_phase, encoding record, warp stats)``.
    """
    response = response or physics.EncodeMode.LINEAR993
    gray, encoding = physics.encode_phase_to_gray(truth, mode=mode)
    if response is physics.EncodeMode.LINEAR1023:
        response_encoding = physics.GrayEncoding(
            mode=response, used_path=None, gray_for_2pi=1023.0
        )
    elif response is physics.EncodeMode.LINEAR993:
        response_encoding = physics.GrayEncoding(
            mode=response, used_path=None, gray_for_2pi=993.0
        )
    else:
        if encoding.used_path is None:
            raise ValueError("a LUT response needs a LUT encoding to know the table")
        response_encoding = physics.GrayEncoding(
            mode=response,
            used_path=encoding.used_path,
            gray_for_2pi=encoding.gray_for_2pi,
            lut_status=encoding.lut_status,
        )
    device_phase = physics.gray_to_phase(gray, response_encoding)
    diff = np.mod(device_phase - truth + np.pi, 2.0 * np.pi) - np.pi
    stats = {
        "gray_min": float(gray.min()),
        "gray_max": float(gray.max()),
        "phase_scale": float(np.polyfit(truth.ravel(), device_phase.ravel(), 1)[0]),
        "warp_mae_rad": float(np.mean(np.abs(diff))),
        "warp_max_abs_rad": float(np.max(np.abs(diff))),
    }
    return device_phase, encoding, stats


def section_p1(
    truth_by_probe: dict[str, np.ndarray],
    *,
    modes: tuple[physics.EncodeMode, ...] = (
        physics.EncodeMode.LINEAR1023,
        physics.EncodeMode.LINEAR993,
        physics.EncodeMode.LUT,
    ),
) -> dict[str, Any]:
    """Quantify 1023 vs 993 vs LUT on the forward prediction of one phase.

    The reference prediction is the historical arm (``truth`` sent to the
    forward unchanged, i.e. the phase the algorithm designed). Every arm is
    compared to that reference *and* to the simulation-domain control, so the
    numbers separate "the encoding moved the prediction" from "the prediction is
    wrong anyway".
    """
    payload: dict[str, Any] = {
        "question": "how far does the forward prediction move when the grey law changes",
        "reference": "linear1023 with the identity device response (historical)",
        "panel_response_arm": "linear993 (measured gray_for_2pi); the same grey map "
        "under both responses isolates the encoding from the panel",
        "probes": {},
    }
    for name, truth in truth_by_probe.items():
        reference = forward.reference_far_field_float64(truth)
        entry: dict[str, Any] = {"arms": {}}
        for mode in modes:
            for response in (mode, physics.EncodeMode.LINEAR993):
                device_phase, encoding, stats = encode_arm(
                    truth, mode, response=response
                )
                predicted = forward.reference_far_field_float64(device_phase)
                entry["arms"][f"{mode.value}@{response.value}"] = {
                    "encoding": encoding.as_dict(),
                    "response": response.value,
                    "warp": stats,
                    "residual_vs_historical_reference": _rel_l2(predicted, reference),
                    "relative_max_abs_vs_reference": float(
                        np.abs(predicted - reference).max()
                        / max(reference.max(), 1e-30)
                    ),
                }
        payload["probes"][name] = entry
    return payload


# --------------------------------------------------------------------------- #
# P2: pupil geometry
# --------------------------------------------------------------------------- #


def pupil_candidate_table() -> dict[str, Any]:
    """Collect existing pupil-radius evidence; no new value is fitted here."""
    return {
        "frozen_panel_radius_px": 262.0,
        "frozen_panel_centre_px": [1050.0, 712.5],
        "sources": [
            {
                "value_px": 262.0,
                "kind": "冻结值（面板像素）",
                "source": "src/ml/phase_retrieval/base.py:SLMPanelConfig",
                "status": "已被 2026-12-11 决策记录标记 radius_status=unresolved，"
                "但未替换，仍是全仓唯一被前向使用的值",
            },
            {
                "value_px": 235.0,
                "kind": "刀口实测（CCD 像素）",
                "source": "report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md",
                "status": "12-16/17 刀口证据 R≈235、中心 (1016–1038, ~700–718)，"
                "与冻结值冲突且未裁定",
            },
            {
                "value_px_range": [225.0, 240.0],
                "kind": "照明半腰半径（CCD 像素，x 轴）",
                "source": "data/debug/pupil_d2_20261221/half_width_compare_20261221.json",
                "status": "12-16 x 轴 r_half_inward=193.3 / edge=240.0；12-21 x 轴收缩到 0.681 倍，"
                "两轴不对称，x 轴数值不可单独当半径",
            },
        ],
        "note": "本表只汇总既有证据，不产出新的半径；R=262/235 是两条并列候选。",
    }


def grid_radius(
    pupil_radius_panel_px: float, *, grid: int = probes.MODEL_GRID
) -> float:
    """Model-grid radius of an SLM-panel-pixel pupil radius.

    The probes' phase is written on the model grid and the model grid *is* the
    SLM panel region the probe occupies, so panel pixels and grid pixels differ
    only by the panel/grid scale. What is **not** justified is rescaling a panel
    radius into the frozen probes' ``PUPIL_FRAC`` disk: the gate has to act where
    the phase is actually written, so it is expressed on the grid the phase lives
    on. ``frozen_probe_phases.PUPIL_FRAC`` only says where the *probe design*
    placed the gaussian source; a gate built from it would be a second, invented
    radius on top of an unresolved one.

    Args:
        pupil_radius_panel_px: radius in SLM panel pixels.
        grid: side of the model grid the phase lives on.

    Returns:
        The same radius in model-grid pixels.
    """
    if pupil_radius_panel_px <= 0:
        raise ValueError(f"radius must be positive, got {pupil_radius_panel_px}")
    return float(pupil_radius_panel_px / SLM_SIDE_PX * grid)


def arm_amplitudes(grid: int = probes.MODEL_GRID) -> dict[str, np.ndarray]:
    """The pupil amplitudes each P2 arm uses.

    * ``control`` -- the frozen amplitude, unchanged: phase everywhere, which is
      the behaviour the 6.61 floor was measured on.
    * ``gated_R235`` / ``gated_R262`` -- amplitude kept inside the candidate
      pupil radius and zeroed outside, so the far field carries only the
      modulated light of that disk.

    The gate zeroes the *amplitude* outside rather than adding an unmodulated
    halo: the measured frames have their background removed by the frozen
    ``subtract_pedestal`` before any residual is computed, so an added halo would
    enter as a feature no pedestal subtraction can absorb, and the arm would be
    judged on a quantity the bench measurement does not contain.

    Args:
        grid: model grid side.

    Returns:
        Arm name -> amplitude map on ``grid``.
    """
    base = physics.pupil_amplitude_numpy(grid)
    arms = {"control": base}
    for radius in PUPIL_RADII:
        frac = grid_radius(radius, grid=grid) / float(grid)
        arms[f"gated_R{int(round(radius))}"] = physics.gated_amplitude(
            base, radius_frac=frac
        )
    return arms


def _init_phase(shape: tuple[int, int], *, seed: int) -> np.ndarray:
    """Fit initialisation: a smooth random phase, not the answer.

    Starting LBFGS at the truth would make every arm's fitted-to-floor ratio
    meaningless (and, on ``zern``, let the fit stay at the truth for zero steps).
    The initialisation is drawn from a low-pass random field with the same seed
    in every arm, so all arms start from the same point and none of them knows
    the probe it is given.
    """

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape)
    yy, xx = np.meshgrid(
        np.arange(shape[0]) - (shape[0] - 1) / 2.0,
        np.arange(shape[1]) - (shape[1] - 1) / 2.0,
        indexing="ij",
    )
    sigma = 0.12 * shape[0]
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    smooth = np.fft.ifft2(np.fft.fft2(noise) * np.fft.fft2(kernel)).real
    smooth = (smooth - smooth.mean()) / max(smooth.std(), 1e-12)
    return np.clip(smooth * 0.8, -probes.PHASE_LIMIT_RAD, probes.PHASE_LIMIT_RAD)


def section_p2(
    frames: dict[str, np.ndarray],
    *,
    steps: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    radii: tuple[float, ...] = PUPIL_RADII,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Discrimination residual with the pupil gate on, at each candidate radius.

    Two questions are answered separately and must not be merged:

    * *floor* -- what residual the designed phase itself predicts. This needs no
      fit; it says whether the physics (gate + radius) can get near the measured
      frame at all. Only this number can be compared across radii.
    * *fit* -- what a phase optimised against the frame reaches, relative to the
      floor. The *control* arm in the frozen experiment fits its own phase and
      improves on the floor, which is why ``measured/floor`` was the discriminator
      there. Fits are not comparable across arms (each optimises its own
      landscape) and are reported as a diagnostic only.

    All arms share the same initial phase (see :func:`_init_phase`): the fits are
    blind to the probe, so a per-arm improvement is the forward's freedom, never
    the answer leaking in.
    """
    amplitude_arms = arm_amplitudes()
    init = _init_phase((probes.MODEL_GRID, probes.MODEL_GRID), seed=seed)
    truth_by_probe = probes.known_phases()
    truth_by_probe = {k: v for k, v in truth_by_probe.items() if k in frames}
    payload: dict[str, Any] = {
        "question": "does the frozen forward's missing pupil gate account for the 6.61 floor",
        "frozen_reference": {
            "floor_residual_zern": 6.6140,
            "source": "data/debug/yan2026_phase_retrieval/"
            "differentiable_forward_20261221T041009Z/results.json",
            "note": "冻结实验的泽尼克探针地板残差，用于检查本脚本的 control 臂是否复现；"
            "本脚本不重算它是一个新的冻结值",
        },
        "arm_names": sorted(amplitude_arms),
        "fit_init": "seeded low-pass random phase; identical in every arm, blind to the probe",
        "fit_init_seed": seed,
        "dtype": str(dtype),
        "floor_note": "floor residual is comparable across arms; fitted residual is not",
        "probes": {},
    }
    for arm_name, amplitude in amplitude_arms.items():
        constants = forward.precompute(dtype=dtype)
        constants = {k: v.to(device=device, dtype=dtype) for k, v in constants.items()}
        constants["amplitude"] = torch.as_tensor(amplitude, dtype=dtype, device=device)
        radius_row = _arm_radius(arm_name)
        entry: dict[str, Any] = {
            "arm": arm_name,
            "pupil_radius_panel_px": radius_row,
            "gate_radius_grid_px": (
                None if radius_row is None else grid_radius(radius_row)
            ),
            "gate_radius_frac_of_grid": (
                None
                if radius_row is None
                else grid_radius(radius_row) / probes.MODEL_GRID
            ),
            "amplitude_integral": float(np.asarray(amplitude).sum()),
            "probes": {},
        }
        for name, truth in truth_by_probe.items():
            frame = frames[name]
            floor_pred = _predict(
                torch.as_tensor(truth, dtype=dtype, device=device), frame, constants
            )
            fitted, curve = _fit_phase(
                frame,
                torch.as_tensor(init, dtype=dtype, device=device),
                steps=steps,
                lr=lr,
                constants=constants,
                device=device,
            )
            fitted_pred = _predict(
                torch.as_tensor(fitted, dtype=dtype, device=device), frame, constants
            )
            floor = _rel_l2(floor_pred, frame)
            fitted_residual = _rel_l2(fitted_pred, frame)
            entry["probes"][name] = {
                "floor_residual": floor,
                "fitted_residual": fitted_residual,
                "fitted_over_floor": fitted_residual / floor if floor else None,
                "fitted_phase_mae_rad": float(
                    np.mean(np.abs(np.mod(fitted - truth + np.pi, 2 * np.pi) - np.pi))
                ),
                "fit_loss_first_last": [float(curve[0]), float(curve[-1])],
            }
        payload["probes"][arm_name] = entry
    payload["floor_change_vs_control"] = _floor_change(payload["probes"])
    return payload


def _arm_radius(arm_name: str) -> float | None:
    if arm_name.startswith("gated_R"):
        return float(arm_name.split("_R", 1)[1])
    return None


def _floor_change(by_arm: dict[str, Any]) -> dict[str, Any]:
    """Floor residual of every gated arm relative to the control arm."""
    control = by_arm.get("control", {}).get("probes", {})
    if not control:
        return {}
    out: dict[str, Any] = {}
    for arm_name, entry in by_arm.items():
        if arm_name == "control":
            continue
        per_probe: dict[str, Any] = {}
        for name, probe in entry["probes"].items():
            base = control.get(name, {}).get("floor_residual")
            if not base:
                continue
            per_probe[name] = {
                "control_floor": base,
                "arm_floor": probe["floor_residual"],
                "relative_change": (probe["floor_residual"] - base) / base,
            }
        out[arm_name] = per_probe
    return out


def _predict(phase: torch.Tensor, target: np.ndarray, constants: dict) -> np.ndarray:
    with torch.no_grad():
        intensity = forward.far_field_intensity(phase, **constants)
    arr = intensity.detach().cpu().numpy().astype(np.float64)
    total = arr.sum()
    return (
        arr * (np.asarray(target, dtype=np.float64).sum() / total) if total > 0 else arr
    )


def _fit_phase(
    target: np.ndarray,
    start: torch.Tensor,
    *,
    steps: int,
    lr: float,
    constants: dict,
    device: torch.device,
) -> tuple[np.ndarray, list[float]]:
    """LBFGS fit of a phase against one measured frame.

    The recipe is the frozen one (``max_iter=1, max_eval=3, history_size=10,
    strong_wolfe``): each outer step is already several forward passes, so a
    larger inner ``max_iter`` only multiplies the cost. The loss normalises the
    prediction to the target's total, so it measures shape and never scale.
    """
    phase = torch.nn.Parameter(start.detach().clone())
    target_t = torch.as_tensor(
        np.asarray(target, dtype=np.float64), device=device, dtype=start.dtype
    )
    target_sum = float(np.asarray(target, dtype=np.float64).sum())
    optimiser = torch.optim.LBFGS(
        [phase],
        lr=lr,
        max_iter=1,
        max_eval=3,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
    )
    curve: list[float] = []

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        intensity = forward.far_field_intensity(phase, **constants)
        total = intensity.sum()
        scaled = intensity * (target_sum / total) if total > 0 else intensity
        loss = torch.mean((scaled - target_t) ** 2)
        loss.backward()
        curve.append(float(loss.detach()))
        return loss

    for _ in range(steps):
        optimiser.step(closure)
    return phase.detach().cpu().numpy().astype(np.float64), curve


# --------------------------------------------------------------------------- #
# P3: camera sampling
# --------------------------------------------------------------------------- #


def remap_far_field(
    intensity: np.ndarray,
    *,
    centre_grid: tuple[float, float],
    rotation_deg: float,
    camera: physics.CameraModel,
) -> np.ndarray:
    """Move a forward far field into the camera's own frame.

    The forward puts the optical axis at the canvas centre and evaluates the
    transform in an ideal, unrotated frame. The camera does neither: the axis
    lands wherever the alignment put it on the sensor, and the sensor is
    mounted at some angle. The three terms are applied in the order they happen
    in the hardware:

    1. anti-alias resample to the detector's sample count (detector integration
       before the pixel grid),
    2. rotation about the axis (sensor mounting),
    3. sub-pixel translation of the axis to its measured position.

    Args:
        intensity: forward far field on the model grid.
        centre_grid: measured optical-axis position in the output grid.
        rotation_deg: sensor rotation, degrees, positive = counter-clockwise.
        camera: detector model (binning, PSF blur).

    Returns:
        The remapped intensity, sampling ``camera.grid_out`` square.
    """
    arr = np.asarray(intensity, dtype=np.float64)
    out_side = camera.grid_out
    if camera.sample_factor != 1.0:
        arr = _resample_square(arr, out_side)
    if rotation_deg:
        arr = _rotate_square(arr, rotation_deg)
    if tuple(centre_grid) != ((out_side - 1) / 2.0,) * 2:
        arr = _shift_square(arr, centre_grid)
    if camera.psf_blur:
        arr = physics.camera_sample(arr, model=camera, psf_blur=True)
    return arr


def _resample_square(
    arr: np.ndarray, out_side: int, *, sigma_factor: float = 0.5
) -> np.ndarray:
    """Area-preserving resample of a square map to ``out_side``.

    The anti-alias width follows the frozen recipe
    (``ml.phase_retrieval.diff_forward._anti_alias_sigma``); :func:`_zoom` is the
    same order-1 interpolation the frozen crop uses.
    """
    n_in = arr.shape[0]
    if n_in == out_side:
        return arr
    sigma = max(0.0, (n_in / float(out_side) - 1.0) * sigma_factor)
    if sigma > 0:
        from scipy.ndimage import gaussian_filter

        arr = gaussian_filter(arr, sigma=sigma, mode="nearest")
    return _zoom(arr, out_side)


def _rotate_square(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    from scipy.ndimage import rotate

    return rotate(arr, angle_deg, reshape=False, order=1, mode="constant", cval=0.0)


def _shift_square(arr: np.ndarray, centre: tuple[float, float]) -> np.ndarray:
    """Translate a centred map so its axis lands on ``centre``.

    Done in the Fourier domain: a sub-pixel translation by ``d`` is exactly a
    linear phase ramp, so no interpolation is needed and the intensity peak stays
    as sharp as it was. ``scipy``'s ``ndimage.shift`` with order 1 would blur it
    for a shift smaller than a pixel on this heavily sampled grid.
    """
    n = arr.shape[0]
    dy = float(centre[1]) - (n - 1) / 2.0
    dx = float(centre[0]) - (n - 1) / 2.0
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    ramp = np.exp(-2j * np.pi * (fy * dy + fx * dx))
    return np.real(np.fft.ifft2(np.fft.fft2(arr) * ramp)).astype(np.float64)


def measure_noise_floor(capture_dir: Path) -> dict[str, Any]:
    """Repeat-to-repeat spread of the measured frames, the fit's noise floor.

    Each probe was captured three times with the same phase. The spread between
    repeats is therefore noise and drift only, in exactly the domain (``crop_bin``
    on the model grid) and the exact metric (relative L2 after matching totals)
    that :func:`_rel_l2` reports. A residual difference between two arms that is
    smaller than this number is not a difference.

    Args:
        capture_dir: directory with ``capture_manifest.json``.

    Returns:
        Per-probe relative-L2 repeat spread with median, and the same for the
        subset of repeats that are still valid captures.
    """
    manifest = json.loads((capture_dir / "capture_manifest.json").read_text("utf-8"))
    by_label: dict[str, list[np.ndarray]] = {}
    for item in manifest["frames"]:
        if item.get("kind") != "probe":
            continue
        path = Path(item["path"])
        if not path.exists():
            continue
        raw = np.load(path).astype(np.float64)
        cropped = bench.crop_bin(raw, tuple(int(v) for v in item["peak_xy"]))
        by_label.setdefault(item["label"], []).append(cropped)
    per_probe: dict[str, Any] = {}
    for name, arrays in by_label.items():
        pairs = [
            _rel_l2(arrays[i], arrays[j])
            for i in range(len(arrays))
            for j in range(i + 1, len(arrays))
        ]
        if not pairs:
            continue
        per_probe[name] = {
            "repeats": len(arrays),
            "pairwise_relative_l2": [float(p) for p in pairs],
            "max_pairwise_relative_l2": float(max(pairs)),
            "frame_mean": float(np.mean([a.mean() for a in arrays])),
        }
    values = [v["max_pairwise_relative_l2"] for v in per_probe.values()]
    return {
        "metric": "relative L2 after matching total intensity (same as the residual metric)",
        "per_probe": per_probe,
        "noise_floor_relative_l2": float(np.median(values)) if values else None,
        "noise_floor_definition": (
            "median over probes of the largest repeat-to-repeat relative L2; "
            "any arm difference below it is not resolved"
        ),
    }


def _forward_canvas_axis(crop_side: int = bench.CROP_SIDE) -> dict[str, Any]:
    """Where the forward's Fourier canvas puts the optical axis, in CCD pixels.

    The canvas is ``crop_side`` square with the pupil box at its centre, and it
    is cropped on the *same* square as the measurement (centred on the measured
    peak). So in that common crop the axis is the crop centre; the measured
    deviation from it is what :func:`measure_frame_axis` measures, not an
    assumption.
    """
    return {
        "canvas_side": crop_side,
        "axis_in_cropped_frame": [crop_side / 2.0, crop_side / 2.0],
        "note": "canonical order: pedestal -> scale -> crop on peak -> resample",
    }


def measure_frame_axis(frame: np.ndarray, *, half: int = 120) -> dict[str, float]:
    """Centroid and second moments of the bright core of one measured frame.

    The order-0 core is what the camera actually puts on the axis; its centroid
    and its quadrupole moments give both the sub-pixel axis position and the
    sensor's own elongation (any rotation would show up as a non-zero ``xy``
    term).
    """
    arr = np.asarray(frame, dtype=np.float64)
    peak = np.unravel_index(int(np.argmax(arr)), arr.shape)
    y0 = max(0, peak[0] - half)
    x0 = max(0, peak[1] - half)
    patch = arr[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    patch = np.maximum(patch - np.median(patch), 0.0)
    total = patch.sum()
    if total <= 0:
        raise ValueError("frame has no positive signal above its median")
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    cy = float((patch * yy).sum() / total) + y0
    cx = float((patch * xx).sum() / total) + x0
    vy = float((patch * (yy - (cy - y0)) ** 2).sum() / total)
    vx = float((patch * (xx - (cx - x0)) ** 2).sum() / total)
    vxy = float((patch * (yy - (cy - y0)) * (xx - (cx - x0))).sum() / total)
    grid = arr.shape[0]
    # A rotation is only measurable if the second-moment ellipse is itself
    # anisotropic: with ``vx == vy`` every rotation angle is consistent with the
    # same quadrupole, and the raw ``atan2`` term would report a meaningless 45°.
    anisotropy = abs(vx - vy) / max(vx, vy, 1e-30)
    resolved = anisotropy > 0.05 and abs(vxy) / max(abs(vx - vy), 1e-30) > 0.05
    angle = 0.5 * np.arctan2(2.0 * vxy, vx - vy)
    limit = None
    if not resolved:
        # Boundary of the resolvable rotation: where the ellipse's major/minor
        # ratio is just distinguishable from round (ratio edge 1.05 -> 5%).
        limit = float(np.degrees(0.5 * np.arctan(0.05)))
    return {
        "centroid_xy": [cx, cy],
        "offset_from_centre_px": [cx - (grid - 1) / 2.0, cy - (grid - 1) / 2.0],
        "var_x": vx,
        "var_y": vy,
        "var_xy": vxy,
        "axis_ratio_std": float(np.sqrt(max(vy, 0.0) / max(vx, 1e-30))),
        "ellipticity": float(anisotropy),
        "elongation_angle_deg": None if not resolved else float(np.degrees(angle)),
        "elongation_angle_raw_deg": float(np.degrees(angle)),
        "rotation_resolved": bool(resolved),
        "rotation_upper_bound_deg": limit,
    }


def section_p3(
    capture_dir: Path,
    frames: dict[str, np.ndarray],
    truth_by_probe: dict[str, np.ndarray],
    *,
    camera: physics.CameraModel,
) -> dict[str, Any]:
    """Compare the forward sampling assumption with the measured capture."""
    manifest = json.loads((capture_dir / "capture_manifest.json").read_text("utf-8"))
    first = manifest["frames"][0]
    rows = [
        {
            "item": "相机全幅",
            "forward": "未建模（只有 crop_side）",
            "measured": f"{first['shape'][1]} x {first['shape'][0]}",
            "consistent": True,
        },
        {
            "item": "裁剪边长 crop_side",
            "forward": f"{bench.CROP_SIDE}",
            "measured": f"{first['shape'][0]}（按短边裁成正方形）",
            "consistent": bench.CROP_SIDE == first["shape"][0],
        },
        {
            "item": "裁剪中心",
            "forward": "画布中心（光轴）",
            "measured": f"峰值位置 {first['peak_xy']}（每帧不同，未居中于画面中心）",
            "consistent": False,
        },
        {
            "item": "模型网格",
            "forward": f"{probes.MODEL_GRID} x {probes.MODEL_GRID}",
            "measured": "重采样自 crop，CCD px / 网格 px = "
            f"{camera.ccd_px_per_grid_px:.4f}",
            "consistent": True,
        },
        {
            "item": "binning",
            "forward": "未建模（隐含 1）",
            "measured": "manifest 未记录 binning；满幅 2592x1944 说明按 1x1 读出",
            "consistent": camera.binning == 1,
        },
        {
            "item": "重采样核",
            "forward": "高斯抗混叠 + 线性插值",
            "measured": "无独立证据；线性插值梯度友好，保留",
            "consistent": True,
        },
        {
            "item": "曝光/增益",
            "forward": "未建模（只比形状，归一到总强度）",
            "measured": f"probe 帧 {first['exposure_ms']} ms，8 bit，台基约 15 counts",
            "consistent": True,
        },
        {
            "item": "坪场背景（光瞳外）",
            "forward": "无背景（全零场只留 0 级）",
            "measured": "帧均值约 15 counts 台基 + 光瞳外不调制光",
            "consistent": False,
        },
    ]
    noise = measure_noise_floor(capture_dir)
    axis_by_probe = {
        name: measure_frame_axis(probes_frame) for name, probes_frame in frames.items()
    }
    axes = np.array([a["centroid_xy"] for a in axis_by_probe.values()])
    axis_spread = (
        np.abs(axes - axes.mean(axis=0)).max(axis=0).tolist()
        if len(axes) > 1
        else [0.0, 0.0]
    )
    elongation_resolved = all(a["rotation_resolved"] for a in axis_by_probe.values())
    ellipticity = np.array([a["ellipticity"] for a in axis_by_probe.values()])
    bounds = [a["rotation_upper_bound_deg"] for a in axis_by_probe.values()]
    rotation_primary = (
        float(np.mean([a["elongation_angle_deg"] for a in axis_by_probe.values()]))
        if elongation_resolved
        else 0.0
    )
    axis_row = {
        "item": "探测器采样与旋转",
        "forward": "理想采样，光轴在画布中心，无旋转",
        "measured": (
            f"光轴位置逐帧最大离散 {axis_spread[0]:.2f}/{axis_spread[1]:.2f} px；"
            f"二阶矩各向异性 {ellipticity.mean():.4f}（阈值 0.05）；"
            + (
                f"伸长角 {rotation_primary:.3f}°"
                if elongation_resolved
                else f"伸长角不可分辨（椭圆近似圆，旋转上界 {np.nanmax(bounds):.2f}°）"
            )
        ),
        "consistent": bool(
            max(axis_spread) < 1.0
            and (not elongation_resolved or abs(rotation_primary) < 1.0)
        ),
        "rotation_resolved": bool(elongation_resolved),
        "rotation_upper_bound_deg": None
        if elongation_resolved
        else float(np.nanmax(bounds)),
    }
    rows.append(axis_row)
    rows.append(
        {
            "item": "噪声底",
            "forward": "无噪声",
            "measured": (
                "同相位三次重复的最大相对 L2 中位数 "
                f"{noise['noise_floor_relative_l2']:.5f}"
            ),
            "consistent": True,
        }
    )
    payload: dict[str, Any] = {
        "question": "is the forward's sampling/detector model consistent with the camera",
        "camera_model": camera.as_dict(),
        "forward_canvas": _forward_canvas_axis(),
        "table": rows,
        "noise_floor": noise,
        "measured_axis": axis_by_probe,
        "differences": {},
    }
    # The remap layer, evaluated on the same forward prediction: each term alone,
    # then all terms. This answers "does the camera model explain the residual",
    # not "is the camera model right".
    frame_mean = float(np.mean([f.mean() for f in frames.values()]))
    for name, truth in truth_by_probe.items():
        pred = forward.reference_far_field_float64(truth)
        target = frames[name]
        axis = tuple(axis_by_probe[name]["centroid_xy"])
        remapped = remap_far_field(
            pred,
            centre_grid=axis,
            rotation_deg=rotation_primary,
            camera=camera,
        )
        # Coarse sampling is evaluated inside the remap: a detector that samples
        # the crop with fewer pixels than the model grid is then compared at that
        # detector's own sample count, not upsampled back. The returned map is
        # therefore smaller than the target, so it is resampled to the target grid
        # before the metric; that step is what the frozen crop also does, so the
        # number isolates "coarser detector", not "different array size".
        split = physics.CameraModel(grid_out=physics.MODEL_GRID // 2)
        resampled = remap_far_field(
            pred, centre_grid=axis, rotation_deg=0.0, camera=split
        )
        resampled_on_target = _resample_square(resampled, pred.shape[0])
        raw = _rel_l2(pred, target)
        remap_value = _rel_l2(remapped, target)
        blur_value = _rel_l2(
            physics.camera_sample(pred, model=physics.CameraModel(psf_blur=True)),
            pred,
        )
        bin2_value = _rel_l2(
            _resample_square(
                physics.camera_sample(pred, model=physics.CameraModel(binning=2)),
                pred.shape[0],
            ),
            pred,
        )
        payload["differences"][name] = {
            "noise_floor_relative_l2": noise["noise_floor_relative_l2"],
            "raw_relative_l2_vs_frame": raw,
            "remapped_relative_l2_vs_frame": remap_value,
            "resample_to_half_grid_relative_l2_vs_frame": _rel_l2(
                resampled_on_target, target
            ),
            "resample_note": (
                "半采样臂先在 128² 探测器网格上成像，再按冻结裁剪同款核重采样回 256² "
                "后比较；该数只作采样尺度敏感性诊断，不参与任何判定"
            ),
            "psf_blur_relative_change_vs_no_blur": blur_value,
            "binning2_relative_change_vs_no_bin": bin2_value,
            "psf_sigma_grid_px": physics.flat_psf_sigma_grid(),
            "remap_gain_vs_floor": _change_vs_floor(
                None, raw, remap_value, noise["noise_floor_relative_l2"]
            ),
            "psf_blur_relative_change_vs_floor": _change_vs_floor(
                None, raw, blur_value, noise["noise_floor_relative_l2"]
            ),
            "binning2_relative_change_vs_floor": _change_vs_floor(
                None, raw, bin2_value, noise["noise_floor_relative_l2"]
            ),
        }
    # The measured frames carry the PSF; compare its width with the crop.
    frame = frames[next(iter(frames))]
    payload["measured_frame_stats"] = _frame_stats(frame)
    payload["measured_frame_mean"] = frame_mean
    return payload


def _change_vs_floor(
    entry: dict[str, Any] | None,
    raw: float,
    remapped: float,
    floor: float | None,
) -> dict[str, Any]:
    """Say whether the remap moved the residual by more than the noise floor."""
    if entry is not None:
        raw = entry["raw_relative_l2_vs_frame"]
        remapped = entry["remapped_relative_l2_vs_frame"]
    delta = raw - remapped
    if floor is None or floor <= 0:
        return {"delta": delta, "resolved": None}
    return {
        "delta": delta,
        "delta_over_noise_floor": delta / floor,
        "resolved": bool(delta > floor),
        "reading": (
            "超过噪声底，重映射层改变了残差"
            if delta > floor
            else "不超过噪声底，重映射层未观测到差异"
        ),
    }


def _frame_stats(frame: np.ndarray) -> dict[str, float]:
    arr = np.asarray(frame, dtype=np.float64)
    peak = float(arr.max())
    return {
        "min": float(arr.min()),
        "max": peak,
        "mean": float(arr.mean()),
        "peak_over_mean": float(peak / arr.mean()) if arr.mean() > 0 else 0.0,
        "nonfinite": float(np.size(arr) - np.isfinite(arr).sum()),
    }


# --------------------------------------------------------------------------- #
# P4: propagation / PSF scale
# --------------------------------------------------------------------------- #


def section_p4(
    truth_by_probe: dict[str, np.ndarray],
    *,
    camera: physics.CameraModel,
) -> dict[str, Any]:
    """Compare the forward PSF with the measured flat-field scale.

    The forward PSF is computed *from the forward itself* (flat phase, Gaussian
    source), so it is an independent number; the measured flat-field FWHM is the
    anchor. The earlier version wrote the anchor into both slots, which made the
    comparison an identity. Defocus enters as a pupil-plane quadratic phase
    (:func:`ml.phase_retrieval.bench_physics.defocus_phase`), not as a
    free-space ASM at the CCD pitch.
    """
    props = physics.PropagationModel()
    measured_grid = physics.flat_psf_sigma_grid(fwhm_px=physics.MEASURED_FLAT_FWHM_PX)
    flat_phase = np.zeros((physics.MODEL_GRID, physics.MODEL_GRID), dtype=np.float64)
    forward_grid = float(_propagated_fwhm(flat_phase, physics.PropagationModel()))
    f_t_mm = props.focal_length_from_scale(measured_grid)
    dz_diopter_mm = physics.PropagationModel(
        diopter=props.diopter, f_t_mm=f_t_mm
    ).effective_dz_mm()
    ratio = forward_grid / measured_grid if measured_grid > 0 else float("nan")
    # The two widths are different objects and must never be reported as a
    # pass/fail: ``forward_grid`` is the diffraction limit of the *full* 960-px
    # probe aperture with a flat phase, while the measured flat-field spot is a
    # scattered, defocused blob. Only the *order* of magnitude is checkable here;
    # whether the forward matches the bench is decided in P3 by the residual,
    # not by this ratio.
    ratio_band = (0.1, 10.0)
    payload: dict[str, Any] = {
        "question": "does the forward PSF land on the measured flat-field scale",
        "fwhm_metric": (
            "二阶矩 FWHM（2*sqrt(2 ln2)*sigma，两轴方差均值）；半高计数在 1-2 个"
            "采样上被整数量化，会把任何离焦都读成 1 px，因此不用于尺度比较"
        ),
        "measured_flat_fwhm_ccd_px": list(physics.MEASURED_FLAT_FWHM_PX),
        "measured_flat_fwhm_um": [
            round(v * physics.PIXEL_PITCH_UM, 2) for v in physics.MEASURED_FLAT_FWHM_PX
        ],
        "measured_flat_object": (
            "平场光斑（pilot 多形状批次的 flat_light_read 帧），即光瞳被均匀照明时"
            "相机的点扩散；它是本检查唯一的尺度锚"
        ),
        "measured_flat_source": "data/debug/pilot_multishape_20261128_4shapes/"
        "{shape}_flat_light_read_001.npy（FWHM 16x13 CCD px，像元 2.2 um）",
        "measured_flat_fwhm_grid_px": measured_grid,
        "forward_psf_fwhm_grid_px": forward_grid,
        "forward_over_measured": ratio,
        "same_order_of_magnitude": bool(ratio_band[0] <= ratio <= ratio_band[1]),
        "scale_reading": (
            "前向衍射极限与实测平场斑同数量级。前者是整光瞳（半径 960 面板像素）"
            "平相位下的衍射极限，后者是受照光瞳（半径 262 面板像素）的散射加离焦斑，"
            "两者不是同一个量，比值只在数量级上可读；匹配与否由 P3 的残差判定"
            if ratio_band[0] <= ratio <= ratio_band[1]
            else "前向衍射极限与实测平场斑相差一个数量级以上，需检查光瞳半径或尺度换算"
        ),
        "camera_model": camera.as_dict(),
        "diopter_probe": {
            "diopter_m^-1": props.diopter,
            "f_t_from_psf_mm": f_t_mm,
            "dz_from_diopter_mm": dz_diopter_mm,
            "focal_1789mm_role": (
                "CCD 离焦补偿值，不是变换透镜焦距；任何用 1789 mm 反推衍射极限的做法"
                "都会把 PSF 高估成约 1.1 mm，本检查不再使用它"
            ),
        },
        "probes": {},
    }
    for name, truth in truth_by_probe.items():
        ideal = forward.reference_far_field_float64(truth)
        entry = {"ideal_psf_fwhm_grid_px": _fwhm(ideal)}
        for dz in (0.0, dz_diopter_mm):
            prop = physics.PropagationModel(enabled=dz != 0.0, dz_mm=dz)
            entry[f"psf_fwhm_grid_px_at_dz_{dz:.1f}"] = _propagated_fwhm(truth, prop)
        payload["probes"][name] = entry
    payload["slope"] = _dz_slope(truth_by_probe, dz_diopter_mm)
    return payload


def _fwhm(intensity: np.ndarray) -> float:
    """Sub-pixel FWHM by the second moment of the blurred core.

    A half-maximum count is integer-quantised: a diffraction-limited spot spans
    1-2 samples, so it reports 1.0 px whatever ``dz`` is and the defocus probe
    reads flat. The second-moment width is continuous and still directly
    comparable with the measured flat-field FWHM (:func:`flat_psf_sigma_grid`
    converts that anchor the same way).

    Args:
        intensity: non-negative ``(n, n)`` far-field intensity.

    Returns:
        ``2*sqrt(2 ln 2) * sigma`` in pixels, isotropic (geometric mean of both
        moments), so a round spot reports one width.
    """
    arr = np.asarray(intensity, dtype=np.float64)
    total = arr.sum()
    if total <= 0 or not np.isfinite(total):
        return 0.0
    n = arr.shape[0]
    idx = np.arange(n, dtype=np.float64)
    py = arr.sum(axis=1) / total
    px = arr.sum(axis=0) / total
    cy = float((py * idx).sum())
    cx = float((px * idx).sum())
    var_y = float((py * (idx - cy) ** 2).sum())
    var_x = float((px * (idx - cx) ** 2).sum())
    sigma = float(np.sqrt(0.5 * (var_x + var_y)))
    return float(2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma)


def _propagated_fwhm(phase: np.ndarray, prop: physics.PropagationModel) -> float:
    """PSF width with the defocus inserted as a pupil-plane quadratic phase.

    The bench forward is a Fraunhofer transform, so ``dz`` has to be applied on
    the SLM plane (SLM pitch) before the FFT. Handing the pupil field to a
    free-space ASM kernel sampled at the CCD pitch is what produced a flat 1 px
    result: that geometry propagates a 3.9 um step, i.e. a field of view far
    smaller than any defocus structure, and the band limit then kept 1 bin.
    """
    grid = phase.shape[0]
    box = 2 * int(round(grid * 0.5))
    amp = np.sqrt(np.maximum(_gaussian_source(grid), 0.0))
    phase_box = _zoom(phase, box)
    amp_box = _zoom(amp, box)
    field = amp_box * np.exp(1j * phase_box)
    if prop.enabled and prop.dz_mm != 0.0:
        field = field * physics.defocus_phase(
            n=box,
            pixel_pitch_um=prop.pixel_pitch_um,
            dz_mm=prop.dz_mm,
            wavelength_nm=prop.wavelength_nm,
        )
    far = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
    return _fwhm(far)


def _gaussian_source(grid: int) -> np.ndarray:
    from ml.gsnet.dataset import make_source_intensity

    return make_source_intensity(grid, "gaussian")


def _zoom(arr: np.ndarray, box: int) -> np.ndarray:
    from scipy.ndimage import zoom

    return zoom(arr.astype(np.float64), box / arr.shape[0], order=1, mode="constant")


def _dz_slope(truth_by_probe: dict[str, np.ndarray], dz_mm: float) -> dict[str, Any]:
    """Move the width with ``dz`` on every probe, not just the first one."""
    rows: dict[str, dict[str, float]] = {}
    for name, phase in truth_by_probe.items():
        rows[name] = {
            "fwhm_at_0_mm": _propagated_fwhm(phase, physics.PropagationModel()),
            "fwhm_at_plus_dz_mm": _propagated_fwhm(
                phase, physics.PropagationModel(enabled=True, dz_mm=dz_mm)
            ),
            "fwhm_at_minus_dz_mm": _propagated_fwhm(
                phase, physics.PropagationModel(enabled=True, dz_mm=-dz_mm)
            ),
        }
    plus = float(np.mean([r["fwhm_at_plus_dz_mm"] for r in rows.values()]))
    minus = float(np.mean([r["fwhm_at_minus_dz_mm"] for r in rows.values()]))
    base = float(np.mean([r["fwhm_at_0_mm"] for r in rows.values()]))
    # Intensity is invariant to the sign of a defocus, so plus and minus must
    # agree. They are computed through two different phase maps, so they match
    # only to float tolerance: compare on a relative tolerance, not bitwise.
    rel_spread = abs(plus - minus) / max(1.0, base)
    resolved = rel_spread > 1e-3
    return {
        "dz_mm": dz_mm,
        "per_probe": rows,
        "mean_fwhm_at_0_mm": base,
        "mean_fwhm_at_plus_dz_mm": plus,
        "mean_fwhm_at_minus_dz_mm": minus,
        "relative_plus_minus_spread": rel_spread,
        "plus_minus_symmetric": not resolved,
        "resolved": resolved,
        "reading": (
            "正负离焦宽度差在 1e-3 相对量以内：强度对离焦符号不敏感，"
            "该 dz 只改变细节、不改变尺度"
            if not resolved
            else "正负离焦宽度差超过 1e-3 相对量，需检查符号约定"
        ),
    }


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


def load_frames(capture_dir: Path) -> dict[str, np.ndarray]:
    """Load the resampled model-grid frames for the three probes."""
    manifest = json.loads((capture_dir / "capture_manifest.json").read_text("utf-8"))
    frames: dict[str, np.ndarray] = {}
    for item in manifest["frames"]:
        name = item["label"]
        if name not in probes.PROBE_ORDER:
            continue
        source = Path(item["path"])
        if not source.exists():
            continue
        raw = np.load(source).astype(np.float64)
        cropped = bench.crop_bin(raw, tuple(int(v) for v in item["peak_xy"]))
        if name not in frames:
            frames[name] = cropped
    return frames


def run_all(
    capture_dir: Path,
    out_dir: Path,
    *,
    steps: int = 100,
    lr: float = 1.0,
    device: torch.device | None = None,
    sections: tuple[str, ...] = ("p1", "p2", "p3", "p4"),
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the requested sections and write every artefact under ``out_dir``."""
    emit = log or (lambda message: print(message, flush=True))
    device = device or torch.device("cpu")
    dtype = torch.float64
    if device.type == "cuda":
        # A float64 1944^2 FFT costs ~1.5 s per backward on this machine, which
        # puts a 100-step fit out of reach. The fit is a comparison between arms,
        # and both arms share one dtype, so the fit runs in float32 on the GPU.
        # The report says so; no frozen number is reproduced from this path.
        dtype = torch.float32
        emit("[device] cuda: fits run in float32 (float64 FFT path is CPU-bound)")
    truth = probes.known_phases()
    frames = load_frames(capture_dir)
    truth_present = {k: v for k, v in truth.items() if k in frames}
    started = time.time()
    results: dict[str, Any] = {
        "purpose": "offline repair of four bench-physics items before the full bench run",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "capture_dir": str(capture_dir),
        "frames_used": sorted(frames),
        "device": str(device),
        "fit_dtype": str(dtype),
        "sections": {},
    }
    if "p1" in sections:
        emit("[p1] encoding comparison")
        results["sections"]["p1"] = section_p1(truth_present)
        emit("[p1] done")
    if "p2" in sections:
        emit(f"[p2] pupil gate discrimination, {steps} LBFGS steps per arm")
        results["sections"]["p2"] = section_p2(
            frames, steps=steps, lr=lr, device=device, dtype=dtype
        )
        results["sections"]["p2"]["candidates"] = pupil_candidate_table()
        emit("[p2] done")
    camera = physics.CameraModel()
    if "p3" in sections:
        emit("[p3] camera sampling")
        results["sections"]["p3"] = section_p3(
            capture_dir, frames, truth_present, camera=camera
        )
    if "p4" in sections:
        emit("[p4] propagation / PSF scale")
        results["sections"]["p4"] = section_p4(truth_present, camera=camera)
    results["elapsed_s"] = time.time() - started
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "results.json", results)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--sections", default="p1,p2,p3,p4", help="comma separated subset"
    )
    args = parser.parse_args(argv)
    sections = tuple(s.strip().lower() for s in args.sections.split(",") if s.strip())
    unknown = sorted(set(sections) - {"p1", "p2", "p3", "p4"})
    if unknown:
        parser.error(f"unknown sections: {unknown}")
    out_dir = args.out or (DEFAULT_OUT / _utc_stamp())
    results = run_all(
        args.capture,
        out_dir,
        steps=args.steps,
        lr=args.lr,
        device=torch.device(args.device),
        sections=sections,
    )
    print(json.dumps({"out_dir": str(out_dir), "summary": _summary(results)}, indent=2))
    return 0


def _summary(results: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    p1 = results["sections"].get("p1")
    if p1:
        out["p1"] = {
            name: {
                mode: round(arm["residual_vs_historical_reference"], 6)
                for mode, arm in probe["arms"].items()
            }
            for name, probe in p1["probes"].items()
        }
        out["p1"]["lut_disclosure"] = (
            "LUT 为 provisional，反演标注不可信、未激活；本轮只报告在该判别实验下的"
            "差异，不报告为 LUT 可用"
        )
    p2 = results["sections"].get("p2")
    if p2:
        out["p2"] = {
            arm: {
                name: round(probe["floor_residual"], 4)
                for name, probe in entry["probes"].items()
            }
            for arm, entry in p2["probes"].items()
        }
    p3 = results["sections"].get("p3")
    if p3:
        out["p3"] = {
            "inconsistent_items": [
                r["item"] for r in p3["table"] if not r["consistent"]
            ],
            "noise_floor_relative_l2": round(
                p3["noise_floor"]["noise_floor_relative_l2"], 6
            ),
            "remap": {
                name: {
                    "raw": round(v["raw_relative_l2_vs_frame"], 4),
                    "remapped": round(v["remapped_relative_l2_vs_frame"], 4),
                    "resolved": v["remap_gain_vs_floor"]["resolved"],
                }
                for name, v in p3["differences"].items()
            },
        }
    p4 = results["sections"].get("p4")
    if p4:
        out["p4"] = {
            "measured_fwhm_grid_px": round(p4["measured_flat_fwhm_grid_px"], 4),
            "forward_fwhm_grid_px": round(p4["forward_psf_fwhm_grid_px"], 4),
            "forward_over_measured": round(p4["forward_over_measured"], 4),
            "same_order_of_magnitude": p4["same_order_of_magnitude"],
            "f_t_from_psf_mm": round(p4["diopter_probe"]["f_t_from_psf_mm"], 2),
            "dz_from_diopter_mm": round(p4["diopter_probe"]["dz_from_diopter_mm"], 2),
        }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
