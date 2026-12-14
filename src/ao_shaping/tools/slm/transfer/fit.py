"""Offline transfer of a compact physical forward model using recorded CCD data.

No device imports. Geometry uses the recorded ramp pairs. Each individual stage
fits and selects its iteration on training phases only; automatic stage selection
uses validation phases and therefore requires subsequent independent CCD checks.
Exposure division assumes a linear camera response, recorded as an assumption.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates


from ao_shaping.tools.slm.transfer.capture import clock
from ao_shaping.tools.slm.transfer.device import DEVICE_CHOICES, resolve_device
from ao_shaping.tools.slm.transfer.radiometry import count_rate

from .parallel_fit import EarlyStopper


def spot(row):
    if "spot_xy" in row:
        return np.asarray(row["spot_xy"], dtype=float)
    return np.array([row["spot"][f"centroid_{axis}"] for axis in ("x", "y")])


def load_flat_frame_file(path) -> np.ndarray:
    """严格读入显式指定的平场参照帧 (``.npz`` 取 ``frame`` 键, ``.npy`` 取数组)。

    ``fit`` 的正常探测路径对侧车缺键是宽容的 (退回零点判比), 但 ``--flat-frame``
    是操作者的明确决定: 文件缺失或读不出必须报错, 不能悄悄沿用检查点原点。
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"flat reference frame not found: {target}")
    try:
        if target.suffix == ".npz":
            with np.load(target, allow_pickle=False) as payload:
                frame = payload["frame"]
        else:
            frame = np.load(target, allow_pickle=False)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"unreadable flat reference frame {target}: {exc!r}") from exc
    values = np.asarray(frame, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError(
            f"flat reference frame {target} must be a nonempty 2D camera frame, "
            f"got shape {values.shape}")
    return values


def geometry(rows):
    """Fit full 2D ramp displacement; preserve sign and both CCD axes.

    Only ``split == "calibration"`` ramp rows may define the matrix: a
    validation/test ramp deliberately probes the held-out phase and must not
    leak into the geometry estimate.  Historical captures are all
    ``calibration``, and a row that declares no split at all (the in-memory
    capture manifest before the fitter assigns splits) keeps the historical
    behaviour of being usable, so their matrix is unchanged.
    """
    ramps = [row for row in rows if row.get("split", "calibration") == "calibration"]
    slopes = {"x": [], "y": []}
    for row in ramps:
        if not row["label"].startswith("ramp_"):
            continue
        _, axis, period, sign = row["label"].split("_")
        if int(sign) != 1:
            continue
        negative = next((other for other in ramps
                         if other["label"] == f"ramp_{axis}_{period}_-1"
                         and other.get("branch") == row.get("branch")), None)
        if negative is None:
            raise ValueError(f"missing negative ramp: {row['label']}")
        slopes[axis].append((spot(row) - spot(negative)) * float(period) / 2)
    if any(not values for values in slopes.values()):
        raise ValueError("both ramp axes required")
    matrix = np.stack([np.mean(slopes[axis], axis=0) for axis in ("x", "y")], axis=1)
    if not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 100:
        raise ValueError("degenerate camera geometry")
    spread = {axis: np.asarray(values).tolist() for axis, values in slopes.items()}
    return matrix, spread


def effective_ramp_matrix(matrix, correction):
    """Ramp matrix equivalent to a camera->panel correction ``G``.

    The fit uses ``inverse_eff = inv(matrix) @ G`` as its camera->panel map, so
    the matching panel->camera ramp matrix is
    ``inv(inverse_eff) = inv(G) @ matrix``.  Solved with numpy so the exported
    checkpoint never depends on the fitted torch tensors; ``G = I`` returns
    ``matrix`` bit-for-bit unchanged.
    """
    base = np.asarray(matrix, dtype=np.float64)
    gain = np.asarray(correction, dtype=np.float64)
    if np.array_equal(gain, np.eye(2)):
        return base
    return np.linalg.solve(gain, base)


def valid(row, full_scale=None):
    """Whether a captured row may enter the fit.

    The peak gate is a *fraction* of the row's own full scale. It used to be a
    hardcoded ``peak < 250``: correct for Mono8 and silently wrong for every
    other depth — a Mono12 capture (peaks near 4095) fails it for every row, so
    ``load_dataset`` reported "no usable rows" instead of a bit-depth problem.
    """
    scale = full_scale if full_scale is not None else row.get("full_scale", 255)
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        scale = 255.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 255.0
    try:
        peak = float(row.get("peak", scale))
    except (TypeError, ValueError):
        peak = scale
    return (row.get("settled", {}).get("settled", True)
            and row.get("exposure_status", row.get("exposure_setting", {}).get("status", "ok")) == "ok"
            and peak < 250 / 255 * scale
            and float(row["exposure_ms"]) > 0)


def load_dataset(directory, size, span, samples=None, *, train_all=False,
                 return_noise=False):
    """Assemble training/validation pairs from a capture manifest.

    ``samples`` is an optional ``{manifest "file": payload}`` mapping — the
    capture stage's in-memory measurements (``capture.capture`` returns exactly
    that). When given, the payload comes from there instead of
    ``np.load(directory / row["file"])``; the manifest and ``config.json`` are
    still read from ``directory`` because they are small metadata that stays on
    disk either way. A payload only has to carry what the fit reads:
    ``model_phase`` and ``raw_frames``.

    The ``panel_gray`` marker keeps old on-disk datasets on their resampling
    path: a payload with neither ``panel_gray`` nor ``panel_phase`` (the
    in-memory form) is a control-grid capture by construction.

    ``train_all=False`` keeps the historical split: the returned ``train`` mask
    marks exactly the ``split == "train"`` rows. Setting ``train_all=True``
    folds validation/test rows into the training set (the returned ``train``
    mask is all-true), which is what a re-fit after a failed acceptance round
    uses to squeeze more performance from the fixed data. The two-phase guard
    is skipped in that mode, since a deliberately single-fold dataset is legal.

    ``return_noise=True`` appends an eighth element: a
    ``{manifest "file": repeat_noise | None}`` map derived **only** from repeated
    ``raw_frames`` within the fitted window. A single-frame payload yields
    ``None`` (noise indeterminate -> unweighted, never invented). The historical
    seven-tuple return is unchanged when this flag is off.
    """
    rows = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    usable = [row for row in rows if valid(row)]
    matrix, ramp_samples = geometry(usable)
    references = [row for row in usable if row["label"] == "reference_start"]
    if not references:
        raise ValueError("valid reference_start required")
    centre = spot(references[0])
    yy, xx = np.mgrid[-span:span+1:2, -span:span+1:2]
    xy = np.stack((xx + round(centre[0]), yy + round(centre[1])), axis=-1)
    selected = [row for row in usable if row.get("split") in {"train", "test", "validation"}]
    phases, images = [], []
    repeat_noise = {}
    for row in selected:
        payload = samples[row["file"]] if samples is not None else np.load(directory / row["file"])
        has_window_marker = "window_span" in payload
        row_noise = None
        try:
            model_phase = np.asarray(payload["model_phase"])
            # New captures store exactly the control grid that was displayed.
            if model_phase.shape == (size, size) and ("panel_gray" in payload or "panel_phase" not in payload):
                phase = model_phase
            else:
                panel = np.zeros((1920, 1920), dtype=np.float32)
                panel[:1200] = payload["panel_phase"]
                gy, gx = np.mgrid[:size, :size] * (1920 / size)
                phase = map_coordinates(panel, [gy, gx], order=1)
            raw_frames = np.asarray(payload["raw_frames"])
            frame = raw_frames.mean(0)
            if return_noise:
                # F04: noise comes only from actual repeated frames. One frame
                # -> None (indeterminate -> unweighted), never an invented value.
                if raw_frames.shape[0] >= 2:
                    if has_window_marker:
                        noise_map = raw_frames.std(0, ddof=1)
                    else:
                        noise_map = raw_frames[:, xy[..., 1].astype(int),
                                               xy[..., 0].astype(int)].std(0, ddof=1)
                    row_noise = float(np.sqrt(np.mean(noise_map ** 2)))
            # 在 ``finally`` 关闭 NpzFile 前提取标记，之后只读数组不碰载荷。
            span_marker = int(payload["window_span"]) if has_window_marker else None
        finally:
            if hasattr(payload, "close"):
                payload.close()
        if return_noise:
            repeat_noise[row["file"]] = row_noise
        if has_window_marker:
            # ``raw_frames`` 在采集时已裁剪到分析窗口：``frame`` 即
            # 窗口网格，顺序与 ``xy`` 同式（``np.mgrid[-span:span+1:2]``
            # 步长 2，每维 ``span+1`` 点），直接送入 ``count_rate``，无需
            # 再按绝对坐标索引全幅帧。
            if frame.shape != xy.shape[:2]:
                raise ValueError(
                    f"window_span marker {span_marker} does not match "
                    f"raw_frames shape {frame.shape} (expected {xy.shape[:2]})"
                )
            images.append(count_rate(frame, row))
        else:
            if xy[..., 0].min() < 0 or xy[..., 1].min() < 0 or xy[..., 0].max() >= frame.shape[1] or xy[..., 1].max() >= frame.shape[0]:
                raise ValueError("fixed camera window extends beyond sensor")
            images.append(count_rate(frame[xy[..., 1].astype(int), xy[..., 0].astype(int)], row))
        phases.append(phase)
    train = np.array([row["split"] == "train" for row in selected])
    if train_all:
        train = np.ones(train.shape, dtype=bool)
    elif not train.any() or train.all():
        raise ValueError("independent training and validation phases required")
    result = (selected, np.stack(phases), np.stack(images), xy, matrix,
              ramp_samples, train)
    return result + (repeat_noise,) if return_noise else result


def metrics(predictions, measured):
    results = []
    for prediction, target in zip(predictions, measured):
        cv_p = float(prediction.std() / max(float(prediction.mean()), 1e-9))
        cv_t = float(target.std() / max(float(target.mean()), 1e-9))
        p, t = prediction.ravel(), target.ravel()
        results.append(dict(correlation=float(np.corrcoef(p, t)[0, 1]),
                            cv_prediction=cv_p, cv_measured=cv_t, cv_abs_error=abs(cv_p-cv_t),
                            relative_l2=float(np.linalg.norm(p-t)/max(np.linalg.norm(t), 1e-9))))
    return results


def _differential_label_parts(label):
    """Return ``(base, sign)`` for a ``..._+``/``..._-`` probe label, else None."""
    if not isinstance(label, str):
        return None
    base, sep, sign = label.rpartition("_")
    if sep and base and sign in ("+", "-"):
        return base, sign
    return None


def _diff_cosine_beta(predicted, measured):
    """Centered direction cosine and least-squares beta of two difference maps."""
    pc = np.asarray(predicted, dtype=float) - np.asarray(predicted, dtype=float).mean()
    mc = np.asarray(measured, dtype=float) - np.asarray(measured, dtype=float).mean()
    denom = float(np.linalg.norm(pc) * np.linalg.norm(mc))
    if denom <= 1e-12:
        return float("nan"), float("nan")
    cosine = float(np.dot(pc, mc) / denom)
    mc_sq = float(np.dot(mc, mc))
    beta = float(np.dot(pc, mc) / mc_sq) if mc_sq > 1e-12 else float("nan")
    return cosine, beta


def build_differential_supervision(rows, images, noise, *, train=None, weight=0.25):
    """Assemble matched ``+``/``-`` differential pairs for F04 supervision.

    A pair is two rows whose labels share a base and end in ``_+``/``_-``.
    Its measured differential is ``images[plus] - images[minus]``. Per-pair
    weights come **only** from repeated frames via ``noise`` (inverse variance,
    normalized to mean 1); a member with no repeats makes the pair unweighted.
    When ``train`` is given, only pairs whose members are both training rows
    contribute, so a held-out validation member can never leak into the
    differentiable training objective.  Returns ``None`` when the dataset has no
    complete pair, so a historical dataset keeps the fit bit-for-bit identical.
    """
    grouped = {}
    for index, row in enumerate(rows):
        parts = _differential_label_parts(row.get("label", ""))
        if parts is None:
            continue
        base, sign = parts
        grouped.setdefault(base, {})[sign] = index
    pairs = []
    for base, signs in grouped.items():
        if set(signs) != {"+", "-"}:
            continue  # an unmatched sign cannot form a differential
        iplus, iminus = signs["+"], signs["-"]
        if train is not None and not (train[iplus] and train[iminus]):
            continue  # validation/test member must not leak into training
        meas_diff = (np.asarray(images[iplus], dtype=float)
                     - np.asarray(images[iminus], dtype=float))
        nplus = noise.get(rows[iplus]["file"]) if noise else None
        nminus = noise.get(rows[iminus]["file"]) if noise else None
        if nplus is None or nminus is None:
            pair_weight = 1.0  # no repeats -> indeterminate -> unweighted
        else:
            pair_noise = float(np.hypot(float(nplus), float(nminus)))
            pair_weight = 1.0 / max(pair_noise * pair_noise, 1e-12)
        pairs.append(dict(key=base, plus=iplus, minus=iminus,
                          meas_diff=meas_diff, weight=pair_weight))
    if not pairs:
        return None
    mean_weight = float(np.mean([pair["weight"] for pair in pairs]))
    for pair in pairs:
        pair["weight"] /= mean_weight
    return dict(pairs=pairs, weight=float(weight))


def differential_supervision_term(prediction, differential):
    """Differentiable differential term plus per-pair usability verdicts.

    The term penalizes centered direction mismatch ``1 - cos(pred_diff,
    meas_diff)``; a reversed differential gives cos<0 and therefore a penalty
    >1 instead of a reward. The verdict is a post-hoc accept/reject gate
    (cosine >= 0.8 and beta in [0.75, 1.25]) so a wrong direction is never
    reported as usable. It is *not* the loss: F04 requires supervision in the
    differentiable objective, not another correlation metric.
    """
    import torch
    pairs = differential["pairs"]
    term = prediction.new_zeros(())
    verdicts = []
    for pair in pairs:
        pd = prediction[pair["plus"]] - prediction[pair["minus"]]
        md = torch.as_tensor(pair["meas_diff"], dtype=prediction.dtype,
                             device=prediction.device)
        pc, mc = pd - pd.mean(), md - md.mean()
        cos_tensor = (pc * mc).sum() / (pc.norm() * mc.norm()).clamp_min(1e-9)
        term = term + pair["weight"] * (1.0 - cos_tensor)
        cosine, beta = _diff_cosine_beta(pd.detach().cpu().numpy(), pair["meas_diff"])
        verdicts.append(dict(
            key=pair["key"], weight=float(pair["weight"]),
            direction_cosine=cosine, beta=beta,
            usable=bool(np.isfinite(cosine) and cosine >= 0.8
                        and np.isfinite(beta) and 0.75 <= beta <= 1.25),
        ))
    term = term / max(len(pairs), 1)
    return differential["weight"] * term, verdicts


def _require_physical_checkpoint(checkpoint):
    """F02: reject a checkpoint that is not a physical forward-model checkpoint.

    ``build_fit_model`` warm-starts from a *physical* checkpoint
    (``frozen_parameters.json``, a standalone parameters JSON, or the legacy
    ``config.json`` -> ``source`` -> ``result.json`` chain).  An empirical
    response-matrix capture (``capture_response``/``response`` output: ``*_probe``
    or ``*_arrays`` arrays and an empirical ``result.json``, no
    ``frozen_parameters.json``) records a measured camera response, not a physical
    model, and must be rejected explicitly instead of silently producing a
    nonsense fit.  Missing or non-physical checkpoints fail closed with a clear
    message.
    """
    ckpt = Path(checkpoint)
    if ckpt.is_file():
        if ckpt.suffix.lower() in (".h5", ".npz", ".npy"):
            raise ValueError(
                f"checkpoint {ckpt} is an empirical response-matrix file, not a "
                "physical forward-model checkpoint (expected frozen_parameters.json)"
            )
        return ckpt
    if not ckpt.is_dir():
        raise FileNotFoundError(f"checkpoint does not exist: {ckpt}")
    if (ckpt / "frozen_parameters.json").is_file():
        return ckpt
    # Legacy physical chain (config.json -> source -> fit -> result.json) is
    # legal; an empirical response capture is not.  Distinguish by markers.
    if (ckpt / "config.json").is_file():
        empirical = sorted(set(ckpt.glob("*_probe.npz")) | set(ckpt.glob("*_arrays.npz")))
        if empirical:
            raise ValueError(
                f"checkpoint {ckpt} is an empirical response-matrix capture "
                f"(found {empirical[0].name}), not a physical forward-model checkpoint"
            )
        return ckpt
    raise FileNotFoundError(
        f"no physical checkpoint in {ckpt}: missing frozen_parameters.json "
        "and config.json"
    )


@dataclass
class FitComponents:
    """Assembled fit state shared by :func:`fit` and the parallel worker."""
    model: "Any"
    rows: list
    phases: np.ndarray
    images: np.ndarray
    xy: np.ndarray
    matrix: np.ndarray
    ramp_samples: dict
    train: np.ndarray
    frozen: "Any"
    old: "Any"
    measured_origin: np.ndarray
    kernel: "Any"
    exposure_values: np.ndarray
    #: F04：可选差分监督规格（``build_differential_supervision`` 的产物）。
    #: ``None`` = 关闭，fit_loss 的损失与 entry 与历史逐位一致。
    differential: "Any" = None
    #: ``measured_origin`` 的来源：``"reference_row"``（历史口径）或 ``"flat_peak"``。
    origin_source: str = "reference_row"


def build_fit_model(dataset, checkpoint, *, span, device=None, adaptation="full",
                   amplitude_center_lr=None, radiometry="exposure", samples=None,
                   train_all=False, learn_geometry=False, learn_psf=False,
                   psf_sigma_init=None, psf_sigma_max=8.0,
                   command_panel_layout=None, grid_size=None, phase_gain=None,
                   registration_scale=None, phase_sign=None, phase_sign_scope=None,
                   learn_lowfreq=False, lowfreq_sigma_panel_px=None,
                   lowfreq_gain_init=None, flat_frame=None):
    """Assemble a physical-forward fit model from a recorded dataset.

    Shared by :func:`fit` (offline) and the headless parallel worker. The model is
    warm-started from ``checkpoint`` and built fresh each call, so a monitoring
    worker can rebuild it per poll without touching this code. The caller owns
    the iteration loop.

    ``samples`` is the capture stage's in-memory ``{manifest "file": payload}``
    mapping (see :func:`load_dataset`). It must be threaded through here, not
    just through :func:`load_dataset`: the extraction of this function dropped it
    once (commit a35d5af0), and the symptom is a crash in the **fit** stage on a
    capture that succeeded — ``save_dataset=False`` means no ``sample_*.npz`` was
    ever written, so the disk fallback raises ``FileNotFoundError`` on a file that
    was never supposed to exist (2026-11-03 19:26 session, ``sample_0009.npz``).

    ``command_panel_layout`` / ``grid_size`` / ``phase_gain`` /
    ``registration_scale`` describe the physical model, not fitted state.  Their
    ``None`` defaults mean "take it from the checkpoint"; passing a value overrides
    the checkpoint for this fit only.

    ``flat_frame`` (issue #247 camera-origin alignment) is a full camera frame
    whose peak becomes the model/camera origin and therefore re-anchors the
    sampling grid.  ``None`` keeps the historical reference-row spot origin
    bit-for-bit, so an existing refit reproduces itself; a frame that cannot be
    located raises instead of silently mixing two origins.

    ``learn_lowfreq`` opts into the low-frequency command-phase contrast DOF
    (``lowfreq_gain``, plus ``lowfreq_sigma_panel_px``).  Off by default, so the
    historical model is unchanged.  ``None`` init warm-starts from the
    checkpoint's own gain (floored at 0.05 so the logit stays finite).
    """
    import torch
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward, flat_peak_origin, load_frozen_parameters,
    )
    from ao_shaping.algorithm.signal_processing.physical_forward_fit import PhysicalForwardFit
    from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase
    from .adaptation import configure_adaptation

    dataset = Path(dataset)
    _require_physical_checkpoint(checkpoint)
    old = load_frozen_parameters(checkpoint).effective_parameters()
    # Model configuration (panel layout / model grid / phase gain / registration
    # scale) is checkpoint state, not fitted output.  A caller may override it, but
    # when omitted it must come from the checkpoint so the refit reproduces the
    # frozen model instead of silently taking ``PhysicalForwardFit``'s defaults
    # (issue: the export path dropped these four fields).
    layout = str(old.command_panel_layout if command_panel_layout is None
                 else command_panel_layout)
    model_grid = int(old.grid_size if grid_size is None else grid_size)
    gain = float(old.phase_gain if phase_gain is None else phase_gain)
    reg_scale = float(old.registration_scale if registration_scale is None
                      else registration_scale)
    # Command-phase polarity (issue #235): a propagation convention, not a fitted
    # output.  The checkpoint's own value is the default so a refit reproduces the
    # frozen model; a caller may override it to test the negated hypothesis.
    sign = float(old.phase_sign if phase_sign is None else phase_sign)
    sign_scope = str(old.phase_sign_scope if phase_sign_scope is None
                     else phase_sign_scope)
    device = resolve_device(device)
    # Only the retrain loop deviates from the historical split, so ``train_all``
    # is passed *only* when it is set; ``return_noise`` is now always requested
    # (differential supervision needs the per-repeat noise), so replacement
    # ``load_dataset`` callables must accept it.
    load_kwargs: dict[str, Any] = {"samples": samples, "return_noise": True}
    if train_all:
        load_kwargs["train_all"] = True
    rows, phases, images, xy, matrix, ramp_samples, train, repeat_noise = load_dataset(
        dataset, old.grid_size, span, **load_kwargs)
    differential = build_differential_supervision(rows, images, repeat_noise,
                                                  train=train)
    manifest_rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    reference_row = next(row for row in manifest_rows
                        if row["label"] == "reference_start" and valid(row))
    measured_origin = spot(reference_row)
    origin_source = "reference_row"
    if flat_frame is not None:
        # issue #247: the flat frame is this session's optical origin; the
        # reference-row spot (a shaped/corrected frame) biases the centroid.
        detected = flat_peak_origin(np.asarray(flat_frame, dtype=np.float64))
        if detected is None:
            raise ValueError(
                "flat_frame has no locatable peak (constant or non-finite frame); "
                "pass flat_frame=None to keep the reference-row origin")
        measured_origin = np.asarray(detected, dtype=float)
        origin_source = "flat_peak"
    initial = replace(old, ramp_matrix=tuple(tuple(x) for x in matrix))
    frozen = FrozenDefocusForward(initial, xy, device=device)
    basis = {4: frozen.z4.detach().cpu().numpy()}
    if frozen.residual_basis is not None:
        basis.update({j: b.detach().cpu().numpy()
                      for j, b in zip(frozen.residual_modes, frozen.residual_basis)})
    # ``PhysicalForwardFit`` optimises Z5..Z11 and indexes ``basis_arrays[j]`` for
    # every one of them, so a checkpoint that declares no residual modes (an empty
    # ``residual_noll_radians``, e.g. an older M1/M3 export) or only some of them
    # would fail the fit with a KeyError. Fill the gap with the same fallback
    # ``PhysicalForwardFit`` uses when no basis is passed at all: the bare mode on
    # the control grid.
    for j in range(5, 12):
        if j not in basis:
            basis[j] = np.nan_to_num(
                generate_zernike_phase({j: 1.0}, (old.grid_size, old.grid_size)))
    # Global registration (issue #237) is carried in from the checkpoint and is not
    # fitted here, so the refit sees the same camera correspondence the frozen model did.
    # The trainable static CCD PSF is also opt-in.  When its start value is omitted
    # it reuses the checkpoint's sigma if that one is physical (> 0); a frozen
    # ``sigma_ccd_px = 0.0`` means "no blur" and is not a useful start for a
    # trainable Gaussian, so 1.0 px is used instead.
    if learn_psf and psf_sigma_init is None:
        old_sigma = float(old.sigma_ccd_px)
        initial_psf_sigma = old_sigma if old_sigma > 0 else 1.0
    else:
        initial_psf_sigma = 1.0 if psf_sigma_init is None else float(psf_sigma_init)
    # Low-frequency command-phase contrast (default off).  Its sigma is model
    # configuration carried over from the checkpoint; the gain starts at the
    # checkpoint's value unless an explicit init overrides it.  The 0.05 floor
    # keeps the logit finite if a previous fit drove the gain to ~0.
    lowfreq_sigma = float(old.lowfreq_sigma_panel_px if lowfreq_sigma_panel_px is None
                          else lowfreq_sigma_panel_px)
    lowfreq_init = float(old.lowfreq_gain if lowfreq_gain_init is None else lowfreq_gain_init)
    if learn_lowfreq:
        lowfreq_init = max(0.05, lowfreq_init)
    model = PhysicalForwardFit(phases, images, xy, matrix, 0., train, old.amplitude_center_xy,
                              learn_amplitude=True, initial_defocus=old.defocus_diopter,
                              learn_residual=True, fft_size=old.fft_size, pixel_samples=old.pixel_samples,
                              basis_arrays=basis, batch_size=4, device=device,
                              registration_shift_ccd_px=old.registration_shift_ccd_px,
                              registration_scale=reg_scale, phase_gain=gain,
                              grid_size=model_grid, command_panel_layout=layout,
                              phase_sign=sign, phase_sign_scope=sign_scope,
                              learn_geometry=bool(learn_geometry),
                              learn_psf=bool(learn_psf),
                              initial_psf_sigma_ccd_px=initial_psf_sigma,
                              psf_sigma_max_ccd_px=float(psf_sigma_max),
                              learn_lowfreq=bool(learn_lowfreq),
                              lowfreq_sigma_panel_px=lowfreq_sigma,
                              lowfreq_gain_init=lowfreq_init)
    with torch.no_grad():
        model.origin.copy_(torch.tensor(measured_origin))
        model.log_width.copy_(torch.tensor(old.amplitude_width_xy).log())
        model.residual.copy_(torch.tensor([old.residual_noll_radians.get(j, 0) for j in model.residual_modes]))
    configure_adaptation(model, adaptation, learn_geometry=bool(learn_geometry),
                         learn_psf=bool(learn_psf))
    if amplitude_center_lr is not None:
        if not np.isfinite(amplitude_center_lr) or amplitude_center_lr <= 0:
            raise ValueError("amplitude_center_lr must be finite and positive")
        for group in model.optimizer.param_groups:
            if any(parameter is model.center for parameter in group["params"]):
                group["lr"] = amplitude_center_lr
    owner = {id(model.d): "d", id(model.origin): "origin", id(model.center): "center",
             id(model.log_width): "log_width", id(model.residual): "residual"}
    if getattr(model, "psf_raw", None) is not None:
        owner[id(model.psf_raw)] = "psf_raw"
    if getattr(model, "lowfreq_raw", None) is not None:
        owner[id(model.lowfreq_raw)] = "lowfreq_gain"
    for group in model.optimizer.param_groups:
        group.setdefault("name", owner.get(id(group["params"][0]), "unknown"))
    return FitComponents(model=model, rows=rows, phases=phases, images=images, xy=xy,
                        matrix=matrix, ramp_samples=ramp_samples, train=train, frozen=frozen,
                        old=old, measured_origin=measured_origin, kernel=frozen._blaze_kernel,
                        exposure_values=np.asarray([row["exposure_ms"] for row in rows]),
                        differential=differential, origin_source=origin_source)


def fit_loss(model, comps, radiometry_mode="exposure", iteration=0):
    """One forward pass + loss + provenance entry. No backward / step / file write."""
    import torch
    from torch.nn.functional import conv2d
    from .radiometry import fit_radiometry

    started = clock()
    prediction = model.prediction()
    # A trainable static CCD PSF replaces ``comps.kernel`` (never both: that
    # would double-convolve).  Disabled or absent -> the frozen kernel exactly.
    psf_kernel = getattr(model, "psf_kernel", None)
    kernel = psf_kernel() if callable(psf_kernel) else None
    if kernel is None:
        kernel = comps.kernel
    if kernel is not None:
        prediction = conv2d(prediction[:, None], kernel, padding=12)[:, 0]
    optical_prediction = prediction.detach().cpu().numpy()
    _, radiometry = fit_radiometry(optical_prediction, comps.images, comps.exposure_values,
                                  comps.train, mode=radiometry_mode)
    scale, offset = radiometry["gain"], radiometry["background"]
    exposure_tensor = torch.as_tensor(comps.exposure_values[:, None, None],
                                     dtype=prediction.dtype, device=prediction.device)
    prediction = prediction * scale + offset + radiometry["bias_counts"] / exposure_tensor
    p = prediction[model.train_mask]
    target = model.images[model.train_mask]
    target_mean = target.mean((1, 2), keepdim=True).clamp_min(1e-9)
    target_cv = target.std((1, 2), correction=0) / target_mean[:, 0, 0]
    normalized = p / p.mean((1, 2), keepdim=True).clamp_min(1e-9)
    cv = p.std((1, 2), correction=0) / p.mean((1, 2)).clamp_min(1e-9)
    target_normalized = target / target_mean
    relative_mse = (((normalized - target_normalized) ** 2).mean((1, 2))
                    / target_normalized.square().mean((1, 2)).clamp_min(1e-9)).mean()
    pc, tc = p.flatten(1), target.flatten(1)
    pc, tc = pc - pc.mean(1, keepdim=True), tc - tc.mean(1, keepdim=True)
    correlation_loss = (1 - (pc * tc).sum(1) / (pc.norm(dim=1) * tc.norm(dim=1)).clamp_min(1e-9)).mean()
    loss = correlation_loss + .25 * relative_mse + .25 * ((cv - target_cv) / target_cv.clamp_min(.1)).square().mean()
    # F04: differential supervision in the *differentiable* objective, not a
    # second correlation metric. Off (no +/- pairs) -> no term, bit-identical
    # loss and entry. Wrong directions are penalised (1 - cos > 1) and reported
    # unusable, and weights come only from repeated frames.
    differential_verdicts = None
    if getattr(comps, "differential", None) is not None:
        differential_term, differential_verdicts = differential_supervision_term(
            prediction, comps.differential)
        loss = loss + differential_term
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite training loss; prior snapshots retained")
    sigma_getter = getattr(model, "psf_sigma_value", None)
    sigma_ccd_px = sigma_getter() if callable(sigma_getter) else None
    if sigma_ccd_px is None:
        sigma_ccd_px = comps.old.sigma_ccd_px
    params = dict(defocus_diopter=float(model.d.detach()), origin=model.origin.detach().tolist(),
                  amplitude_center=model.center.detach().tolist(),
                  amplitude_width=model.log_width.detach().exp().tolist(),
                  residual_noll_radians={str(j): float(v) for j, v in zip(model.residual_modes, model.residual.detach())},
                  gain=1., background=0., sigma_ccd_px=sigma_ccd_px,
                  # Physical-model configuration: the promoted checkpoint must
                  # carry it, otherwise reloading falls back to the dataclass
                  # defaults (1.0 / "control_grid") and silently changes the model.
                  command_panel_layout=str(model.command_panel_layout),
                  grid_size=int(model.size), phase_gain=float(model.phase_gain),
                  registration_scale=float(model.registration_scale),
                  # Low-frequency command-phase contrast: always exported, so a
                  # promoted checkpoint carries the (possibly fitted) gain and
                  # the sigma it was fitted with.  1.0 when the DOF is off.
                  lowfreq_gain=model.lowfreq_gain_value(),
                  lowfreq_sigma_panel_px=float(model.lowfreq_sigma))
    predicted = prediction.detach().cpu().numpy()
    params.update(radiometry)
    correction = model.geometry_value()
    entry = dict(iteration=iteration, loss=float(loss.detach()), parameters=params,
                 metrics=metrics(predicted, comps.images),
                 base_ramp_matrix=comps.matrix.tolist(),
                 learned_geometry_correction=correction.tolist(),
                 effective_ramp_matrix=effective_ramp_matrix(comps.matrix, correction).tolist(),
                 **started,
                 end_monotonic_ns=__import__("time").monotonic_ns())
    if differential_verdicts is not None:
        entry["differential"] = differential_verdicts
    return loss, entry, predicted


def _flatten_parameters(parameters):
    """Flatten one iteration's parameter dict to ``{name: float}`` (debug-weights).

    Gives a stable, plot-friendly key set for the per-iteration weight trace:
    ``origin`` / ``amplitude_center`` / ``amplitude_width`` are lists and
    ``residual_noll_radians`` is a dict, so both are expanded to ``name_index``
    keys. Only numbers are kept.
    """
    flat = {
        "defocus_diopter": float(parameters["defocus_diopter"]),
        "gain": float(parameters.get("gain", 0.0)),
        "background": float(parameters.get("background", 0.0)),
        "sigma_ccd_px": float(parameters.get("sigma_ccd_px", 0.0)),
        "lowfreq_gain": float(parameters.get("lowfreq_gain", 1.0)),
    }
    for key in ("origin", "amplitude_center", "amplitude_width"):
        values = parameters.get(key) or []
        for index, value in enumerate(values):
            flat[f"{key}_{index}"] = float(value)
    for mode, value in (parameters.get("residual_noll_radians") or {}).items():
        flat[f"residual_noll_{mode}"] = float(value)
    return flat


def _write_weight_trajectory(debug_dir, trajectory):
    """Write ``weights_trajectory.npz`` + ``weights_summary.json`` (debug-weights).

    ``trajectory`` is the per-iteration list of :func:`_flatten_parameters`
    dicts. The summary reports each parameter's first→last change and its
    largest single-iteration step — the direct answer to "did the weights move
    during training".
    """
    if not trajectory:
        return
    keys = sorted({key for row in trajectory for key in row})
    arrays = {
        key: np.array([row.get(key, np.nan) for row in trajectory], dtype=float)
        for key in keys
    }
    np.savez_compressed(
        debug_dir / "weights_trajectory.npz",
        iterations=np.arange(len(trajectory)),
        **arrays,
    )
    summary = {}
    for key, values in arrays.items():
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        summary[key] = {
            "first": float(finite[0]),
            "last": float(finite[-1]),
            "delta": float(finite[-1] - finite[0]),
            "max_abs_step": (
                float(np.max(np.abs(np.diff(finite)))) if finite.size > 1 else 0.0
            ),
        }
    (debug_dir / "weights_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def fit(args):
    adaptation = getattr(args, "adaptation", "full")
    if adaptation == "auto":
        return fit_adaptive(args)
    if adaptation not in {"full", "alignment"}:
        raise ValueError("unknown adaptation mode")
    flat_arg = getattr(args, "flat_frame", None)
    if isinstance(flat_arg, np.ndarray):
        flat_frame, flat_frame_source = flat_arg, "in-memory"
    elif flat_arg is None:
        flat_frame, flat_frame_source = None, None
    else:
        # Fail before creating ``out``: an unreadable explicit reference must not
        # leave a half-made run directory that looks like a completed fit.
        flat_frame = load_flat_frame_file(flat_arg)
        flat_frame_source = str(Path(flat_arg).resolve())
    comps = build_fit_model(args.dataset, args.checkpoint, span=args.span,
                            device=getattr(args, "device", None),
                            adaptation=adaptation,
                            amplitude_center_lr=getattr(args, "amplitude_center_lr", None),
                            radiometry=getattr(args, "radiometry", "exposure"),
                            samples=getattr(args, "samples", None),
                            train_all=bool(getattr(args, "train_all", False)),
                            learn_geometry=bool(getattr(args, "learn_geometry", False)),
                            learn_psf=bool(getattr(args, "learn_psf", False)),
                            psf_sigma_init=getattr(args, "psf_sigma_init", None),
                            psf_sigma_max=float(getattr(args, "psf_sigma_max", 8.0)),
                            learn_lowfreq=bool(getattr(args, "learn_lowfreq", False)),
                            lowfreq_sigma_panel_px=getattr(args, "lowfreq_sigma", None),
                            lowfreq_gain_init=getattr(args, "lowfreq_init", None),
                            # Physical-model configuration: a caller that overrides
                            # the checkpoint's layout/grid/phase_gain/
                            # registration_scale must have the override reach the
                            # model, otherwise the written checkpoint silently
                            # carries the checkpoint's own defaults and a reload
                            # changes the model (F02 reload-prediction parity).
                            command_panel_layout=getattr(args, "command_panel_layout", None),
                            grid_size=getattr(args, "grid_size", None),
                            phase_gain=getattr(args, "phase_gain", None),
                            registration_scale=getattr(args, "registration_scale", None),
                            phase_sign=getattr(args, "phase_sign", None),
                            phase_sign_scope=getattr(args, "phase_sign_scope", None),
                            # issue #247: explicit flat reference re-anchors the
                            # camera origin / sampling grid; None = historical.
                            flat_frame=flat_frame)
    import torch
    args.out.mkdir(parents=True, exist_ok=False)
    provenance = dict(dataset=str(args.dataset.resolve()), checkpoint=str(args.checkpoint.resolve()),
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      manifest_sha256=hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest(),
                      sample_source="memory" if getattr(args, "samples", None) is not None else "dataset",
                      device=comps.model._device.type, device_requested=getattr(args, "device", None),
                      iterations=args.iterations, ramp_matrix=comps.matrix.tolist(), ramp_samples=comps.ramp_samples,
                      base_ramp_matrix=comps.matrix.tolist(),
                      learned_geometry_correction=np.eye(2).tolist(),
                      effective_ramp_matrix=comps.matrix.tolist(),
                      learn_geometry=bool(getattr(args, "learn_geometry", False)),
                      learn_psf=bool(getattr(args, "learn_psf", False)),
                      psf_sigma_init=getattr(args, "psf_sigma_init", None),
                      psf_sigma_bound_ccd_px=float(getattr(args, "psf_sigma_max", 8.0)),
                      learn_lowfreq=bool(getattr(args, "learn_lowfreq", False)),
                      lowfreq_sigma_panel_px=float(comps.model.lowfreq_sigma),
                      lowfreq_gain_init=getattr(args, "lowfreq_init", None),
                      record_responses=bool(getattr(args, "record_responses", False)),
                      adaptation=adaptation,
                      amplitude_center_lr=getattr(args, "amplitude_center_lr", None),
                      radiometry=getattr(args, "radiometry", "exposure"),
                      exposure_assumption="counts/exposure_ms; linearity and illuminated offset not independently calibrated",
                      train_all=bool(getattr(args, "train_all", False)),
                      window_step_px=2, window_span_px=args.span, rows=comps.rows,
                      origin_source=comps.origin_source,
                      measured_origin=np.asarray(comps.measured_origin, dtype=float).tolist(),
                      flat_frame=flat_frame_source,
                      **clock())
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    np.savez_compressed(args.out / "inputs.npz", phases=comps.phases, measured=comps.images,
                        camera_xy=comps.xy, train=comps.train)
    response_records = []
    if getattr(args, "record_responses", False):
        from ao_shaping.utils.image.model_response import summarize_response

        def record_response(name, value, batch_start):
            response_records.append(dict(stage=name, batch_start=batch_start,
                                         **clock(), **summarize_response(value)))

        comps.model.diagnostic_callback = record_response
    # Debug-weights: an explicit, opt-in trace of every trainable parameter per
    # iteration. Off by default and purely additive (three files under
    # ``<out>/debug_weights``); the canonical ``iterations.pkl`` stays unchanged.
    debug_weights = bool(getattr(args, "debug_weights", False))
    debug_dir = None
    weight_stream = None
    weight_trajectory: list[dict] = []
    if debug_weights:
        debug_dir = args.out / "debug_weights"
        debug_dir.mkdir(parents=True, exist_ok=True)
        weight_stream = (debug_dir / "weights_history.jsonl").open("w", encoding="utf-8")
    best_loss, history = float("inf"), []
    radiometry_mode = getattr(args, "radiometry", "exposure")
    early_stopper = EarlyStopper(
        patience=getattr(args, "patience", 8),
        min_delta=getattr(args, "min_delta", 1e-4),
    )
    stopped_at = None
    try:
        for iteration in range(args.iterations + 1):
            comps.model.optimizer.zero_grad()
            loss, entry, predicted = fit_loss(comps.model, comps, radiometry_mode, iteration)
            if iteration == 0 and entry["parameters"]["gain"] <= 0:
                raise ValueError(
                    "radiometry gain collapsed to zero at iteration 0: the checkpoint's "
                    "field does not overlap the measured window (origin/geometry mismatch). "
                    "The loss is then independent of the field, so no parameter can move; "
                    "re-anchor the geometry or refit from a fresh capture. "
                    f"(measured origin {np.round(comps.measured_origin, 1).tolist()}, "
                    f"checkpoint origin {np.round(comps.old.origin_xy, 1).tolist()})")
            if getattr(args, "record_responses", False):
                entry["responses"] = list(response_records)
            history.append(entry)
            np.savez_compressed(args.out / f"iteration_{iteration:04d}.npz", prediction=predicted)
            with (args.out / "iterations.pkl").open("wb") as stream:
                pickle.dump(history, stream, protocol=5)
            if weight_stream is not None:
                flat = _flatten_parameters(entry["parameters"])
                record = {"iteration": iteration, "loss": entry["loss"], "parameters": flat}
                if weight_trajectory:
                    previous = weight_trajectory[-1]
                    record["delta"] = {
                        key: flat[key] - previous.get(key, flat[key]) for key in flat
                    }
                weight_stream.write(json.dumps(record) + "\n")
                weight_stream.flush()
                weight_trajectory.append(flat)
            if entry["loss"] < best_loss:
                best_loss = entry["loss"]
                (args.out / "result.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
            if early_stopper.update(entry["loss"]):
                stopped_at = iteration
                print(
                    f"fit early-stop at iteration {iteration}: loss={entry['loss']:.6f}",
                    flush=True,
                )
                break
            if iteration % 10 == 0:
                print(f"{iteration}: train loss={entry['loss']:.5f}", flush=True)
            if iteration < args.iterations:
                loss.backward()
                comps.model.optimizer.step()
                with torch.no_grad():
                    comps.model.d.clamp_(-2, 2)
                    comps.model.center.clamp_(0, 1920)
                    comps.model.log_width.clamp_(float(np.log(80)), float(np.log(800)))
    finally:
        # Close the trace on every exit, including the collapsed-gain raise, so a
        # Windows run never leaves ``weights_history.jsonl`` locked. The partial
        # trajectory still lands, which is what a debugging run usually wants.
        if weight_stream is not None:
            weight_stream.close()
            _write_weight_trajectory(debug_dir, weight_trajectory)
    best = json.loads((args.out / "result.json").read_text())
    provenance["early_stopped"] = stopped_at is not None
    provenance["stopped_iteration"] = stopped_at
    # The exported geometry is the *selected* iteration's, not the last one's:
    # ``result.json`` holds the best training-loss entry, and its correction is
    # what that iteration actually predicted with.  With geometry learning off
    # this is the identity, so the historical matrix goes out unchanged.
    correction = np.asarray(best.get("learned_geometry_correction", np.eye(2)), dtype=np.float64)
    exported_matrix = effective_ramp_matrix(comps.matrix, correction)
    learned_geometry = dict(base_ramp_matrix=comps.matrix.tolist(),
                            learned_geometry_correction=correction.tolist(),
                            effective_ramp_matrix=exported_matrix.tolist())
    provenance.update(learned_geometry)
    # The exported PSF sigma is the selected iteration's: the learned value when
    # ``--learn-psf`` is on, the checkpoint's otherwise.  ``result.json`` already
    # carries it in ``parameters`` for the checkpoint writer below.
    provenance["sigma_ccd_px"] = float(best["parameters"].get("sigma_ccd_px", 0.0))
    (args.out / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    # Self-contained checkpoint, with explicit geometry rather than a stale upstream chain.
    # The fitted global registration goes out with it so a reloaded checkpoint keeps the
    # camera correspondence it was fitted with (issue #237).  ``ramp_matrix`` carries the
    # effective matrix so ``inv(ramp_matrix) == inv(base) @ G`` reloads directly.
    # ``best["parameters"]`` already carries ``grid_size`` / ``phase_gain`` /
    # ``registration_scale`` / ``command_panel_layout`` (written at fit_loss);
    # merge, don't splat with duplicate keywords (TypeError when both present).
    checkpoint_params = dict(best["parameters"])
    checkpoint_params.update(
        ramp_matrix=exported_matrix.tolist(),
        grid_size=comps.old.grid_size,
        fft_size=comps.old.fft_size,
        pixel_samples=comps.old.pixel_samples,
        registration_shift_ccd_px=comps.model.registration_value,
        # Command-phase polarity is checkpoint state (issue #235), not fitted
        # output: record the convention the model was built with so a reloaded
        # ``FrozenDefocusForward`` reproduces it.
        phase_sign=comps.model.phase_sign,
        phase_sign_scope=comps.model.phase_sign_scope,
    )
    (args.out / "frozen_parameters.json").write_text(
        json.dumps(checkpoint_params, indent=2), encoding="utf-8")
    print(f"selected iteration={best['iteration']} using training loss only", flush=True)


def fit_adaptive(args):
    """Warm transfer with an explicit validation-selected baseline and fallback.

    Validation phases select the stage, so final independent acceptance remains
    the paired CCD experiment. Raw data and every candidate stay on disk.
    """
    from types import SimpleNamespace
    from .adaptation import needs_full_adaptation, validation_quality

    args.out.mkdir(parents=True, exist_ok=False)
    candidates = []

    def run_candidate(mode, checkpoint):
        options = dict(vars(args), adaptation=mode, checkpoint=checkpoint,
                       out=args.out / mode)
        if mode == "alignment":
            options["iterations"] = min(args.iterations, 30)
        fit(SimpleNamespace(**options))
        root = options["out"]
        result = json.loads((root / "result.json").read_text(encoding="utf-8"))
        rows = json.loads((root / "provenance.json").read_text(encoding="utf-8"))["rows"]
        with (root / "iterations.pkl").open("rb") as stream:
            initial = pickle.load(stream)[0]
        # Iteration zero includes fresh geometry and NNLS radiometry, but no
        # optical update. Keep it when transfer degrades validation phases.
        for label, entry in ((mode + "_initial", initial), (mode, result)):
            candidates.append(dict(stage=label, directory=str(root.resolve()),
                                   quality=validation_quality(entry, rows), entry=entry))
        return min(candidates, key=lambda item: item["quality"]["score"])

    selected = run_candidate("alignment", args.checkpoint)
    escalated = needs_full_adaptation(selected["quality"])
    if escalated:
        selected = run_candidate("full", args.checkpoint)
    root = Path(selected["directory"])
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((root / "frozen_parameters.json").read_text(encoding="utf-8"))
    checkpoint.update(selected["entry"]["parameters"])
    (args.out / "frozen_parameters.json").write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    (args.out / "result.json").write_text(json.dumps(selected["entry"], indent=2), encoding="utf-8")
    (args.out / "provenance.json").write_text(json.dumps(provenance | dict(
        adaptation="auto", selection="validation phases; final acceptance requires paired CCD"), indent=2), encoding="utf-8")
    decision = dict(selected_stage=selected["stage"], escalated=escalated,
                    escalation_heuristic=dict(correlation_below=.85, relative_l2_above=.25),
                    candidates=[{k: v for k, v in c.items() if k != "entry"} for c in candidates],
                    **clock())
    (args.out / "adaptation.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"Automatic adaptation selected {selected['stage']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early-stop after this many iterations without an improvement larger than --min-delta",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum loss improvement (absolute) that resets the early-stop patience",
    )
    parser.add_argument("--span", type=int, default=160)
    parser.add_argument("--adaptation", choices=("auto", "alignment", "full"), default="auto")
    parser.add_argument("--amplitude-center-lr", type=float, help="Override illumination position learning rate (panel px/update)")
    parser.add_argument("--radiometry", choices=("shared", "exposure"), default="exposure")
    parser.add_argument("--learn-geometry", action="store_true",
                        help="Fit a small bounded 2x2 rotation/shear/anisotropy correction "
                             "on top of the measured ramp matrix. Off by default: the "
                             "effective matrix stays bit-identical to the measured one.")
    parser.add_argument("--learn-psf", action="store_true",
                        help="Fit one bounded static CCD Gaussian PSF (sigma in CCD px) "
                             "instead of the frozen checkpoint blur. Off by default: the "
                             "frozen kernel is used unchanged.")
    parser.add_argument("--psf-sigma-init", type=float, default=None,
                        help="Initial PSF sigma in CCD px (default: checkpoint sigma if > 0, else 1.0)")
    parser.add_argument("--psf-sigma-max", type=float, default=8.0,
                        help="Upper bound for the learned PSF sigma in CCD px")
    parser.add_argument("--learn-lowfreq", action="store_true",
                        help="Fit a bounded low-frequency command-phase contrast gain: "
                             "phase' = phase + (g-1)*(lowpass_sigma(phase) - mean(...)), "
                             "applied before the panel layout. Only the slow command "
                             "component moves; high-frequency content is untouched. "
                             "Off by default: g stays 1.0 and the model is bit-identical.")
    parser.add_argument("--lowfreq-sigma", type=float, default=None,
                        help="Gaussian low-pass sigma of that contrast term in panel px "
                             "(default: checkpoint value, else 12.0)")
    parser.add_argument("--lowfreq-init", type=float, default=None,
                        help="Initial low-frequency contrast gain (default: checkpoint "
                             "value, else 1.0; floored at 0.05 when learning)")
    parser.add_argument("--record-responses", action="store_true",
                        help="Record detached physical-stage response statistics in every iteration (adds diagnostic overhead)")
    parser.add_argument("--debug-weights", action="store_true",
                        help="Debug mode: save every trainable parameter per iteration to "
                             "<out>/debug_weights (weights_history.jsonl + weights_trajectory.npz "
                             "+ weights_summary.json). Off by default; purely additive.")
    parser.add_argument("--flat-frame", type=Path, default=None,
                        help="Full camera frame (.npz with a 'frame' key, or .npy) whose peak "
                             "becomes the model/camera origin and re-anchors the sampling grid "
                             "(issue #247 camera-origin alignment). Default: keep the "
                             "reference-row spot origin.")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto = CUDA when available else CPU; cpu pins the historical numbers")
    args = parser.parse_args()
    if args.iterations < 0 or args.span < 20 or args.span % 2:
        parser.error("iterations >= 0; span must be even and >= 20")
    fit(args)


if __name__ == "__main__":
    main()
