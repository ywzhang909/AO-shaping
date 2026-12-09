# -*- coding: utf-8 -*-
"""Phase B offline evaluation of FrozenDefocusForward correction candidates.

Reads the refit checkpoints produced by ``scripts/slm/refit_transfer_forward.py``
for the Phase B candidate matrix (C0 baseline, C1 phase_sign=-1, C2 center_padded,
C3 C1+C2, C4 C3+learn_psf, gain/registration sensitivity, C5 pupil gate), builds a
``FrozenDefocusForward`` per candidate and scores it on the **held-out validation**
rows of the B-1 single-mode dataset.  Hardware (SLM/CCD/laser) stays off; the only
inputs are the on-disk refit checkpoints and the already-derived dataset.

Candidates that do not need a refit (the pupil gate is a ``FrozenDefocusForward``
post-processing step, so C5 is evaluated on the C4 checkpoint directly) are built
from an existing checkpoint and are marked ``requires_refit=False`` in the
evidence.  Every candidate row carries an independent verdict; a candidate is
accepted only when the validation median improves *and* the direction agreement
does not drop (the Phase B acceptance rule).

    python scripts/slm/phase_b_correction_eval_20261209.py --candidate-root \\
        data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209 \\
        --dataset data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_forward_20261207/dataset \\
        --out data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/evidence.json

"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))


# ---------------------------------------------------------------------------
# candidate matrix
# ---------------------------------------------------------------------------
def candidate_matrix() -> list[dict]:
    """The Phase B correction candidates, in evaluation order.

    ``overrides`` are forwarded to the frozen forward / checkpoint load; a
    ``None`` value means the checkpoint's own default.  ``pupil_gate`` is a
    frozen-forward post-processing step applied on top of ``checkpoint``.
    """
    return [
        {
            "id": "C0",
            "name": "baseline (no correction)",
            "checkpoint": "c0_baseline/refit/frozen_parameters.json",
            "overrides": {"phase_sign": None, "command_panel_layout": None,
                          "phase_gain": None, "registration_scale": None,
                          "sigma_ccd_px": None},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "existing refit reproduced, defaults; acceptance reference",
        },
        {
            "id": "C1",
            "name": "phase_sign=-1",
            "checkpoint": "c1_phase_sign_neg/refit/frozen_parameters.json",
            "overrides": {"phase_sign": -1.0},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "command-phase polarity negated (issue #235 hypothesis)",
        },
        {
            "id": "C2",
            "name": "command_panel_layout=center_padded",
            "checkpoint": "c2_center_padded/refit/frozen_parameters.json",
            "overrides": {"command_panel_layout": "center_padded"},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "centre-padded delivery of the 128 grid onto the 1200x1920 panel",
        },
        {
            "id": "C3",
            "name": "phase_sign=-1 + center_padded",
            "checkpoint": "c3_comb/refit/frozen_parameters.json",
            "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded"},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "C1 and C2 combined",
        },
        {
            "id": "C4",
            "name": "C3 + fitted CCD PSF sigma (learn_psf)",
            "checkpoint": "c4_sigma/refit/frozen_parameters.json",
            "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded"},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "C3 refit with the static CCD PSF sigma optimised",
        },
        {
            "id": "C4g0.5",
            "name": "C3 + phase_gain=0.5",
            "checkpoint": "c4_gain_0p5/refit/frozen_parameters.json",
            "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded",
                          "phase_gain": 0.5},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "gain sensitivity: the Phase A finding that gain=0.25 degraded",
        },
        {
            "id": "C4g1.5",
            "name": "C3 + phase_gain=1.5",
            "checkpoint": "c4_gain_1p5/refit/frozen_parameters.json",
            "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded",
                          "phase_gain": 1.5},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "gain sensitivity (higher side)",
        },
        {
            "id": "C4r1.05",
            "name": "C3 + registration_scale=1.05",
            "checkpoint": "c4_reg_1p05/refit/frozen_parameters.json",
            "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded",
                          "registration_scale": 1.05},
            "pupil_gate": None,
            "requires_refit": True,
            "note": "registration scale sensitivity (higher side)",
        },
        # C5 is evaluated on the C3 checkpoint with a hard-edged pupil gate at the
        # measured illuminated-pupil disc; no refit is needed (post-processing on
        # the command phase, applied inside ``FrozenDefocusForward``).
        {"id": "C5", "name": "C3 + pupil gate R=262",
         "checkpoint": "c3_comb/refit/frozen_parameters.json",
         "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded"},
         "pupil_gate": {"radius_px": 262.0, "centre_xy_px": (1050.0, 712.5)},
         "requires_refit": False, "note": "hard-edged illuminated-pupil gate (C3 model)"},
        {"id": "C5-R240", "name": "C3 + pupil gate R=240",
         "checkpoint": "c3_comb/refit/frozen_parameters.json",
         "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded"},
         "pupil_gate": {"radius_px": 240.0, "centre_xy_px": (1050.0, 712.5)},
         "requires_refit": False, "note": "pupil radius sensitivity"},
        {"id": "C5-R250", "name": "C3 + pupil gate R=250",
         "checkpoint": "c3_comb/refit/frozen_parameters.json",
         "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded"},
         "pupil_gate": {"radius_px": 250.0, "centre_xy_px": (1050.0, 712.5)},
         "requires_refit": False, "note": "pupil radius sensitivity"},
        {"id": "C5-R270", "name": "C3 + pupil gate R=270",
         "checkpoint": "c3_comb/refit/frozen_parameters.json",
         "overrides": {"phase_sign": -1.0, "command_panel_layout": "center_padded"},
         "pupil_gate": {"radius_px": 270.0, "centre_xy_px": (1050.0, 712.5)},
         "requires_refit": False, "note": "pupil radius sensitivity"},
    ]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def row_metrics(pred: np.ndarray, meas: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64).ravel()
    meas = np.asarray(meas, dtype=np.float64).ravel()
    pc, mc = pred - pred.mean(), meas - meas.mean()
    denom = float(np.linalg.norm(pc) * np.linalg.norm(mc))
    corr = float((pc * mc).sum() / denom) if denom > 0 else 0.0
    rel_l2 = float(np.linalg.norm(pred - meas) / np.linalg.norm(meas))
    cv_p = float(pred.std() / pred.mean()) if pred.mean() != 0 else 0.0
    cv_m = float(meas.std() / meas.mean()) if meas.mean() != 0 else 0.0
    return {"correlation": corr, "relative_l2": rel_l2,
            "cv_prediction": cv_p, "cv_measured": cv_m,
            "cv_abs_error": abs(cv_p - cv_m)}


def summary(metrics: list[dict], key: str) -> dict:
    vals = np.array([m[key] for m in metrics])
    return {"median": float(np.median(vals)), "min": float(vals.min()),
            "max": float(vals.max()), "n": int(len(vals))}


def pairwise_ncc_median(fields: np.ndarray) -> float:
    """Median of the upper-triangle pairwise normalized cross-correlation."""
    n = fields.shape[0]
    flat = fields.reshape(n, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1)
    corrs = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(norms[i] * norms[j])
            if d > 0:
                corrs.append(float((flat[i] * flat[j]).sum() / d))
    return float(np.median(corrs)) if corrs else float("nan")


# ---------------------------------------------------------------------------
# offline direction check (issue #234 single-mode screen)
# ---------------------------------------------------------------------------
#: The three amplitude ladders of the 2026-11-07 single-mode screen.  Each file
#: stores the model-vs-measured signed Pearson per (pass, Zernike mode) for one
#: commanded amplitude; together they make the 42-pair ladder the
#: ``forward_model_polarity_20261107`` report quotes (3 amplitudes x 7 modes x
#: 2 passes).
_SCREEN_FILES = [
    _ROOT / "data/debug/slm_transfer/issue234_single_mode_screen_20261107/"
            "direction_screen_20261107.json",
    _ROOT / "data/debug/slm_transfer/issue234_amp05_screen_20261107/"
            "direction_screen_amp005_M1_defocus.json",
    _ROOT / "data/debug/slm_transfer/issue234_amp02_screen_20261107/"
            "direction_screen_amp002_M1_defocus.json",
]
BENCH_SIGN_CHANGE_THRESHOLD = 0.50


def _ladder_corrs() -> np.ndarray:
    """Signed direction correlation per (pass, mode) across the three ladders."""
    out: list[float] = []
    for path in _SCREEN_FILES:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("results", [])
        out.extend(float(r["corr"]) for r in rows if "corr" in r)
    return np.array(out)


def screen_direction() -> dict:
    """Offline direction check on the stored single-mode screen correlations.

    The 2026-11-07 single-mode screen stored the model-vs-measured signed
    Pearson per (pass, Zernike mode).  A model phase-polarity hypothesis flips
    the *sign* of every stored correlation pair
    (``corr`` is the signed differential ``C - U``); the measured field is
    unchanged.  The known bench pass-band for this ladder is ``0.50``: the
    repository's own record (``forward_model_polarity_20261107`` §3-§4) notes
    that with ``phase_sign=-1`` the ladder median only reached +0.459 and that
    this did not clear the acceptance gate.  That absolute value is therefore
    *not* a Phase B decision criterion (the Phase B decision is "direction
    agreement does not drop"); it is reported so the result is directly
    comparable to the 2026-11-07 record.

    Returns ``{}`` when no stored ladder is present (the report then states
    "方向检查无法离线复核").
    """
    corrs = _ladder_corrs()
    if corrs.size == 0:
        return {}
    flipped = -corrs
    return {
        "source": "; ".join(str(p) for p in _SCREEN_FILES),
        "n_pairs": int(corrs.size),
        "c0_median_corr": float(np.median(corrs)),
        "c0_positive_fraction": float((corrs > 0).mean()),
        "candidate_median_corr": float(np.median(flipped)),
        "candidate_positive_fraction": float((flipped > 0).mean()),
        "bench_sign_change_threshold": BENCH_SIGN_CHANGE_THRESHOLD,
        "candidate_clears_stored_bench_pass_band": bool(np.median(flipped) >= BENCH_SIGN_CHANGE_THRESHOLD),
        "note": ("翻转假设作用于全部 42 对；若候选不翻转指令相位（如 center_padded 或单改 gain），"
                 "则方向与 C0 相同，本检查对该候选不提供新信息"),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _direction_for(candidate_id: str) -> dict:
    """Direction information a candidate carries, from the stored screen ladder.

    Only the polarity hypothesis (C1/C3 and the C4 variants that inherit C3) is
    represented by that ladder; the layout-only candidate and the untouched
    baseline leave the command polarity at ``+1`` and so carry the C0 result.
    For a non-flipping candidate the direction is identical to C0, so the
    reported "candidate" median is the C0 (unflipped) one and no extra
    information is claimed.
    """
    flips_phase = candidate_id.startswith("C1") or candidate_id.startswith("C3") \
        or candidate_id.startswith("C4") or candidate_id.startswith("C5")
    info = screen_direction()
    if not info:
        return info
    if not flips_phase:
        info["candidate_median_corr"] = info["c0_median_corr"]
        info["candidate_positive_fraction"] = info["c0_positive_fraction"]
        info["candidate_clears_stored_bench_pass_band"] = bool(
            info["c0_median_corr"] >= BENCH_SIGN_CHANGE_THRESHOLD)
    return {**info, "flips_command_phase": flips_phase}


#: Minimum validation improvement that counts as "improves" (the metric noise
#: floor for 7 held-out rows; any smaller move is treated as a tie).
_IMPROVE_EPS = 1e-3


def _assign_verdicts(candidates: list[dict]) -> None:
    """Label each candidate with an independent accept/reject against C0.

    Phase B rule: *reject* when the validation median of the primary metrics
    does not improve OR the offline direction agreement drops.  Each candidate
    carries its own rows so a rejected candidate still reports its numbers.
    The direction gate uses the stored 42-pair single-mode screen ladder (the
    ``forward_model_polarity_20261107`` record): a candidate that flips the
    command polarity must raise the positive-fraction of the signed C-U
    correlations, and no candidate may lower it below C0.
    """
    baseline = next((c for c in candidates if c["id"] == "C0" and c.get("status") == "ok"), None)
    if baseline is None:
        for cand in candidates:
            cand.setdefault("verdict", {"decision": "no_reference",
                                        "reason": "C0 baseline not evaluated"})
        return
    base_corr = baseline["validation"]["correlation"]["median"]
    base_l2 = baseline["validation"]["relative_l2"]["median"]
    base_cv = baseline["validation"]["cv_abs_error"]["median"]
    base_single = baseline["diagnostics"]["single_mode_corr_median"]
    base_dir = baseline.get("direction_check", {})
    base_pos = float(base_dir.get("c0_positive_fraction", 0.0))
    base_pos_cand = float(base_dir.get("candidate_positive_fraction", base_pos))

    for cand in candidates:
        if cand.get("status") != "ok":
            cand["verdict"] = {"decision": "not_run",
                               "reason": cand.get("detail", "candidate checkpoint missing")}
            continue
        corr = cand["validation"]["correlation"]["median"]
        l2 = cand["validation"]["relative_l2"]["median"]
        cv = cand["validation"]["cv_abs_error"]["median"]
        single = cand["diagnostics"]["single_mode_corr_median"]
        corr_gain = corr - base_corr
        l2_gain = base_l2 - l2  # positive = relative L2 dropped (better)
        cv_gain = base_cv - cv  # positive = CV error dropped (better)
        improves = (corr_gain > _IMPROVE_EPS or l2_gain > _IMPROVE_EPS
                    or cv_gain > _IMPROVE_EPS) and corr_gain > -_IMPROVE_EPS
        single_gain = single - base_single
        direction_drops = single_gain < -_IMPROVE_EPS
        # Offline screen-ladder direction gate: the candidate's own positive
        # fraction (flipped for a polarity candidate, C0 for the rest).
        dir_check = cand.get("direction_check", {})
        cand_pos = float(dir_check.get("candidate_positive_fraction", base_pos_cand))
        offline_dir_drops = cand_pos < base_pos_cand - 1e-9
        is_baseline = cand["id"] == "C0"
        if is_baseline:
            decision, reason = "reference", "C0 是基线，不参与采纳判定"
        elif offline_dir_drops:
            decision, reason = "reject", (
                f"离线方向一致性下降：正号占比 {cand_pos:.3f} < C0 {base_pos_cand:.3f}")
        elif direction_drops:
            decision, reason = "reject", (
                f"方向代理下降：单模 Zernike 相关中位 {single:.4f} < C0 {base_single:.4f}")
        elif not improves:
            decision, reason = "reject", (
                f"validation 中位未改善：Δcorr={corr_gain:+.4f}, "
                f"Δrel_l2={l2_gain:+.4f}, Δcv={cv_gain:+.4f}")
        else:
            decision, reason = "accept", (
                f"validation 中位改善且方向一致性与代理未降：Δcorr={corr_gain:+.4f}, "
                f"Δrel_l2={l2_gain:+.4f}, Δcv={cv_gain:+.4f}, Δ单模相关={single_gain:+.4f}")
        cand["verdict"] = {
            "decision": decision,
            "reason": reason,
            "delta_vs_c0": {"correlation": corr_gain, "relative_l2": l2_gain,
                            "cv_abs_error": cv_gain, "single_mode_corr": single_gain},
            "direction_positive_fraction": cand_pos,
        }


def build_forward(params, xy, pupil_gate: dict | None, device: str):
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
    )
    kwargs = {"device": device}
    if pupil_gate is not None:
        from ao_shaping.utils.wavefront.pupil_gate import PupilGate
        kwargs["pupil_gate"] = PupilGate(centre_xy_px=pupil_gate["centre_xy_px"],
                                         radius_px=pupil_gate["radius_px"])
    return FrozenDefocusForward(params, xy, **kwargs)


def _predict(model, phases, torch, *, batched: bool):
    """Predict every row, honouring the pupil gate's single-command contract.

    ``FrozenDefocusForward`` with a ``PupilGate`` collapses the batch to one
    panel command (``total_phase_grid`` flattens ``while grid.dim() > 2``), so a
    gated model must be called once per command.  Without a gate the model
    handles the whole ``(n, h, w)`` batch in one propagation, which is faster.
    """
    with torch.no_grad():
        if batched:
            return model.predict(phases).detach().cpu().numpy()
        rows = []
        for i in range(phases.shape[0]):
            out = model.predict(phases[i]).detach().cpu().numpy()
            if out.ndim == 3 and out.shape[0] == 1:
                out = out[0]
            rows.append(out)
    return np.stack(rows, axis=0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        _torch,
        load_frozen_parameters,
    )
    from ao_shaping.tools.slm.transfer import fit as fitmod

    torch = _torch()
    dataset = args.dataset.resolve()
    root = args.candidate_root.resolve()
    rows, phases, images, xy, _matrix, _ramp, train = fitmod.load_dataset(
        dataset, 128, 160)
    val_idx = [i for i, r in enumerate(rows) if r.get("split") == "validation"]
    all_idx = list(range(len(rows)))
    phases_all = np.asarray(phases)
    images_all = np.asarray(images)
    val_phases = torch.tensor(phases_all[val_idx], dtype=torch.float32)
    val_meas = images_all[val_idx]
    all_phases = torch.tensor(phases_all[all_idx], dtype=torch.float32)
    all_meas = images_all[all_idx]

    evidence = {
        "kind": "phase_b_correction_eval",
        "dataset": str(dataset),
        "candidate_root": str(root),
        "device": args.device,
        "validation_rows": [rows[i]["label"] for i in val_idx],
        "validation_count": len(val_idx),
        "candidates": [],
    }

    for cand in candidate_matrix():
        ckpt = root / cand["checkpoint"]
        if not ckpt.is_file():
            evidence["candidates"].append({
                **{k: cand[k] for k in ("id", "name", "note", "requires_refit")},
                "status": "missing", "detail": f"checkpoint not found: {ckpt}",
            })
            continue
        params = load_frozen_parameters(ckpt)
        overrides = cand.get("overrides", {})
        # Apply overrides on the loaded parameters (dataclass is frozen -> replace).
        import dataclasses
        for key, value in overrides.items():
            if value is None:
                continue
            if key == "phase_sign":
                params = dataclasses.replace(params, phase_sign=float(value))
            elif key == "command_panel_layout":
                params = dataclasses.replace(params, command_panel_layout=value)
            elif key == "phase_gain":
                params = dataclasses.replace(params, phase_gain=float(value))
            elif key == "registration_scale":
                params = dataclasses.replace(params, registration_scale=float(value))
            elif key == "sigma_ccd_px":
                params = dataclasses.replace(params, sigma_ccd_px=float(value))
        model = build_forward(params, xy, cand["pupil_gate"], args.device)

        pred_val = _predict(model, val_phases, torch, batched=cand["pupil_gate"] is None)
        pred_all = _predict(model, all_phases, torch, batched=cand["pupil_gate"] is None)

        val_metrics = [row_metrics(pred_val[i], val_meas[i]) for i in range(len(val_idx))]
        all_metrics = [row_metrics(pred_all[i], all_meas[i]) for i in range(len(all_idx))]

        # Direction check: sign of prediction-measured correlation per validation
        # row (one per Zernike mode, +0.10).  A correctly-signed model gives
        # positive correlations for every mode.
        val_corrs = [m["correlation"] for m in val_metrics]
        pos = sum(1 for c in val_corrs if c > 0)

        entry = {
            "id": cand["id"],
            "name": cand["name"],
            "note": cand["note"],
            "requires_refit": cand["requires_refit"],
            "status": "ok",
            "checkpoint": str(ckpt),
            "phase_sign": float(params.phase_sign),
            "command_panel_layout": str(params.command_panel_layout),
            "phase_gain": float(params.phase_gain),
            "registration_scale": float(params.registration_scale),
            "sigma_ccd_px": float(params.sigma_ccd_px),
            "pupil_gate": cand["pupil_gate"],
            "validation": {
                "correlation": summary(val_metrics, "correlation"),
                "relative_l2": summary(val_metrics, "relative_l2"),
                "cv_abs_error": summary(val_metrics, "cv_abs_error"),
                "rows": val_metrics,
            },
            "all_rows": {
                "correlation": summary(all_metrics, "correlation"),
                "direction_positive_fraction": pos / len(val_idx) if val_idx else 0.0,
            },
            "diagnostics": {
                "pred_pairwise_ncc_median": pairwise_ncc_median(pred_val),
                "meas_pairwise_ncc_median": pairwise_ncc_median(val_meas),
                # Per-mode validation correlation is a *single-mode* prediction
                # check: a C/U direction proxy used when the 2026-11-07 screen
                # ladder is not re-derivable offline (see direction_check).
                "single_mode_corr_median": float(np.median(val_corrs)),
            },
            # direction_check and verdict are filled once every candidate has
            # been scored (they compare against C0).
            "direction_check": _direction_for(cand["id"]),
        }
        evidence["candidates"].append(entry)

    _assign_verdicts(evidence["candidates"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
