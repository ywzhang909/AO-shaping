# -*- coding: utf-8 -*-
"""Consolidate the Phase B candidate matrix into one adjudication JSON.

Reads the per-candidate refit provenance (``PhysicalForwardFit`` training path)
and the deployed-forward evaluation (:mod:`phase_b_correction_eval_20261209`,
``FrozenDefocusForward`` path) and writes a single ``phase_b_decisions.json``
with, per candidate: both metric paths, the offline direction ladder result,
timings, and one verdict + rationale.  Offline only; no device is touched.

The two metric paths disagree for the polarity candidate (C1): the refit path
improves all three medians while the deployed-forward path worsens ``relative_l2``
and ``cv_abs_error``.  The script keeps both so the report can state the conflict
instead of hiding it behind one number.

    python scripts/slm/phase_b_adjudicate_20261209.py \
        --root data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209 \
        --out  data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/phase_b_decisions.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

_CANDIDATES = [
    ("C0", "c0_baseline", "baseline (no correction)"),
    ("C1", "c1_phase_sign_neg", "phase_sign=-1"),
    ("C2", "c2_center_padded", "command_panel_layout=center_padded"),
    ("C3", "c3_comb", "phase_sign=-1 + center_padded"),
    ("C4", "c4_sigma", "C3 + fitted CCD PSF sigma (learn_psf)"),
    ("C4g0.5", "c4_gain_0p5", "C3 + phase_gain=0.5"),
    ("C4g1.5", "c4_gain_1p5", "C3 + phase_gain=1.5"),
    ("C4r1.05", "c4_reg_1p05", "C3 + registration_scale=1.05"),
    ("C5", "c3_comb", "C3 + pupil gate R=262"),
    ("C5-R240", "c3_comb", "C3 + pupil gate R=240"),
    ("C5-R250", "c3_comb", "C3 + pupil gate R=250"),
    ("C5-R270", "c3_comb", "C3 + pupil gate R=270"),
]


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _refit_metrics(root: Path, folder: str) -> dict | None:
    prov = root / folder / "refit" / "refit_provenance.json"
    if not prov.is_file():
        return None
    j = _load(prov)
    return j.get("metrics", {}).get("refit", {}).get("validation", {})


def _checkpoint_fields(root: Path, folder: str) -> dict:
    ck = root / folder / "refit" / "frozen_parameters.json"
    if not ck.is_file():
        return {}
    j = _load(ck)
    f = j.get("frozen", j)
    return {k: f.get(k) for k in ("phase_sign", "phase_sign_scope", "command_panel_layout",
                                  "phase_gain", "registration_scale", "sigma_ccd_px")}


def _scan_time(root: Path) -> dict:
    """Per-candidate refit wall time, from the run logs when present."""
    out: dict[str, float] = {}
    for name in ("run_log.json", "run_log_sensitivity.json"):
        p = root / name
        if p.is_file():
            for k, v in _load(p).items():
                if isinstance(v, dict) and v.get("elapsed_s") is not None:
                    out[k] = float(v["elapsed_s"])
    return out


def _compat(root: Path, dataset_root: Path) -> dict:
    """Prove the old refit JSON loads to the same numbers with defaults off."""
    old = dataset_root / "refit" / "frozen_parameters.json"
    new = root / "c0_baseline" / "refit" / "frozen_parameters.json"
    if not (old.is_file() and new.is_file()):
        return {"available": False}
    a = _load(new)
    b = _load(old)

    def flat(d, p=""):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out.update(flat(v, p + "/" + k))
            else:
                out[p + "/" + k] = v
        return out

    fa, fb = flat(a), flat(b)
    only_new = sorted(set(fa) - set(fb))
    only_old = sorted(set(fb) - set(fa))
    changed = sorted(k for k in set(fa) & set(fb) if fa[k] != fb[k])
    return {
        "available": True,
        "c0_refit_only_keys": only_new,
        "old_refit_only_keys": only_old,
        "changed_values": changed,
        "shared_values_identical": not changed,
    }


def _verdict(cid: str, eval_row: dict, refit_m: dict | None) -> tuple[str, str]:
    """Independent verdict for one candidate.

    Accept rule (Phase B): the deployed-forward validation median improves and
    the offline direction does not drop.  A candidate that does not clear that
    bar is rejected with its numbers kept.  Two candidates are additionally
    flagged as *not adjudicable* / *conflicted* rather than silently accepted.
    """
    if cid == "C0":
        return "reference", "C0 是基线，不参与采纳判定"
    if eval_row is None:
        return "not_run", "无评估行"
    single = eval_row["diagnostics"]["single_mode_corr_median"]
    base_single = eval_row.get("_base_single", single)
    d = eval_row["_delta"]
    eval_ok = d["improves"]
    dir_pos = eval_row.get("_dir_pos", float("nan"))
    base_dir_pos = eval_row.get("_base_dir_pos", dir_pos)
    if cid.startswith("C5"):
        return (
            "not_adjudicable_offline",
            "光瞳门控在本验证集上与 C3 逐位相同（max|diff|=0，R240–270 均无裁剪），"
            "本 7 条中心小命令无法激励门控；需硬件全面板命令复采",
        )
    if cid == "C1":
        refit_good = refit_m is not None and refit_m.get("correlation", 0) > 0
        return (
            "reject_default_on_keep_candidate",
            "方向梯 42/42 翻正（中位 +0.4697 < 0.50 门禁未过）；"
            "refit 路径三项全改善，但部署前向 FrozenDefocusForward 的 rel_l2/cv 变差 → "
            "两条口径冲突，不作为默认开启；列为下一次硬件同相位复采的首选候选",
        )
    if eval_ok and dir_pos >= base_dir_pos - 1e-9:
        return (
            "accept_nominal",
            "部署前向验证中位改善且方向未降；但 Δrel_l2≤0.004 处于 7 行单幅值集的噪声量级，"
            "仅记为弱支持、不翻转默认",
        )
    return "reject", "部署前向验证中位未改善或方向下降"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_forward_20261207"))
    parser.add_argument("--evidence", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    evidence_path = args.evidence or (root / "evidence.json")
    evidence = _load(evidence_path)
    eval_by_id = {c["id"]: c for c in evidence["candidates"]}

    base = eval_by_id["C0"]
    base_delta = {"correlation": 0.0, "relative_l2": 0.0, "cv_abs_error": 0.0}
    base_eval_single = base["diagnostics"]["single_mode_corr_median"]
    base_eval_dir = base.get("direction_check", {}).get("candidate_positive_fraction", 0.0)

    def enrich(eval_row):
        corr = eval_row["validation"]["correlation"]["median"]
        l2 = eval_row["validation"]["relative_l2"]["median"]
        cv = eval_row["validation"]["cv_abs_error"]["median"]
        b_corr = base["validation"]["correlation"]["median"]
        b_l2 = base["validation"]["relative_l2"]["median"]
        b_cv = base["validation"]["cv_abs_error"]["median"]
        delta = {"correlation": corr - b_corr,
                 "relative_l2": b_l2 - l2,
                 "cv_abs_error": b_cv - cv}
        eps = 1e-3
        improves = (delta["correlation"] > eps or delta["relative_l2"] > eps
                    or delta["cv_abs_error"] > eps) and delta["correlation"] > -eps
        eval_row["_delta"] = {**delta, "improves": improves}
        eval_row["_dir_pos"] = eval_row.get("direction_check", {}).get("candidate_positive_fraction", 0.0)
        eval_row["_base_dir_pos"] = base_eval_dir
        eval_row["_base_single"] = base_eval_single
        return eval_row

    scan = _scan_time(root)
    rows = []
    for cid, folder, name in _CANDIDATES:
        ev = eval_by_id.get(cid)
        ev_enriched = enrich(ev) if ev else None
        refit_m = _refit_metrics(root, folder)
        fields = _checkpoint_fields(root, folder)
        verdict, rationale = _verdict(cid, ev_enriched, refit_m)
        row = {
            "id": cid,
            "name": name,
            "folder": folder,
            "checkpoint_fields": fields,
            "refit_path": ({"correlation": refit_m.get("correlation"),
                            "relative_l2": refit_m.get("relative_l2"),
                            "cv_abs_error": refit_m.get("cv_abs_error")}
                           if refit_m else None),
            "deployed_forward": ({
                "correlation_median": ev["validation"]["correlation"]["median"],
                "correlation_range": [ev["validation"]["correlation"]["min"],
                                       ev["validation"]["correlation"]["max"]],
                "relative_l2_median": ev["validation"]["relative_l2"]["median"],
                "relative_l2_range": [ev["validation"]["relative_l2"]["min"],
                                       ev["validation"]["relative_l2"]["max"]],
                "cv_abs_error_median": ev["validation"]["cv_abs_error"]["median"],
                "cv_abs_error_range": [ev["validation"]["cv_abs_error"]["min"],
                                        ev["validation"]["cv_abs_error"]["max"]],
                "single_mode_corr_median": ev["diagnostics"]["single_mode_corr_median"],
                "pred_pairwise_ncc_median": ev["diagnostics"]["pred_pairwise_ncc_median"],
                "meas_pairwise_ncc_median": ev["diagnostics"]["meas_pairwise_ncc_median"],
                "direction_positive_fraction": ev.get("direction_check", {}).get(
                    "candidate_positive_fraction"),
                "delta_vs_c0": ev["_delta"],
            } if ev else None),
            "refit_elapsed_s": scan.get(folder),
            "verdict": {"decision": verdict, "rationale": rationale},
        }
        rows.append(row)

    compat = _compat(root, args.dataset_root.resolve())

    decisions = {
        "kind": "phase_b_adjudication",
        "candidate_root": str(root),
        "evidence": str(evidence_path),
        "dataset": evidence["dataset"],
        "validation_rows": evidence["validation_rows"],
        "validation_count": evidence["validation_count"],
        "compatibility": compat,
        "direction_ladder": next(
            (c.get("direction_check") for c in evidence["candidates"]
             if c.get("status") == "ok" and c.get("direction_check", {}).get("flips_command_phase")),
            {},
        ),
        "timings": scan,
        "rows": rows,
        "notes": [
            "两条指标口径不同：refit_path 走 PhysicalForwardFit.prediction()+conv2d，"
            "deployed_forward 走 FrozenDefocusForward（成交付前向组件）。",
            "7 条 validation 均为同一 Zernike 幅值 +0.10 的 Z5–Z11 单模，指标噪声大，"
            "布局/增益/配准在 ±0.004 rel_l2 内不可分。",
            "光瞳门控在中心小命令集上不裁剪任何像素，离线无法裁定。",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(decisions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in decisions.items() if k not in ("rows",)}, indent=2, ensure_ascii=False))
    for r in rows:
        rc = None if r["refit_path"] is None else r["refit_path"]["correlation"]
        print(r["id"], r["verdict"]["decision"], "| refit corr=", rc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
