"""Recompute the 28-pair target-ordering agreement from stored evidence only.

Why
---
The 2026-12-08 bench report quoted "9/28" as the phase gate's target-ordering
agreement.  No artifact under the bench-calibration data directory stores that
statistic: ``verify.json`` holds only per-capture ``target_pearson``.  The
quoted value equals the sibling amplitude-gate session's ``legacy_raw`` and
``amplitude_gate_only`` numbers (``data/debug/amplitude_gate_recalib_20261208/
evidence.json``), so it is not a phase-gate result.  This script recomputes the
statistic from stored artifacts: no camera, no SLM, no new forward model.

Definition
----------
``scripts/slm/forward_recalib_20261208.py::pair_agreement`` -- for the eight
archived pilot phases, take model and measured ``target_pearson`` per capture,
walk all 28 unordered capture pairs, count how often the two orderings agree
(same sign of the difference), and skip a pair when either difference is
smaller than 1e-12.  The count is symmetric in its two arguments.

Anchors
-------
``wide``: ``anchored.pilot_20261128_peak`` -- 221x221 historical pilot window.
``roi``:  ``task_roi``                    -- 51x51 task-ROI window.

Commands
--------
    python scripts/slm/bench_forward_calib_target_ordering_benchcalib_20261208.py
"""
from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "data/debug/bench_forward_calib_20261208"
VERIFY = RUN_DIR / "verify.json"
OUT = RUN_DIR / "ordering_agreement.json"
SIBLING = ROOT / "data/debug/amplitude_gate_recalib_20261208/evidence.json"
TOL = 1e-12
VARIANTS = ("ungated", "gated")
DEFINITION = {
    "source": "scripts/slm/forward_recalib_20261208.py::pair_agreement",
    "rule": "same-sign pairwise ordering over all 28 unordered capture pairs",
    "skip": "abs(delta) < 1e-12 on either side",
    "n_captures": 8,
}


def pair_agreement(
    model: list[float], measured: list[float], labels: list[str]
) -> dict[str, Any]:
    """Count ordering agreements and name the pairs that disagree."""
    agree = 0
    total = 0
    failures: list[dict[str, Any]] = []
    for i, j in itertools.combinations(range(len(model)), 2):
        delta_model = float(model[i] - model[j])
        delta_measured = float(measured[i] - measured[j])
        if abs(delta_model) < TOL or abs(delta_measured) < TOL:
            continue
        total += 1
        if delta_model * delta_measured > 0.0:
            agree += 1
        else:
            failures.append(
                {
                    "pair": [labels[i], labels[j]],
                    "delta_model": round(delta_model, 6),
                    "delta_measured": round(delta_measured, 6),
                }
            )
    return {"agreement": agree, "pairs": total, "failures": failures}


def _phase_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row["label"]).startswith("phase_")]


def evaluate_anchor(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    """Ordering agreement for one anchor and one gating variant."""
    rows = _phase_rows(rows)
    labels = [str(row["label"]) for row in rows]
    model = [float(row[variant]["target_pearson"]["predicted"]) for row in rows]
    measured = [float(row[variant]["target_pearson"]["measured"]) for row in rows]
    return {
        "labels": labels,
        "model_target_pearson": model,
        "measured_target_pearson": measured,
        **pair_agreement(model, measured, labels),
    }


def cross_check(path: Path) -> dict[str, Any] | None:
    """Run the same rule on the sibling session's stored variant rows."""
    if not path.exists():
        return None
    evidence = json.loads(path.read_text(encoding="utf-8"))
    variants: dict[str, Any] = {}
    for name, item in evidence.get("variants", {}).items():
        rows = item.get("rows", [])
        labels = [str(row["label"]) for row in rows]
        model = [float(row["model_target_pearson"]) for row in rows]
        measured = [float(row["measured_target_pearson"]) for row in rows]
        result = pair_agreement(model, measured, labels)
        stored = item.get("summary", {}).get("target_ordering_agreement")
        variants[name] = {
            "recomputed": f"{result['agreement']}/{result['pairs']}",
            "stored_summary": stored,
            "matches": result["agreement"] == stored,
        }
    return {"source": str(path.resolve()), "variants": variants}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", default=str(VERIFY))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--cross-check", default=str(SIBLING))
    args = parser.parse_args(argv)

    verify = json.loads(Path(args.verify).read_text(encoding="utf-8"))
    anchored_rows = verify["anchored"]["pilot_20261128_peak"]["rows"]
    payload = {
        "schema": "bench_forward_calib_target_ordering/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "definition": DEFINITION,
        "inputs": {"verify": str(Path(args.verify).resolve())},
        "anchors": {
            "wide": {
                "source": "anchored.pilot_20261128_peak",
                "variants": {
                    variant: evaluate_anchor(anchored_rows, variant)
                    for variant in VARIANTS
                },
            },
            "roi": {
                "source": "task_roi",
                "variants": {
                    variant: evaluate_anchor(verify["task_roi"]["rows"], variant)
                    for variant in VARIANTS
                },
            },
        },
        "sibling_cross_check": cross_check(Path(args.cross_check)),
    }

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    for anchor in ("wide", "roi"):
        for variant in VARIANTS:
            item = payload["anchors"][anchor]["variants"][variant]
            print(f"{anchor:4s} {variant:8s} {item['agreement']}/{item['pairs']}")
    if payload["sibling_cross_check"]:
        for name, item in payload["sibling_cross_check"]["variants"].items():
            print(
                f"cross-check {name}: recomputed {item['recomputed']} "
                f"vs stored {item['stored_summary']} matches={item['matches']}"
            )
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
