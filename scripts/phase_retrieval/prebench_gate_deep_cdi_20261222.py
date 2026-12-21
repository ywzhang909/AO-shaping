"""Device-free pre-bench gate audit for the deep-CDI phase-retrieval method.

Why this entry exists
---------------------
The frozen protocol (issue #270) re-applies the saved diagnostic gate to six
Yan et al. (2026) phase-retrieval methods. ``deep_cdi`` is recorded as
``sim_verdict=invalid`` because its structural similarity is 0.878864, below
the frozen floor of 0.900, while MAE (0.040061 <= 0.050) and FRCM
(0.183728 <= 0.200) pass. The verdict is frozen and may not be relaxed after
the fact; any method with ``sim_verdict=invalid`` must not be admitted as a
candidate in a device closed loop.

The 2026-12-21 method census records two additional blockers for the Yan
family before any method may return to a device: the capture-side hash gate
(an A-B-B-A filename collision overwrote 7 frames of a planned 20, leaving 13
retained frames whose measured-vs-simulated control difference is below the
noise floor), and the upstream code acquisition for the non-registered
methods.

This entry is the *device-free, dry-run-only* gate audit that must be passed
before a future bench round may even consider this method. It:

* re-applies the frozen simulation gate to the saved reproduction evidence;
* verifies that MAE, SSIM and FRCM are faithful implementations (so the
  failure is a genuine model-quality gap, not a metric bug);
* reads the capture hash-gate status from the saved manifest (read-only);
* checks that the upstream Keras/TF source is present (read-only);
* reports the port-faithfulness gap as a diagnostic: the frozen
  ``DeepCDINet`` has 2,776,144 parameters, while a faithful port of the
  upstream ``create_model`` has 9,445,408 parameters; the frozen network
  omits the second residual block of every down/up layer and halves the
  decoder channel schedule. This can explain the SSIM gap but never rewrites
  the frozen verdict.

It never imports SLM or camera drivers, never acquires a device lock, never
enumerates devices, and never captures. Under the frozen gate the method is
invalid, so this entry always auto-stops with NO-GO before any device step.

Exit codes
----------
0  All blocking gates pass. Not achievable for this method under the frozen
   protocol; reserved for a future round that opens a new, separately frozen
   protocol.
1  At least one blocking gate failed -> NO-GO, auto-stop before any device
   step. This is the current, expected outcome.
2  Configuration / evidence error (missing or unreadable required files).

Usage
-----
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\prebench_gate_deep_cdi_20261222.py

Optional:
    --repro-root PATH   Override the frozen reproduction evidence root.
    --out-dir PATH      Override the output directory.
    --show-plan         Print the planned device sequence (never executes it).

Authoritative sources (not duplicated here):
    report/beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md
    data/debug/phase_recon_census_20261221_115320/census.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))

import numpy as np
import torch

from ml.phase_retrieval import registry as reg
from ml.phase_retrieval.base import wrap_phase
from ml.phase_retrieval.metrics import (
    frcm_phase,
    mae_phase,
    ssim_phase,
)

ALGORITHM = "deep_cdi"

DEFAULT_REPRO_ROOT = ROOT / "data" / "debug" / "yan2026_phase_retrieval" / "repro"
DEFAULT_OUT_DIR = ROOT / "data" / "debug" / "yan2026_deep_cdi_prebench_20261222"

CAPTURE_ROOT = ROOT / "data" / "debug" / "yan2026_phase_retrieval"
DERIVED_CAPTURE = CAPTURE_ROOT / "bench_recover_20261220T130800Z_derived13"
UPSTREAM_MODEL_DIR = (
    CAPTURE_ROOT
    / "upstream"
    / "FourierGSNet"
    / "Benchmarked_Phase_Retrieval_Methods"
    / "Medium-complexity_forward_path-NearField_Xray_Imaging-Fresnel"
    / "deepcdi_Fresnel"
)

FROZEN_PROTOCOL = (
    "report/beam-shaping/logs/plans/"
    "issue270_yan2026_phase_retrieval_protocol_20261217.md"
)
CENSUS = "data/debug/phase_recon_census_20261221_115320/census.md"

#: The frozen capture plan required 20 frames. The A-B-B-A collision overwrote
#: 7 of them, leaving 13; a gate that only checks the 13 retained frames would
#: falsely report GO.
EXPECTED_FRAME_COUNT = 20

#: Frozen reproduction parameters (from ``config.json``).
FROZEN_N_PARAMS = 2776144
#: A faithful port of upstream ``create_model`` (see ``ports/deepcdi_upstream.py``).
FAITHFUL_N_PARAMS = 9445408


# ---------------------------------------------------------------------------
# helpers: read-only evidence checks
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_frozen_gate(repro_root: Path) -> dict[str, Any]:
    """Re-apply the frozen simulation gate to the saved evidence."""
    verdict = reg.sim_verdict(ALGORITHM, repro_root)
    payload = verdict.to_dict()
    payload["decision"] = "GO" if verdict.passed else "NO-GO"
    return payload


def audit_metric_faithfulness(repro_root: Path, n_samples: int = 100) -> dict[str, Any]:
    """Verify our MAE/SSIM/FRCM reproduce the saved per-sample metrics.

    Ground truth is read from the sealed PhaseGAN test h5 files; predictions
    are the saved ``phase_pred.npy``. A near-zero maximum absolute
    difference means the gate failure is a model-quality gap, not a metric
    implementation bug.
    """
    method_dir = repro_root / "phasegan" / ALGORITHM
    pred_path = method_dir / "phase_pred.npy"
    saved_mae = method_dir / "metrics_mae.npy"
    saved_ssim = method_dir / "metrics_ssim.npy"
    saved_frcm = method_dir / "metrics_frcm.npy"
    if not all(p.exists() for p in (pred_path, saved_mae, saved_ssim, saved_frcm)):
        return {"status": "missing_evidence", "decision": "NO-GO"}

    from phasegan_data import manifest_files

    import h5py

    predictions = np.load(pred_path)
    mae_saved = np.load(saved_mae)
    ssim_saved = np.load(saved_ssim)
    frcm_saved = np.load(saved_frcm)
    test_files = manifest_files("test")
    n = min(n_samples, len(predictions), len(test_files), len(mae_saved))

    mae_diff: list[float] = []
    ssim_diff: list[float] = []
    frcm_diff: list[float] = []
    for i in range(n):
        with h5py.File(test_files[i], "r") as handle:
            real = np.asarray(handle["ph"]["real"][:], dtype=np.float32)
            imag = np.asarray(handle["ph"]["imag"][:], dtype=np.float32)
        ground_truth = np.arctan2(imag, real)
        pred = wrap_phase(predictions[i])
        target = wrap_phase(ground_truth)
        mae_diff.append(abs(mae_phase(pred, target) - float(mae_saved[i])))
        ssim_diff.append(abs(ssim_phase(pred, target) - float(ssim_saved[i])))
        frcm_diff.append(abs(frcm_phase(pred, target) - float(frcm_saved[i])))

    max_diff = {
        "mae": float(max(mae_diff)),
        "ssim": float(max(ssim_diff)),
        "frcm": float(max(frcm_diff)),
    }
    faithful = max(max_diff.values()) < 1e-6
    return {
        "status": "verified" if faithful else "mismatch",
        "n_samples_checked": n,
        "max_abs_diff_vs_saved": max_diff,
        "confirmation": (
            "MAE / SSIM / FRCM are faithful implementations; the SSIM "
            "0.8789 failure is a genuine reproduction model-quality gap, not "
            "a metric implementation bug."
            if faithful
            else "Metric implementation differs from saved evidence; investigate."
        ),
        "decision": "GO" if faithful else "NO-GO",
    }


def audit_capture_hash_gate() -> dict[str, Any]:
    """Read the saved capture manifest and report hash-gate status (read-only)."""
    manifest_path = DERIVED_CAPTURE / "capture_manifest.json"
    analysis_path = DERIVED_CAPTURE / "analysis.json"
    if not manifest_path.exists():
        return {
            "status": "missing_manifest",
            "manifest": str(manifest_path.relative_to(ROOT)),
            "decision": "NO-GO",
        }

    manifest = _read_json(manifest_path)
    frames = manifest.get("frames", [])
    frame_count = len(frames)

    hash_verified = 0
    hash_failed = 0
    for frame in frames:
        rel = frame.get("path", "")
        expected = frame.get("file_sha256")
        if not rel or not expected:
            hash_failed += 1
            continue
        path = ROOT / rel
        if not path.exists():
            hash_failed += 1
            continue
        try:
            if _sha256_file(path) == expected:
                hash_verified += 1
            else:
                hash_failed += 1
        except OSError:
            hash_failed += 1

    analysis: dict[str, Any] = {}
    if analysis_path.exists():
        analysis = _read_json(analysis_path)

    count_ok = frame_count == EXPECTED_FRAME_COUNT
    gate_ok = hash_failed == 0 and count_ok
    reasons: list[str] = []
    if not count_ok:
        reasons.append(
            f"frame_count {frame_count} != expected {EXPECTED_FRAME_COUNT} "
            "(7 frames lost to the A-B-B-A filename collision)"
        )
    if hash_failed:
        reasons.append(f"{hash_failed} captured frame(s) failed hash verification")
    return {
        "status": "pass" if gate_ok else "blocked",
        "manifest": str(manifest_path.relative_to(ROOT)),
        "frame_count": frame_count,
        "expected_frame_count": EXPECTED_FRAME_COUNT,
        "hash_verified": hash_verified,
        "hash_failed": hash_failed,
        "reasons": reasons,
        "census_blocker": (
            "A-B-B-A filename collision overwrote 7 frames; the 20-frame "
            "manifest failed its hash gate; only 13 frames were retained and "
            "their measured-vs-simulated control difference is below the "
            "noise floor, so the capture gate is blocked."
        ),
        "analysis_summary": analysis.get("summary", {}),
        "decision": "GO" if gate_ok else "NO-GO",
    }


def audit_upstream_source() -> dict[str, Any]:
    """Check that the upstream deep-CDI Keras/TF source is present (read-only)."""
    required = (
        "0_train-cnn/subfunctions.py",
        "0_train-cnn/train_cnn_xray.py",
        "1_phase-recon/phase_recon.py",
    )
    present = [name for name in required if (UPSTREAM_MODEL_DIR / name).exists()]
    ok = len(present) == len(required)
    return {
        "status": "present" if ok else "missing",
        "present": present,
        "required": list(required),
        "decision": "GO" if ok else "NO-GO",
    }


def audit_port_faithfulness(repro_root: Path) -> dict[str, Any]:
    """Diagnostic: the frozen adapter is a simplified, not faithful, port.

    This never rewrites the frozen verdict; it explains the SSIM gap and
    motivates a separately frozen protocol for a faithful-port rerun.
    """
    config_path = repro_root / "phasegan" / ALGORITHM / "config.json"
    if not config_path.exists():
        return {"status": "missing_config", "decision": "NO-GO"}
    config = _read_json(config_path)
    n_params = int(config.get("n_params", 0))
    faithful = n_params == FAITHFUL_N_PARAMS
    return {
        "status": "faithful" if faithful else "simplified",
        "frozen_n_params": n_params,
        "upstream_faithful_n_params": FAITHFUL_N_PARAMS,
        "param_ratio": round(n_params / FAITHFUL_N_PARAMS, 4),
        "note": (
            "The frozen DeepCDINet omits the second residual block of every "
            "down/up layer and halves the decoder channel schedule "
            "(2,776,144 vs 9,445,408 parameters). This is a diagnostic-only "
            "root-cause hypothesis; it does not overturn the frozen SSIM "
            "verdict. A faithful port is available in "
            "ports/deepcdi_upstream.py for a separately frozen rerun."
        ),
        "decision": "GO" if faithful else "NO-GO",
    }


def planned_device_sequence() -> list[dict[str, str]]:
    """The device sequence a *future* round would run, never executed here."""
    return [
        {
            "step": "freeze_new_protocol",
            "note": "Open a separately frozen protocol; do not relax the issue-270 gate.",
        },
        {
            "step": "retrain_faithful_port",
            "note": "Retrain the faithful upstream port (ports/deepcdi_upstream.py) under the new protocol; keep the frozen verdict untouched.",
        },
        {
            "step": "rejudge_sim_verdict",
            "note": "Re-run the frozen gate on improved evidence; deep_cdi must reach SSIM >= 0.900 while MAE <= 0.050 and FRCM <= 0.200.",
        },
        {
            "step": "fix_capture_hash_gate",
            "note": "Eliminate the A-B-B-A filename collision; re-capture the full 20-frame set with verified hashes.",
        },
        {
            "step": "acquire_device_lock",
            "note": "DeviceLock.default('bench') only after manual release and a verified idle wait.",
        },
        {
            "step": "capture_closed_loop",
            "note": "Known-phase capture with same-recipe simulated control; measure EE_ROI / core CV / target Pearson against the real transfer shaping final phase disc.",
        },
        {
            "step": "release",
            "note": "SLM gray 0 -> SLM close -> camera close -> release lock.",
        },
    ]


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def build_report(repro_root: Path) -> dict[str, Any]:
    frozen_gate = audit_frozen_gate(repro_root)
    metrics = audit_metric_faithfulness(repro_root)
    capture = audit_capture_hash_gate()
    upstream = audit_upstream_source()
    port = audit_port_faithfulness(repro_root)

    blocking = {
        "frozen_simulation_gate": frozen_gate["decision"],
        "capture_hash_gate": capture["decision"],
        "upstream_source": upstream["decision"],
    }
    overall = "GO" if all(v == "GO" for v in blocking.values()) else "NO-GO"

    return {
        "entry": "prebench_gate_deep_cdi_20261222",
        "algorithm": ALGORITHM,
        "device_free": True,
        "dry_run_only": True,
        "authoritative_sources": [FROZEN_PROTOCOL, CENSUS],
        "blocking_gates": blocking,
        "overall_decision": overall,
        "auto_stop_before_device": overall == "NO-GO",
        "details": {
            "frozen_simulation_gate": frozen_gate,
            "metric_faithfulness": metrics,
            "capture_hash_gate": capture,
            "upstream_source": upstream,
            "port_faithfulness_diagnostic": port,
        },
        "frozen_metrics_note": (
            "EE_ROI / core CV / target Pearson are the only shaping judgment and "
            "must be measured against the real transfer shaping final phase disc, "
            "not a blaze or geometry control. MAE / SSIM / FRCM are reconstruction "
            "diagnostics only; subtracting the bench floor or zero order never "
            "moves a frozen gate."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro-root", type=Path, default=DEFAULT_REPRO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--show-plan", action="store_true")
    args = parser.parse_args()

    report = build_report(args.repro_root)

    if args.show_plan:
        print("Planned device sequence (NOT executed):")
        print(json.dumps(planned_device_sequence(), ensure_ascii=False, indent=2))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "prebench_gate.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nReport written to: {report_path.relative_to(ROOT)}")
    print(f"Overall decision: {report['overall_decision']}")

    if report["overall_decision"] == "NO-GO":
        print("Auto-stop: NO-GO before any device step (frozen gate enforced).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
