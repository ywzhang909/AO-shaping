"""Device-free pre-bench gate audit for the GS direct unrolling phase-retrieval method.

Why this entry exists
---------------------
The frozen protocol (issue #270) re-applies the saved diagnostic gate to six
Yan et al. (2026) phase-retrieval methods. ``gs_direct_unrolling`` is recorded
as ``sim_verdict=invalid`` because its Fourier-ring correlation metric (FRCM)
is 0.310220, above the frozen ceiling of 0.200, while MAE and SSIM pass. That
verdict is frozen and may not be relaxed after the fact. The protocol further
states that any method with ``sim_verdict=invalid`` must not be admitted as a
candidate in a device closed loop or reported as effective.

The 2026-12-21 method census records two additional blockers for the Yan
family before any method may return to a device:

1. the capture-side hash gate: an A-B-B-A filename collision overwrote 7
   frames, so the 20-frame manifest failed its hash gate (exit 1); only 13
   frames were retained and their measured-vs-simulated control difference
   (< 0.006 rad) is below the noise floor;
2. the upstream code acquisition for the five non-registered methods.

This entry is the *device-free, dry-run-only* gate audit that must be passed
before a future bench round may even consider this method. It:

* re-applies the frozen simulation gate to the saved reproduction evidence;
* verifies that the FRCM implementation is a faithful port of the upstream
  formula (so the failure is a genuine model-quality gap, not a metric bug);
* reads the capture hash-gate status from the saved manifest (read-only);
* checks that the upstream source is present.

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
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\prebench_gate_gs_direct_unrolling_20261222.py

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

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ml.phase_retrieval import registry as reg  # noqa: E402
from ml.phase_retrieval.base import wrap_phase  # noqa: E402
from ml.phase_retrieval.metrics import frcm_phase  # noqa: E402

ALGORITHM = "gs_direct_unrolling"

DEFAULT_REPRO_ROOT = ROOT / "data" / "debug" / "yan2026_phase_retrieval" / "repro"
DEFAULT_OUT_DIR = ROOT / "data" / "debug" / "yan2026_gs_unrolling_prebench_20261222"

CAPTURE_ROOT = ROOT / "data" / "debug" / "yan2026_phase_retrieval"
PRIMARY_CAPTURE = CAPTURE_ROOT / "bench_recover_20261220T130800Z"
DERIVED_CAPTURE = CAPTURE_ROOT / "bench_recover_20261220T130800Z_derived13"
UPSTREAM_MODEL_DIR = (
    CAPTURE_ROOT
    / "upstream"
    / "FourierGSNet"
    / "Benchmarked_Phase_Retrieval_Methods"
    / "Medium-complexity_forward_path-NearField_Xray_Imaging-Fresnel"
    / "ICLR2021_Fresnel_SourceUnknown"
)

FROZEN_PROTOCOL = (
    "report/beam-shaping/logs/plans/"
    "issue270_yan2026_phase_retrieval_protocol_20261217.md"
)
CENSUS = "data/debug/phase_recon_census_20261221_115320/census.md"

#: The frozen capture plan required 20 frames. The A-B-B-A collision overwrote
#: 7 of them, leaving 13; a gate that only checks the 13 retained frames would
#: falsely report GO. The expected count is part of the frozen plan, so a
#: manifest with fewer frames is a blocking failure, not a partial pass.
EXPECTED_FRAME_COUNT = 20


# ---------------------------------------------------------------------------
# helpers: read-only evidence checks
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def upstream_frcm_reference(pred: np.ndarray, target: np.ndarray) -> float:
    """Faithful port of the upstream ``calculate_frcm`` using ``torch.fft``.

    Upstream used the removed ``torch.rfft(..., onesided=False)``; this uses
    the equivalent full complex 2-D FFT and the identical ring-sum, NaN-to-1
    and ``mean((1-FRC)^2)`` reduction. Device and dtype are fixed to CPU /
    float64 accumulation to match the saved reproduction evidence, which was
    computed on CUDA with float64 accumulators.
    """
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError("pred and target must be identical 2-D arrays")
    n = pred.shape[0]
    if pred.shape[1] != n:
        raise ValueError("FRCM requires a square map")
    rnyquist = n // 2

    coords = torch.cat(
        (
            torch.arange(0, rnyquist, dtype=torch.float32),
            torch.arange(-rnyquist, 0, dtype=torch.float32),
        )
    )
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="xy")
    index = torch.round(torch.sqrt(grid_y**2 + grid_x**2)).long()

    f_pred = torch.fft.fft2(torch.as_tensor(pred, dtype=torch.float32))
    f_target = torch.fft.fft2(torch.as_tensor(target, dtype=torch.float32))

    c_r = torch.zeros(rnyquist + 1, dtype=torch.float64)
    c_i = torch.zeros(rnyquist + 1, dtype=torch.float64)
    c_1 = torch.zeros(rnyquist + 1, dtype=torch.float64)
    c_2 = torch.zeros(rnyquist + 1, dtype=torch.float64)

    for radius in range(rnyquist + 1):
        mask = index == radius
        p1, q1 = f_pred.real[mask].double(), f_pred.imag[mask].double()
        p2, q2 = f_target.real[mask].double(), f_target.imag[mask].double()
        if p1.numel() == 0:
            continue
        c_r[radius] = torch.sum(p1 * p2 + q1 * q2)
        c_i[radius] = torch.sum(q1 * p2 - p1 * q2)
        c_1[radius] = torch.sum(p1 * p1 + q1 * q1)
        c_2[radius] = torch.sum(p2 * p2 + q2 * q2)

    denom = torch.sqrt(c_1 * c_2)
    frc = torch.sqrt(c_r**2 + c_i**2) / denom
    frc = torch.where(denom > 0, frc, torch.ones_like(frc))
    return float(torch.mean((1.0 - frc) ** 2).item())


def audit_frozen_gate(repro_root: Path) -> dict[str, Any]:
    """Re-apply the frozen simulation gate to the saved evidence."""
    verdict = reg.sim_verdict(ALGORITHM, repro_root)
    payload = verdict.to_dict()
    payload["decision"] = "GO" if verdict.passed else "NO-GO"
    return payload


def audit_frcm_faithfulness(repro_root: Path, n_samples: int = 5) -> dict[str, Any]:
    """Verify our FRCM equals the upstream formula on the saved pred/GT pairs."""
    pred_path = repro_root / "phasegan" / ALGORITHM / "phase_pred.npy"
    saved_frcm_path = repro_root / "phasegan" / ALGORITHM / "metrics_frcm.npy"
    if not pred_path.exists() or not saved_frcm_path.exists():
        return {"status": "missing_evidence", "decision": "NO-GO"}

    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))
    from phasegan_data import manifest_files  # noqa: PLC0415

    import h5py  # noqa: PLC0415

    predictions = np.load(pred_path)
    saved_frcm = np.load(saved_frcm_path)
    test_files = manifest_files("test")
    n = min(n_samples, len(predictions), len(test_files))

    diffs: list[float] = []
    max_abs: float = 0.0
    for i in range(n):
        with h5py.File(test_files[i], "r") as handle:
            real = np.asarray(handle["ph"]["real"][:], dtype=np.float32)
            imag = np.asarray(handle["ph"]["imag"][:], dtype=np.float32)
        ground_truth = np.arctan2(imag, real)
        pred = wrap_phase(predictions[i])
        target = wrap_phase(ground_truth)
        ours = frcm_phase(pred, target)
        reference = upstream_frcm_reference(pred, target)
        diffs.append(abs(ours - reference))
        max_abs = max(max_abs, abs(ours - saved_frcm[i]))

    faithful = max(diffs) < 1e-6
    return {
        "status": "verified" if faithful else "mismatch",
        "n_samples_checked": n,
        "max_abs_diff_ours_vs_upstream_formula": float(max(diffs)),
        "max_abs_diff_ours_vs_saved": float(max_abs),
        "confirmation": (
            "FRCM implementation is a faithful port of the upstream formula; "
            "the 0.310220 failure is a genuine reproduction model-quality gap, "
            "not a metric implementation bug."
            if faithful
            else "FRCM implementation differs from upstream reference; investigate."
        ),
        "decision": "GO" if faithful else "NO-GO",
    }


def audit_capture_hash_gate() -> dict[str, Any]:
    """Read the saved capture manifest and report hash-gate status (read-only)."""
    manifest_path = DERIVED_CAPTURE / "capture_manifest.json"
    analysis_path = DERIVED_CAPTURE / "analysis.json"
    if not manifest_path.exists():
        return {"status": "missing_manifest", "decision": "NO-GO"}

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
            "manifest failed its hash gate (exit 1). Only 13 frames were "
            "retained and their measured-vs-simulated control difference is "
            "below the noise floor, so the capture gate is blocked."
        ),
        "analysis_summary": analysis.get("summary", {}),
        "decision": "GO" if gate_ok else "NO-GO",
    }


def audit_upstream_source() -> dict[str, Any]:
    """Check that the upstream ICLR source is present (read-only)."""
    required = ("model_ICLR.py", "train_ICLR.py", "Fresnel_propagator.py")
    present = [name for name in required if (UPSTREAM_MODEL_DIR / name).exists()]
    ok = len(present) == len(required)
    return {
        "status": "present" if ok else "missing",
        "present": present,
        "required": list(required),
        "decision": "GO" if ok else "NO-GO",
    }


def planned_device_sequence() -> list[dict[str, str]]:
    """The device sequence a *future* round would run, never executed here."""
    return [
        {"step": "freeze_new_protocol", "note": "Open a separately frozen protocol; do not relax the issue-270 gate."},
        {"step": "fix_capture_hash_gate", "note": "Eliminate the A-B-B-A filename collision; re-capture the full 20-frame set with verified hashes."},
        {"step": "rejudge_sim_verdict", "note": "Re-run the frozen gate on improved evidence; GS direct unrolling must pass FRCM <= 0.200."},
        {"step": "acquire_device_lock", "note": "DeviceLock.default('bench') only after manual release and a verified idle wait."},
        {"step": "capture_closed_loop", "note": "Known-phase capture with same-recipe simulated control; measure EE_ROI / core CV / target Pearson against the real transfer final phase disc."},
        {"step": "release", "note": "SLM gray 0 -> SLM close -> camera close -> lock release in finally."},
    ]


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def build_report(repro_root: Path) -> dict[str, Any]:
    frozen_gate = audit_frozen_gate(repro_root)
    frcm = audit_frcm_faithfulness(repro_root)
    capture = audit_capture_hash_gate()
    upstream = audit_upstream_source()

    blocking = {
        "frozen_simulation_gate": frozen_gate["decision"],
        "capture_hash_gate": capture["decision"],
        "upstream_source": upstream["decision"],
    }
    overall = "GO" if all(v == "GO" for v in blocking.values()) else "NO-GO"

    return {
        "entry": "prebench_gate_gs_direct_unrolling_20261222",
        "algorithm": ALGORITHM,
        "device_free": True,
        "dry_run_only": True,
        "authoritative_sources": [FROZEN_PROTOCOL, CENSUS],
        "blocking_gates": blocking,
        "overall_decision": overall,
        "auto_stop_before_device": overall == "NO-GO",
        "details": {
            "frozen_simulation_gate": frozen_gate,
            "frcm_faithfulness": frcm,
            "capture_hash_gate": capture,
            "upstream_source": upstream,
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
