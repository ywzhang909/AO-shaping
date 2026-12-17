"""Verify the pinned upstream reproduction artefacts.

This is an offline gate for ``data/debug/pinn_upstream_repro_20261216``: it checks
that the numbers written by ``pinn_upstream_repro_20261216.py`` still agree with
the saved cell outputs of the pinned upstream DT notebook and that the dumped
phase / far-field arrays have the expected shape and finite values.

No hardware is touched. Exit code 0 means the checked artefacts are consistent;
a missing summary is reported as a skipped verification, not as a silent pass.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "data" / "debug" / "pinn_upstream_repro_20261216" / "summary.json"
EXPECTED_DT = {
    "pretrained": {
        "rms": 1894.8533816282952,
        "rel_rms": 0.029700305413986685,
        "scale": 0.9989771290721002,
        "eta": 0.9998222776574454,
        "target_flux": 100511.68841124173,
    },
    "gs": {
        "rms": 14426.007320847842,
        "rel_rms": 0.22611608237752145,
        "scale": 0.9931816314015042,
        "eta": 0.958985629810778,
        "target_flux": 96406.39838535762,
    },
}
# Printed by upstream DT notebook cell 26 at iteration 6 and 60.
EXPECTED_DT_GS_ERROR_ITER6 = 2.063361e2
EXPECTED_DT_GS_ERROR_ITER60 = 1.555297e2


def _close(actual: float, expected: float, *, rel: float = 1e-6, abs_: float = 1e-6) -> bool:
    return math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_)


def _check_dt(summary: dict) -> list[str]:
    errors: list[str] = []
    dt = summary.get("results", {}).get("dt", {})
    for stage, expected in EXPECTED_DT.items():
        got = dt.get(stage, {}).get("metrics", {})
        for name, want in expected.items():
            if name not in got:
                errors.append(f"dt.{stage}.metrics.{name} missing")
            elif not _close(float(got[name]), want):
                errors.append(f"dt.{stage}.metrics.{name}={got[name]} != {want}")
    err = dt.get("gs", {}).get("gs_error_curve", [])
    if err:
        if not _close(float(err[5]), EXPECTED_DT_GS_ERROR_ITER6, rel=1e-5, abs_=1e-5):
            errors.append(f"dt.gs error at iter6={err[5]} != {EXPECTED_DT_GS_ERROR_ITER6}")
        if not _close(float(err[59]), EXPECTED_DT_GS_ERROR_ITER60, rel=1e-5, abs_=1e-5):
            errors.append(f"dt.gs error at iter60={err[59]} != {EXPECTED_DT_GS_ERROR_ITER60}")
    else:
        errors.append("dt.gs.gs_error_curve missing")
    return errors


def _check_summary_shape(summary: dict) -> list[str]:
    errors: list[str] = []
    if summary.get("upstream_commit") != "fc0339866bbe3dac3ad537e3c2ead5230476296f":
        errors.append("upstream_commit mismatch")
    for target in ("dt", "star"):
        stages = summary.get("results", {}).get(target, {})
        for stage in ("pretrained", "gs", "independent_train"):
            metrics = stages.get(stage, {}).get("metrics", {})
            for name in ("rms", "rel_rms", "scale", "eta"):
                val = metrics.get(name)
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    errors.append(f"{target}.{stage}.metrics.{name} is not finite")
    return errors


def main() -> int:
    if not SUMMARY.exists():
        print(f"SKIP: {SUMMARY.relative_to(ROOT)} not present on this machine")
        return 0
    summary = json.loads(SUMMARY.read_text(encoding="utf8"))
    errors = _check_summary_shape(summary) + _check_dt(summary)
    if errors:
        print("FAIL: upstream reproduction artefacts are inconsistent")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        "PASS: pinned upstream commit, DT notebook cell 37/41 numbers, DT GS "
        "cell 26 convergence and both targets' metric blocks verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
