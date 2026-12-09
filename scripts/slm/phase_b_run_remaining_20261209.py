# -*- coding: utf-8 -*-
"""Phase B: run the remaining refit candidates sequentially (serial lane).

The three axis candidates C1/C2/C3 were started first; this entry runs the
sensitivity refits (gain, registration) one at a time so the single CPU lane is
not over-subscribed.  Every run uses the production refit entry point unchanged
plus the physical-model override for that candidate.

    python scripts/slm/phase_b_run_remaining_20261209.py

"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_DATASET = _ROOT / "data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_forward_20261207/dataset"
_BASE = _ROOT / "data/debug/slm_transfer/20261124_transfer_geometry_v1/fit_baseline/frozen_parameters.json"
_REFIT = _ROOT / "scripts/slm/refit_transfer_forward.py"

CANDIDATES = {
    "c4_gain_0p5": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded",
                    "--phase-gain", "0.5"],
    "c4_gain_1p5": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded",
                    "--phase-gain", "1.5"],
    "c4_reg_1p05": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded",
                    "--registration-scale", "1.05"],
}


def _cmd(name: str, out_root: Path) -> list[str]:
    return [sys.executable, str(_REFIT),
            "--dataset", str(_DATASET), "--checkpoint", str(_BASE),
            "--out", str(out_root / name / "refit"), "--score-splits", "validation",
            "--expect-splits", "train=161,validation=7,calibration=10",
            "--iterations", "100", "--patience", "8", "--min-delta", "0.0001",
            "--span", "160", "--adaptation", "full", "--radiometry", "exposure",
            "--device", "cpu", *CANDIDATES[name]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path,
                        default=_ROOT / "data/debug/slm_transfer/b1_single_mode_train_20261203/"
                                          "derived/phase_b_candidates_20261209")
    args = parser.parse_args(argv)
    out_root: Path = args.out_root.resolve()
    log_path = out_root / "run_log_sensitivity.json"
    log: dict = {}
    for name in CANDIDATES:
        cmd = _cmd(name, out_root)
        print(f"[{name}] {subprocess.list2cmdline(cmd)}", flush=True)
        started = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - started
        log[name] = {"cmd": cmd, "returncode": proc.returncode,
                     "elapsed_s": round(elapsed, 1),
                     "stdout_tail": proc.stdout[-2000:],
                     "stderr_tail": proc.stderr[-2000:]}
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"[{name}] rc={proc.returncode} elapsed={elapsed:.1f}s", flush=True)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())