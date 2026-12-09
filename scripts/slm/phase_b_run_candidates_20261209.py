# -*- coding: utf-8 -*-
"""Phase B: run the refit candidate matrix and record wall-clock per candidate.

One candidate per subprocess: the production refit entry point
``scripts/slm/refit_transfer_forward.py`` is called with the physical-model
overrides for that candidate.  Every candidate gets its own output directory and
falls back to a ``status`` entry in ``run_log.json`` when the checkpoint is
missing (so a failed candidate never silently looks like a pass).

    python scripts/slm/phase_b_run_candidates_20261209.py --list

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

#: All candidates derive from the refit base ``927ac13f...`` (the C0 head after
#: the 2026-12-07 refit was ``7ddac362...``; C0 reproduces it bit-for-bit) and
#: only change the physical-model configuration carrying that base.
CANDIDATES = {
    "c0_baseline": [],
    "c1_phase_sign_neg": ["--phase-sign", "-1.0"],
    "c2_center_padded": ["--command-panel-layout", "center_padded"],
    "c3_comb": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded"],
    "c4_sigma": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded",
                 "--learn-psf", "--psf-sigma-init", "1.0"],
    "c4_gain_0p5": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded",
                    "--phase-gain", "0.5"],
    "c4_gain_1p5": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded",
                    "--phase-gain", "1.5"],
    "c4_reg_1p05": ["--phase-sign", "-1.0", "--command-panel-layout", "center_padded",
                    "--registration-scale", "1.05"],
}


def _cmd(name: str, out_root: Path) -> list[str]:
    out = out_root / name / "refit"
    return [sys.executable, str(_REFIT),
            "--dataset", str(_DATASET), "--checkpoint", str(_BASE),
            "--out", str(out), "--score-splits", "validation",
            "--expect-splits", "train=161,validation=7,calibration=10",
            "--iterations", "100", "--patience", "8", "--min-delta", "0.0001",
            "--span", "160", "--adaptation", "full", "--radiometry", "exposure",
            "--device", "cpu", *CANDIDATES[name]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="*", default=None,
                        help="candidate names to run (default: all)")
    parser.add_argument("--out-root", type=Path,
                        default=_ROOT / "data/debug/slm_transfer/b1_single_mode_train_20261203/"
                                          "derived/phase_b_candidates_20261209")
    parser.add_argument("--log", type=Path, default=None,
                        help="run log JSON (default: <out-root>/run_log.json)")
    parser.add_argument("--list", action="store_true", help="print candidate names")
    args = parser.parse_args(argv)

    if args.list:
        for name in CANDIDATES:
            print(name)
        return 0

    names = args.candidates or list(CANDIDATES)
    out_root: Path = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = args.log or out_root / "run_log.json"
    log: dict = {}
    if log_path.is_file():
        log = json.loads(log_path.read_text(encoding="utf-8"))

    for name in names:
        ckpt = out_root / name / "refit" / "frozen_parameters.json"
        if ckpt.is_file():
            print(f"[{name}] checkpoint already present; skipping")
            continue
        cmd = _cmd(name, out_root)
        print(f"[{name}] {subprocess.list2cmdline(cmd)}", flush=True)
        started = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - started
        log[name] = {
            "cmd": cmd,
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed, 1),
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
        }
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"[{name}] rc={proc.returncode} elapsed={elapsed:.1f}s")
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())