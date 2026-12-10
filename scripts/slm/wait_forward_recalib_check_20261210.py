"""Scheduled-task gate for the target->phase PSF-wiring round.

Fires once the forward-recalib lane has *committed* its PSF kernel and the
sigma convention is recorded in the committed source.  Read-only: never edits
the worktree, never takes a git lock for writing.

Contract (OpenChamber scheduled-task ``check``):
  * exit 0 with a short report  -> condition met, the task run goes ahead.
  * print anything / exit 1     -> not yet (or already done): this run is skipped.

Why these gates and not "git status clean for every recalib file": the user's
condition is specifically *forward recalib committed* AND *sigma convention
pinned*.  The sigma convention lives in ``psf_kernel.py`` and its wiring lives
in ``differentiable_defocus_uniformity.py``, so those two committed+clean are
the tightest proxy.  The other three fixes (pupil gate, exposure
normalisation, pupil-gate geometry) are reported as info only, so an unrelated
pending edit there cannot block this lane forever.

The decimation trap: ``camera_xy`` is 221 samples over 440 CCD px (stride 2).
A blaze sigma stated in "CCD px" applied directly on that sampled grid would
over-blur by 2x; the run must read the committed convention and reconcile it
before wiring.  This script only *reports* what the committed source says.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Gate files: committed + clean means the forward recalib (and the sigma
# convention that governs the PSF low-pass) has landed.
GATE_FILES = (
    "src/ao_shaping/algorithm/signal_processing/psf_kernel.py",
    "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
)

# Info-only files: the other two forward fixes; never block on these alone.
INFO_FILES = (
    "src/ao_shaping/utils/wavefront/pupil_gate.py",
    "src/ao_shaping/algorithm/signal_processing/exposure_normalization.py",
    "src/ao_shaping/algorithm/signal_processing/pupil_gate_geometry.py",
    "scripts/slm/validate_forward_recalib_20261210.py",
    "report/shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md",
)

# Set by the task run as its final step so the schedule stops re-firing.
DONE_MARKER = ROOT / "data/debug/target_phase_inversion_20261210/phases_bench_psf/.done"


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=str(ROOT), capture_output=True, text=True, timeout=45
    )


def _at_head(path: str) -> bool:
    return _git("cat-file", "-e", f"HEAD:{path}").returncode == 0


def _porcelain(paths: tuple[str, ...]) -> str:
    proc = _git("status", "--porcelain", "--", *paths)
    return (proc.stdout or "").strip() if proc.returncode == 0 else "<status error>"


def main() -> int:
    try:
        if DONE_MARKER.exists():
            return 1  # already wired; keep skipping.

        # 1) both gate files must be committed (present at HEAD, not untracked).
        missing = [p for p in GATE_FILES if not _at_head(p)]
        if missing:
            return 1  # forward recalib not committed yet.

        # 2) they must be clean right now (the lane is not mid-edit).
        dirty = _porcelain(GATE_FILES)
        if dirty:
            return 1  # still has uncommitted edits.

        # 3) condition met: report what landed and what the convention says.
        log = _git("log", "-1", "--format=%h %s", "--", *GATE_FILES).stdout.strip()
        print("FORWARD-RECALIB COMMITTED AND CLEAN. last commit:", log or "<none>")

        committed_src = _git("show", f"HEAD:{GATE_FILES[0]}").stdout or ""
        convention_lines = [
            ln.rstrip()
            for ln in committed_src.splitlines()
            if any(
                k in ln.lower()
                for k in ("ccd px", "ccd pixel", "采样网格", "sampling grid",
                          "decimat", "stride", "uniform", "actual sigma", "deploy")
            )
        ]
        print("sigma-convention evidence (HEAD:psf_kernel.py):")
        for ln in (convention_lines[:12] or ["  <none — convention not stated; run must resolve it>"]):
            print("  |", ln.strip())

        dirty_info = _porcelain(INFO_FILES)
        print("info files still dirty (non-blocking):", "none" if not dirty_info else "")
        if dirty_info:
            print(dirty_info)

        return 0
    except Exception as exc:  # never crash the scheduler; a check error = skip.
        print("check error:", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
