"""Build the issue #270 evidence index and run registry.

Scans the read-only datasets, upstream reference outputs, single-epoch
benchmarks and the completed per-algorithm reproduction runs under
``data/debug/yan2026_phase_retrieval`` and writes:

* ``evidence_index.json`` -- every artifact path with SHA-256, sizes, and the
  per-algorithm metric/timing summary.
* ``run_registry.json`` -- the frozen-protocol command lines with their exit
  codes and outcome notes (read from ``runs_log.json``, which the runners or
  the operator record).

The index is generated (never hand-edited) and regenerated after any run so
the numbers stay in lock-step with the artifacts on disk.

Usage:
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\build_evidence_index.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from phasegan_data import DATA_ROOT, OUT_ROOT, UPSTREAM_ROOT, sha256_file

PLAN_FILE = (
    ROOT / "report/beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md"
)
OPENCHAMBER_PLAN = Path(
    r"C:\Users\zhangh\.config\openchamber\projects\git_467dd025a304341aa5cee130c131e798"
    r"\plans\1797509127681-yan-2026-ao-shaping.md"
)


def _sha256_bytes(path: Path) -> str:
    return sha256_file(path)


def _file_entry(path: Path) -> dict:
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": _sha256_bytes(path),
        "bytes": path.stat().st_size,
    }


def _mean_rows(folder: Path) -> dict | None:
    """Parse one upstream ``evaluation.txt`` (or equivalent) mean lines."""
    files = sorted(folder.rglob("*.txt"))
    if not files:
        return None
    # prefer the file whose content has a 'Mean MAE' line
    cand = None
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="replace")
        if "Mean MAE" in txt:
            cand = f
            break
    if cand is None:
        cand = files[0]
    txt = cand.read_text(encoding="utf-8", errors="replace")
    out: dict = {}
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("Mean "):
            key, _, val = line.partition(":")
            out[key.replace("Mean ", "").strip()] = float(val)
    return {"file": str(cand.relative_to(ROOT)).replace("\\", "/"), "means": out}


def _upstream_eval_index() -> dict:
    base = UPSTREAM_ROOT / "Evaluations"
    idx: dict = {}
    for sub in sorted(base.iterdir()):
        if not sub.is_dir():
            continue
        rows = _mean_rows(sub)
        if rows is not None:
            idx[sub.name] = rows
    # the GradientDescent_Fresnel evaluation.txt lives in Benchmarked...
    gd = (
        UPSTREAM_ROOT
        / "Benchmarked_Phase_Retrieval_Methods"
        / "Medium-complexity_forward_path-NearField_Xray_Imaging-Fresnel"
        / "GradientDescent_Fresnel"
        / "evaluation.txt"
    )
    if gd.exists():
        idx["GradientDescent_Fresnel"] = _mean_rows(gd.parent)
    return idx


def _repro_entry(algorithm: str) -> dict | None:
    d = OUT_ROOT / "phasegan" / algorithm
    if not d.is_dir():
        return None
    files = sorted(p for p in d.iterdir() if p.is_file())
    entry: dict = {
        "algorithm": algorithm,
        "files": {f.name: _file_entry(f) for f in files},
        "summary": None,
        "train": None,
        "metrics": None,
    }
    cfg = d / "config.json"
    if cfg.exists():
        entry["config"] = json.loads(cfg.read_text(encoding="utf-8"))
    for name in ("train_summary.json", "metrics_summary.json"):
        p = d / name
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            if name == "train_summary.json":
                entry["train"] = j
            else:
                entry["metrics"] = j
    return entry


def main() -> int:
    index: dict = {
        "issue": 270,
        "generated_note": "Regenerate with scripts/phase_retrieval/build_evidence_index.py",
        "environment": {
            "python": sys.version.split()[0],
        },
        "protocol_doc": _file_entry(PLAN_FILE),
        "openchamber_plan": {
            "path": str(OPENCHAMBER_PLAN),
            "exists": OPENCHAMBER_PLAN.exists(),
            "sha256": (
                _sha256_bytes(OPENCHAMBER_PLAN) if OPENCHAMBER_PLAN.exists() else None
            ),
        },
        "datasets": {
            "train_manifest": _file_entry(
                DATA_ROOT / "datasets" / "phasegan_manifest_train.json"
            ),
            "test_manifest": _file_entry(
                DATA_ROOT / "datasets" / "phasegan_manifest_test.json"
            ),
        },
        "upstream_evaluations": _upstream_eval_index(),
        "single_epoch_benchmarks": {},
        "repro": {},
        "migration": {},
        "data_availability": {
            "raf_cdi": "blocked - data must be requested from the Optics Express authors; no public link (evidence in _recon)",
            "inshape_six_shapes": "blocked - Figshare / TU Eindhoven archive returns 403 (evidence in _recon)",
            "note": "No fabricated data; blocked items are reported as Data not available.",
        },
    }

    # single-epoch timing benchmarks
    for bench in sorted(OUT_ROOT.glob("_bench_*")):
        if not bench.is_dir():
            continue
        ts = bench / "train_summary.json"
        if ts.exists():
            j = json.loads(ts.read_text(encoding="utf-8"))
            index["single_epoch_benchmarks"][bench.name] = {
                "algorithm": j.get("algorithm"),
                "mean_epoch_seconds": j.get("mean_epoch_seconds"),
                "peak_gpu_memory_mb": j.get("peak_gpu_memory_mb"),
            }

    for algorithm in (
        "fourier_gsnet",
        "gs_direct_unrolling",
        "sisprnet",
        "deep_cdi",
        "gradient_descent",
        "newton_raphson",
    ):
        entry = _repro_entry(algorithm)
        if entry is not None:
            index["repro"][algorithm] = entry

    mig = OUT_ROOT / "migration" / "migration_overview.json"
    if mig.exists():
        index["migration"] = json.loads(mig.read_text(encoding="utf-8"))

    runs_log = DATA_ROOT / "runs_log.json"
    if runs_log.exists():
        index["run_registry"] = json.loads(runs_log.read_text(encoding="utf-8"))

    out = DATA_ROOT / "evidence_index.json"
    out.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[evidence_index] wrote {out} ({len(json.dumps(index))} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
