"""Write the training-domain statistics JSON used by the input-alignment ablation.

The ablation needs a *measured* target domain rather than a remembered constant.
This script computes it from the PhaseGAN training split (the data the frozen
``fourier_gsnet`` weights were trained on) and writes a small JSON next to the
ablation outputs.

    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\domain_stats_20261221.py \\
        --out data/debug/yan2026_phase_retrieval/<run>/domain_stats_train.json

All numbers are pure functions of the h5 files; the manifest SHA256 values are
copied through so a reader can check which files were used.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "phase_retrieval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "phase_retrieval"))


def compute_stats(
    split: str, *, limit: int | None = None
) -> tuple[dict[str, Any], np.ndarray]:
    """Global and per-sample statistics of one PhaseGAN split's intensity."""
    from phasegan_data import load_split

    data = load_split(split, limit=limit, device="cpu")
    intensity = data.intensity.numpy().astype(np.float64)
    n = intensity.shape[0]
    flat = intensity.reshape(n, -1)
    per_sample_mean = flat.mean(axis=1)
    per_sample_max = flat.max(axis=1)
    per_sample_min = flat.min(axis=1)
    per_sample_peak_over_mean = per_sample_max / np.maximum(per_sample_mean, 1e-12)
    stats = {
        "split": split,
        "n_samples": int(n),
        "limit": limit,
        "global_mean": float(intensity.mean()),
        "global_std": float(intensity.std()),
        "global_min": float(intensity.min()),
        "global_max": float(intensity.max()),
        "global_peak_over_mean": float(intensity.max() / max(float(intensity.mean()), 1e-12)),
        "per_sample_mean": {
            "min": float(per_sample_mean.min()),
            "median": float(np.median(per_sample_mean)),
            "max": float(per_sample_mean.max()),
        },
        "per_sample_max": {
            "min": float(per_sample_max.min()),
            "median": float(np.median(per_sample_max)),
            "max": float(per_sample_max.max()),
        },
        "per_sample_min": {
            "min": float(per_sample_min.min()),
            "median": float(np.median(per_sample_min)),
            "max": float(per_sample_min.max()),
        },
        "per_sample_peak_over_mean": {
            "min": float(per_sample_peak_over_mean.min()),
            "median": float(np.median(per_sample_peak_over_mean)),
            "max": float(per_sample_peak_over_mean.max()),
        },
    }
    if limit is None:
        from phasegan_data import dataset_hashes

        stats["dataset_hashes"] = dataset_hashes(split)
    return stats, intensity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--split", default="test", help="PhaseGAN split name")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N samples")
    args = parser.parse_args(argv)

    stats, _ = compute_stats(args.split, limit=args.limit)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/phase_retrieval/domain_stats_20261221.py",
        "stats": stats,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{args.split}: n={stats['n_samples']} mean={stats['global_mean']:.6f} "
        f"max={stats['global_max']:.6f} peak/mean={stats['global_peak_over_mean']:.4f}"
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
