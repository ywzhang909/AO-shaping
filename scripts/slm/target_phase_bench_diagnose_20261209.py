"""Non-evidence run re-analysis: locate bright core + per-shape shutter-choice.

Read-only.  Purpose:
1. Find where the *sharp* bright core actually is on the CCD (95th-percentile
   centred moment), not just the raw pedestal-weighted centroid.
2. Report base-subtracted EE / CV / Pearson for the four captured square frames
   using the *discovered* core centre, so the Plan A "insufficient EE/CV" is
   judged on a self-consistent centre.
3. Compare flat_pre (0 phase, 0.05 ms) with square square_seed_self / other to
   quantify commanded-phase separability on the actual captured exposure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TASK = REPO_ROOT / "data/debug/target_phase_bench_capture_20261209"
RUN = TASK / "run_20261209T032833Z"


def _json_load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _sharp_centre(f: np.ndarray, pct: float = 90.0):
    """Centroid of the brightest (>= pct) pixels: robust to pedestal."""
    base = float(np.percentile(f, 1.0))
    top = f[f >= np.percentile(f, pct)]
    thr = float(np.percentile(f, pct))
    yy, xx = np.mgrid[0:f.shape[0], 0:f.shape[1]]
    m = f >= thr
    w = (f - base).clip(0) * m
    tot = w.sum()
    if tot <= 0:
        return None
    cx = float((w * xx).sum() / tot)
    cy = float((w * yy).sum() / tot)
    return cx, cy, thr, int(top.size)


def _frame_metrics(frame: np.ndarray, cx: float, cy: float, base: float) -> dict:
    f = np.asarray(frame, dtype=np.float64) - base
    f = f.clip(0)
    h, w = frame.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    circle = r2 <= 262.0 ** 2
    tot = f.sum()
    cv_core = float(f[circle].std() / max(f[circle].mean(), 1e-12))
    w2 = float(np.sqrt((f * r2).sum() / max(tot, 1e-12)))

    def frac(r):
        return float(f[r2 <= r * r].sum() / max(tot, 1e-12))

    # target-region EE: fraction of energy within an annulus comparable to
    # expected shape footprint (target side 80 px -> radius ~40 px)
    ee_80 = frac(80.0)
    ee_120 = frac(120.0)
    return {
        "cv_r262": cv_core,
        "ee_r80": ee_80,
        "ee_r120": ee_120,
        "ee_r262": frac(262.0),
        "second_moment_px": w2,
        "max_peak": float(frame.max()),
        "base": base,
    }


def main() -> int:
    m = _json_load(RUN / "capture_manifest.json")
    out: dict = {"note": "non-evidence hard-stop run; analysis only", "frames": {}}
    files = [
        ("flat_pre", RUN / "flat_pre.npy"),
        ("square_seed_0_zero", RUN / "plan_a/square_seed_0_zero.npy"),
        ("square_seed_1_self", RUN / "plan_a/square_seed_1_self.npy"),
        ("square_seed_2_other", RUN / "plan_a/square_seed_2_other.npy"),
    ]
    for name, p in files:
        if not p.exists():
            continue
        f = np.load(p)
        sc = _sharp_centre(f.astype(np.float64))
        cx, cy, thr, npix = sc
        base = float(np.percentile(f, 1.0))
        met = _frame_metrics(f, cx, cy, base)
        met.update({
            "file": name,
            "shape": list(f.shape),
            "sharp_centre": [cx, cy],
            "sharp_threshold": thr,
            "sharp_npx": npix,
        })
        out["frames"][name] = met
        print(f"--- {name}")
        print(f"  sharp centre = ({cx:.1f}, {cy:.1f})  thr=%.1f  npx=%d" % (
            thr, npix))
        print("  base=%.1f  peak=%.0f  cv_r262=%.3f  EE80=%.3f EE120=%.3f EE262=%.3f"
              % (base, met["max_peak"], met["cv_r262"], met["ee_r80"],
                 met["ee_r120"], met["ee_r262"]))
        print("  2nd moment (base-sub) = %.1f px" % met["second_moment_px"])

    # Pairwise similarity of sharp-core arrays at the discovered centre.
    keys = [k for k in out["frames"] if k != "flat_pre"]
    if len(keys) >= 2:
        arrs = {k: np.load(RUN / "plan_a" / f"{k}.npy").astype(np.float64)
                for k in keys}
        cx = float(np.mean([out["frames"][k]["sharp_centre"][0] for k in keys]))
        cy = float(np.mean([out["frames"][k]["sharp_centre"][1] for k in keys]))
        out["sharp_centre_mean"] = [cx, cy]
        out["pairs"] = {}
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                fa = arrs[a] - np.percentile(arrs[a], 1)
                fb = arrs[b] - np.percentile(arrs[b], 1)
                out["pairs"][f"{a}_vs_{b}"] = float(np.corrcoef(fa.ravel(), fb.ravel())[0, 1])
        print("=== pairwise pearson (base-sub, full frame) ===")
        for k, v in out["pairs"].items():
            print(f"  {k}: {v:.4f}")

    out_path = RUN / "offline_diagnosis.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
