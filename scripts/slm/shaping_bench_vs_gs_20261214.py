"""Bench spot (measured) versus the GS seed, per shape, in the 221 px window.

Panels per row: no command (zero) | GS phase applied | differentiable-model final
phase applied.  Windows are sampled with ``camera_xy.npy``, the same frozen
sampling grid the forward model uses, so the bench and model images share one
口径.

Metrics come from ``image_metrics`` / ``ShapeObjective`` (multishape_objective),
the same functions the earlier bench reports used.

Run: ``.venv/Scripts/python.exe scripts/slm/shaping_bench_vs_gs_20261214.py``
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ao_shaping.algorithm.signal_processing.multishape_objective import (  # noqa: E402
    ShapeObjective, image_metrics)

RUN = ROOT / "data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z"
PH = ROOT / "data/debug/target_phase_bench_capture_20261209/phases"
OUT = ROOT / "docs" / "dev"
SHAPES = ("square", "star", "triangle")
ROLES = (("zero", "_0_zero", "no command"), ("gs", "_1_self", "GS seed phase"),
         ("final", "_1_self", "model final phase"))


def main():
    xy = np.load(PH / "camera_xy.npy")
    xi = xy[..., 0].astype(int)
    yi = xy[..., 1].astype(int)
    rows, payload = [], {}
    for shape in SHAPES:
        z = np.load(PH / f"{shape}_seed.npz", allow_pickle=True)
        tgt = np.asarray(z["target"], dtype=np.float32)
        obj = ShapeObjective(tgt)
        imgs = {}
        for role, suffix, _ in ROLES:
            name = "seed" if role != "final" else "final"
            path = RUN / "plan_a" / f"{shape}_{name}{suffix}.npy"
            frame = np.load(path).astype(np.float64)
            imgs[role] = frame[yi, xi]
        base = float(np.percentile(imgs["zero"], 1.0))
        entry = {"target_mask_px": int((tgt > 0.5 * tgt.max()).sum()), "roles": {}}
        for role, _, label in ROLES:
            w = np.clip(imgs[role] - base, 0, None)
            m = image_metrics(w, obj)
            entry["roles"][role] = {
                "label": label,
                "source": f"plan_a/{shape}_{'seed' if role != 'final' else 'final'}"
                          f"{dict((r, s) for r, s, _ in ROLES)[role]}.npy",
                "target_pearson": float(m["target_pearson"]),
                "cv": float(m["cv"]),
                "ee_roi": float(m["ee_roi"]),
                "window_total": float(w.sum()),
                "peak": float(w.max()),
            }
        payload[shape] = entry
        rows.append((shape, imgs, tgt, entry))
        print(shape, {k: {kk: round(vv, 4) for kk, vv in v.items()
                          if isinstance(vv, float)} for k, v in entry["roles"].items()},
              flush=True)

    fig, axs = plt.subplots(len(SHAPES), 3, figsize=(12.4, 10.2))
    gamma = 0.45  # display only: each panel normalised to its own peak
    for r, (shape, imgs, tgt, entry) in enumerate(rows):
        base = float(np.percentile(imgs["zero"], 1.0))
        for c, (role, _, label) in enumerate(ROLES):
            w = np.clip(imgs[role] - base, 0, None)
            ax = axs[r, c]
            ax.imshow(np.power(w / max(w.max(), 1e-12), gamma), cmap="inferno",
                      vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.contour(tgt, levels=[0.5], colors="cyan", linewidths=0.7)
            e = entry["roles"][role]
            ax.set_title(f"{shape} — {label}", fontsize=10)
            ax.set_xlabel(f"Pearson {e['target_pearson']:.3f}   CV {e['cv']:.2f}   "
                          f"EE {e['ee_roi']:.2f}   peak {e['peak']:.0f}   "
                          f"total {e['window_total']:.0f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("bench measurement, 221 px window sampled by camera_xy.npy "
                 "(baseline = 1st percentile; each panel normalised to its own peak, "
                 f"display gamma {gamma}; cyan = target outline)", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.tight_layout()
    fig.savefig(OUT / "shaping_bench_vs_gs_20261214.png", dpi=200)
    plt.close(fig)

    meta = dict(
        kind="bench measurement (plan_a frames, run_20261210T020143Z)",
        window="221x221, camera_xy.npy sampling grid",
        baseline="1st percentile of the same-shape zero frame",
        roles={r: {"suffix": s, "label": l} for r, s, l in ROLES},
        results=payload,
    )
    (OUT / "shaping_bench_vs_gs_20261214.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
