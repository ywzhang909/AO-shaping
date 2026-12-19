"""Offline migration check: six algorithms -> project SLM-compatible phase.

This is a format / contract verification only. It does **not** claim any
beam-shaping quality (that requires the physical bench, which is blocked in
issue #270). For each of the six algorithms it:

1. Takes a project-style target intensity (``ml.gsnet.dataset.make_target``)
   and source intensity (``make_source_intensity``) on a 256x256 grid.
2. Calls ``design_phase`` twice and checks deterministic output.
3. Encodes the wrapped phase into the frozen SLM panel (1920x1200, pupil
   centre (1050.0, 712.5), radius 262 px, 2*pi = 1023) and checks the shape,
   dtype, range and pupil occupancy.
4. Saves ``phase_design.npz`` and ``migration_summary.json`` under
   ``data/debug/yan2026_phase_retrieval/migration/<algorithm>/``.

Trained PhaseGAN weights are loaded when present under
``data/debug/yan2026_phase_retrieval/repro/phasegan/<algorithm>/weights.pth``;
otherwise the adapter's deterministic seed initialisation is recorded.

Usage:
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\run_migration_check.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from ml.gsnet.dataset import make_source_intensity, make_target
from ml.phase_retrieval import ALGORITHM_ORDER, SLMPanelConfig, build_adapter
from ml.phase_retrieval.migration import slm_encode_result
from phasegan_data import OUT_ROOT

GRID = 256
PANEL = SLMPanelConfig()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _adapter_kwargs(algorithm: str) -> tuple[dict, dict]:
    """Return (kwargs, info) for one algorithm, loading trained weights if any."""
    weights_path = OUT_ROOT / "phasegan" / algorithm / "weights.pth"
    kwargs: dict = {"seed": 22, "device": "cuda:0"}
    info: dict = {
        "weights_path": str(weights_path.relative_to(ROOT)).replace("\\", "/"),
        "weights_loaded": False,
        "weights_sha256": None,
    }
    if weights_path.exists():
        state = torch.load(weights_path, map_location="cpu")
        kwargs["weights"] = state
        info["weights_loaded"] = True
        info["weights_sha256"] = _sha256(weights_path)
    return kwargs, info


def _pupil_stats(panel: np.ndarray) -> dict:
    yy, xx = np.mgrid[0 : PANEL.height, 0 : PANEL.width]
    mask = (yy - PANEL.pupil_center_y) ** 2 + (
        xx - PANEL.pupil_center_x
    ) ** 2 <= PANEL.pupil_radius**2
    inside = panel[mask]
    outside = panel[~mask]
    return {
        "pupil_pixels": int(mask.sum()),
        "inside_min": float(inside.min()),
        "inside_max": float(inside.max()),
        "inside_std": float(inside.std()),
        "outside_abs_max": float(np.abs(outside).max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-root",
        default=str(OUT_ROOT / "migration"),
    )
    args = parser.parse_args()
    out_root = Path(args.out_root).resolve()

    target = make_target("square", size=80, grid=GRID).astype(np.float32)
    source = make_source_intensity(GRID, "gaussian").astype(np.float32)

    report = {
        "issue": 270,
        "task": "offline migration / SLM format contract check (no physical measurement)",
        "grid": GRID,
        "target": {
            "shape": "square",
            "size": 80,
            "generator": "ml.gsnet.dataset.make_target",
        },
        "source": {
            "type": "gaussian",
            "generator": "ml.gsnet.dataset.make_source_intensity",
        },
        "slm_panel": {
            "height": PANEL.height,
            "width": PANEL.width,
            "pupil_center_y": PANEL.pupil_center_y,
            "pupil_center_x": PANEL.pupil_center_x,
            "pupil_radius": PANEL.pupil_radius,
            "two_pi_grayscale": PANEL.two_pi_grayscale,
        },
        "algorithms": {},
        "note": (
            "Offline format verification only. No beam-shaping quality is claimed; "
            "physical verification is blocked (device not released)."
        ),
    }

    rc = 0
    for algorithm in ALGORITHM_ORDER:
        kwargs, info = _adapter_kwargs(algorithm)
        try:
            adapter = build_adapter(algorithm, **kwargs)
            first = adapter.design_phase(target, source)
            second = adapter.design_phase(target, source)
            diff = float(
                np.max(
                    np.abs(
                        first.phase.astype(np.float32) - second.phase.astype(np.float32)
                    )
                )
            )
            mig = slm_encode_result(first, PANEL)
            out_dir = out_root / algorithm
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_dir / "phase_design.npz",
                phase_map=mig.phase_map,
                slm_panel_rad=mig.slm_panel_rad,
                slm_grayscale=mig.slm_grayscale.astype(np.uint16),
            )
            summary = {
                "algorithm": algorithm,
                "status": "ok",
                "mode": mig.mode.value,
                "phase_shape": list(mig.phase_map.shape),
                "phase_dtype": str(mig.phase_map.dtype),
                "phase_min": float(mig.phase_map.min()),
                "phase_max": float(mig.phase_map.max()),
                "wrapped_in_range": bool(
                    mig.phase_map.min() >= -np.pi and mig.phase_map.max() < np.pi
                ),
                "panel_shape": list(mig.slm_panel_rad.shape),
                "panel_dtype": str(mig.slm_panel_rad.dtype),
                "grayscale_shape": list(mig.slm_grayscale.shape),
                "grayscale_dtype": str(mig.slm_grayscale.dtype),
                "grayscale_min": int(mig.slm_grayscale.min()),
                "grayscale_max": int(mig.slm_grayscale.max()),
                "deterministic_max_abs_diff": diff,
                "deterministic": bool(diff <= 1e-5),
                "pupil_stats": _pupil_stats(mig.slm_panel_rad),
                "meta": mig.meta,
                **info,
            }
            (out_dir / "migration_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            report["algorithms"][algorithm] = {
                "status": "ok",
                "deterministic": summary["deterministic"],
                "wrapped_in_range": summary["wrapped_in_range"],
                "weights_loaded": info["weights_loaded"],
                "slm_grayscale_range": [
                    summary["grayscale_min"],
                    summary["grayscale_max"],
                ],
                "pupil_inside_std": summary["pupil_stats"]["inside_std"],
                "pupil_outside_abs_max": summary["pupil_stats"]["outside_abs_max"],
            }
            print(
                f"[migration] {algorithm}: ok det_diff={diff:.3e} weights={info['weights_loaded']} "
                f"gray=[{summary['grayscale_min']},{summary['grayscale_max']}]",
                flush=True,
            )
        except Exception as exc:
            rc = 1
            report["algorithms"][algorithm] = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                **info,
            }
            print(
                f"[migration] {algorithm}: FAILED {type(exc).__name__}: {exc}",
                flush=True,
            )

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "migration_overview.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
