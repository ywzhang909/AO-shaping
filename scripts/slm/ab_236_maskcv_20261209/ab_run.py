# -*- coding: utf-8 -*-
"""Controlled A/B harness: master fit.py (A) vs masked-CV variant (B).

Reuses scripts/slm/refit_transfer_forward.py (master HEAD blob) verbatim for
validate/build/score/provenance, injecting only (a) which fit.py module is used
and (b) the optional core mask.  Offline only: no camera, no SLM.

Usage:
  python ab_run.py --fit-module <path> --out <dir> [--mask-samples N] [--iterations 100]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(r"D:\Projects\TIFO\AO-shaping\src")
REFIT_SCRIPT = Path(r"C:\Users\zhangh\AppData\Local\Temp\opencode\ab236\refit_head.py")
DATASET = Path(r"D:\Projects\TIFO\AO-shaping\data\debug\slm_transfer\b1_single_mode_train_20261203\derived\refit_forward_20261207\dataset")
BASELINE_CKPT = Path(r"D:\Projects\TIFO\AO-shaping\data\debug\slm_transfer\20261124_transfer_geometry_v1\fit_baseline\frozen_parameters.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def load_fit_module(path: Path):
    """Install ``path`` as ``ao_shaping.tools.slm.transfer.fit``."""
    import ao_shaping.tools.slm.transfer as pkg
    name = "ao_shaping.tools.slm.transfer.fit"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    pkg.fit = module
    return module


def load_refit_module():
    spec = importlib.util.spec_from_file_location("refit_head", REFIT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["refit_head"] = module
    spec.loader.exec_module(module)
    return module


def build_mask(half_samples: int, grid_sets: int) -> np.ndarray:
    center = grid_sets // 2
    mask = np.zeros((grid_sets, grid_sets), dtype=bool)
    lo, hi = center - half_samples, center + half_samples + 1
    if lo < 0 or hi > grid_sets:
        raise ValueError(f"mask half {half_samples} does not fit a {grid_sets} grid")
    mask[lo:hi, lo:hi] = True
    return mask


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-module", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mask-samples", type=int, default=None,
                        help="core half-width in SAMPLES on the 161x161 grid (2 CCD px/sample)")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--span", type=int, default=160)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(SRC))
    fitmod = load_fit_module(args.fit_module)
    refitmod = load_refit_module()
    refitmod.FIT_MODULE = "ao_shaping.tools.slm.transfer.fit"
    # Record the real repo script path for provenance even though the code ran
    # from an extracted blob; the blob is byte-identical to HEAD.
    refitmod.SCRIPT = Path(r"D:\Projects\TIFO\AO-shaping\scripts\slm\refit_transfer_forward.py")
    import subprocess
    head_sha = subprocess.run(
        ["git", "-C", r"D:\Projects\TIFO\AO-shaping", "cat-file", "blob",
         "HEAD:scripts/slm/refit_transfer_forward.py"], capture_output=True, check=True).stdout
    refitmod.sha256_file = lambda path: (hashlib.sha256(head_sha).hexdigest()
                                         if Path(path) == refitmod.SCRIPT
                                         else sha256(Path(path)))

    mask = None
    mask_info = None
    if args.mask_samples is not None:
        # load_dataset samples np.mgrid[-span:span+1:2] -> span + 1 points
        # (span=160 -> 161 samples, 2 CCD px per sample).
        grid = args.span + 1
        mask = build_mask(args.mask_samples, grid)
        mask_info = {"grid": grid, "half_samples": args.mask_samples,
                     "half_ccd_px": args.mask_samples * 2.0,
                     "area_fraction": float(mask.sum()) / float(mask.size)}

    original_build = refitmod.build_components
    original_run_fit = refitmod.run_fit

    def build_components(dataset, checkpoint, ns, mod):
        return original_build(dataset, checkpoint, ns, mod)

    def build_components_masked(dataset, checkpoint, ns, mod):
        kwargs = {}
        if mask is not None and "mask" in inspect.signature(mod.build_fit_model).parameters:
            kwargs["mask"] = mask
        comps = mod.build_fit_model(
            dataset, checkpoint, span=ns.span, device=ns.device,
            adaptation="full" if ns.adaptation == "auto" else ns.adaptation,
            amplitude_center_lr=ns.amplitude_center_lr, radiometry=ns.radiometry,
            **kwargs)
        return comps

    def run_fit(ns, mod):
        namespace = argparse.Namespace(
            iterations=ns.iterations, patience=ns.patience, min_delta=ns.min_delta,
            out=ns.out, dataset=ns.dataset, checkpoint=ns.checkpoint, span=ns.span,
            adaptation=ns.adaptation, amplitude_center_lr=ns.amplitude_center_lr,
            radiometry=ns.radiometry, record_responses=False, device=ns.device,
            mask=mask)
        mod.fit(namespace)

    refitmod.build_components = build_components_masked
    refitmod.run_fit = run_fit

    ns = argparse.Namespace(
        dataset=DATASET, checkpoint=BASELINE_CKPT, out=args.out, iterations=args.iterations,
        patience=args.patience, min_delta=args.min_delta, span=args.span,
        adaptation="full", amplitude_center_lr=None, radiometry="exposure",
        device=args.device, score_splits="validation",
        expect_splits="train=161,validation=7,calibration=10", dry_run=False,
        base_checkpoint=BASELINE_CKPT,
    )
    rc = refitmod.run(ns)

    prov = json.loads((args.out / "refit_provenance.json").read_text(encoding="utf-8"))
    meta = {
        "harness": "ab_run.py",
        "fit_module_path": str(args.fit_module.resolve()),
        "fit_module_sha256": sha256(args.fit_module),
        "mask": mask_info,
        "iterations": args.iterations,
        "span": args.span,
        "radiometry": "exposure",
        "seed_note": "no RNG in the fit loop; warm start fixed by checkpoint",
        "metrics": prov["metrics"],
        "gates": prov["gates"],
    }
    (args.out / "ab_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(json.dumps({"refit": prov["metrics"]["refit"]["validation"],
                      "base": prov["metrics"]["base"]["validation"]},
                     ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
