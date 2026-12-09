"""Diagnose the 2026-12-09 hard stop: pedestal- and zero-order-subtracted metrics.

Read-only: this script only reads frames already on disk.  It never opens the
SLM or the CCD and never takes the bench lock, so it can run while the bench
belongs to another lane.

Question
--------
The 20th frame (``square_seed_zero``, ``role=zero``) tripped
``ee_roi_lt_0.5`` (EE_ROI = 0.3113) and ``core_cv_gt_1.5`` (CV = 2.244) under
the frozen on-machine caliber.  ``_group_metrics`` hands ``image_metrics`` the
*raw* sampled window, so the EE_ROI denominator is the 221x221 window energy
and that window is mostly the measured dark pedestal.  This script asks, as a
diagnostic only:

1. raw vs pedestal-subtracted (``bg`` = median of ``probe/00_dark_pedestal.npy``)
   EE_ROI / core CV, with the denominator definition spelled out;
2. the same after also removing the residual zero order (a scaled ``flat_pre``);
3. peak position, intensity centroid and second moment per caliber, and whether
   the four captured square frames are separable at all.

Calibers
--------
``frozen``
    As captured, window denominator -- what the run actually used.
``pedestal``
    ``frame - bg``, clipped at 0.
``no_zero``
    ``pedestal - alpha * (flat_pre - bg)``, clipped at 0, where ``alpha`` is the
    least-squares scale over the r <= 60 px zero-order neighbourhood.

The frozen judgement is *not* rewritten.  The run stays non-evidence: the
diagnostic numbers only say whether one of its two trips was a pedestal
normalisation artifact.  Output goes to ``offline_hardstop_rootcause.json`` in
the run directory (``--dry-run`` prints without writing).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_RUN = REPO_ROOT / "data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z"
DEFAULT_PHASES = REPO_ROOT / "data/debug/target_phase_bench_capture_20261209/phases"

#: Zero-order radius (frozen denominator, ``--zero-order-radius`` in the capture).
ZERO_ORDER_RADIUS = 40.0
#: Neighbourhood used to fit the residual-zero-order scale ``alpha``.
ZERO_FIT_RADIUS = 60.0
#: Percentage of the highest pixels used for the intensity centroid.
CENTROID_PERCENTILE = 90.0
#: Frozen stop thresholds, repeated here only to evaluate them per caliber.
EE_ROI_MIN = 0.5
CORE_CV_MAX = 1.5


def _load(path: Path) -> np.ndarray:
    return np.asarray(np.load(path), dtype=np.float64)


def _json_load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sample(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """Sample the full CCD frame onto the frozen camera window grid."""
    xi = camera_xy[..., 0].astype(int)
    yi = camera_xy[..., 1].astype(int)
    if xi.min() < 0 or yi.min() < 0 or xi.max() >= frame.shape[1] or yi.max() >= frame.shape[0]:
        raise RuntimeError(f"camera_xy out of bounds: x[{xi.min()},{xi.max()}] y[{yi.min()},{yi.max()}]")
    return frame[yi, xi]


def _disc(shape: tuple[int, int], cx: float, cy: float, radius: float) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius


def _second_moment(img: np.ndarray) -> dict[str, float]:
    """Intensity centroid and rms radius of ``img`` (nan when the sum is <= 0)."""
    total = float(img.sum())
    if total <= 0:
        return {"cx": float("nan"), "cy": float("nan"), "rms_px": float("nan")}
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx = float((img * xx).sum() / total)
    cy = float((img * yy).sum() / total)
    rms = float(np.sqrt((img * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / total))
    return {"cx": cx, "cy": cy, "rms_px": rms}


def _peak(img: np.ndarray) -> dict[str, float]:
    iy, ix = np.unravel_index(int(np.argmax(img)), img.shape)
    return {"x": int(ix), "y": int(iy), "value": float(img[iy, ix])}


def _top_centroid(img: np.ndarray, percentile: float = CENTROID_PERCENTILE) -> dict[str, float]:
    """Centroid of the brightest (100 - percentile)% pixels; nan for a flat frame."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    threshold = float(np.percentile(img, percentile))
    mask = img >= threshold
    weight = np.where(mask, img, 0.0)
    total = float(weight.sum())
    if total <= 0:
        return {"x": float("nan"), "y": float("nan"), "threshold": threshold}
    return {
        "x": float((weight * xx).sum() / total),
        "y": float((weight * yy).sum() / total),
        "threshold": threshold,
    }


def _center_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    if fa.size < 2 or fa.std() == 0 or fb.std() == 0:
        return None
    return float(np.corrcoef(fa, fb)[0, 1])


def _core_roi_moment(img: np.ndarray, cx: float, cy: float, half: int) -> float:
    """rms radius inside a ``+-half`` px box about ``(cx, cy)`` (own centroid)."""
    h, w = img.shape
    x0, x1 = int(round(cx)) - half, int(round(cx)) + half + 1
    y0, y1 = int(round(cy)) - half, int(round(cy)) + half + 1
    roi = np.asarray(img[y0:y1, x0:x1], dtype=np.float64)
    total = float(roi.sum())
    if total <= 0:
        return float("nan")
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mx = float((roi * xx).sum() / total)
    my = float((roi * yy).sum() / total)
    return float(np.sqrt((roi * ((xx - mx) ** 2 + (yy - my) ** 2)).sum() / total))


def _caliber_metrics(win: np.ndarray, objective: Any, frame_total: float) -> dict[str, Any]:
    """EE_ROI (window and full-frame denominators), core CV and target Pearson."""
    from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics

    metrics = image_metrics(win, objective)
    box_energy = float(win[objective.box].sum())
    window_total = float(win.sum())
    return {
        "ee_roi_window": float(metrics["ee_roi"]),
        "ee_roi_frame_denominator": box_energy / frame_total if frame_total > 0 else 0.0,
        "core_cv": metrics["cv"],
        "core_mean": float(metrics["mean"]),
        "target_pearson": metrics["target_pearson"],
        "box_energy": box_energy,
        "window_energy": window_total,
        "frame_energy": frame_total,
        "window_px": int(win.size),
        "box_px": int(objective.box.sum()),
    }


def analyse(run_dir: Path, phases_dir: Path) -> dict[str, Any]:
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

    manifest = _json_load(run_dir / "capture_manifest.json")
    frozen = manifest.get("frozen_denominators", {})
    flat_centroid = frozen.get("flat_centroid_xy", [1229.65, 1106.24])
    ccx, ccy = float(flat_centroid[0]), float(flat_centroid[1])
    camera_xy = _load(phases_dir / "camera_xy.npy")

    dark = _load(run_dir / "probe/00_dark_pedestal.npy")
    bg_median = float(np.median(dark))
    bg_mean = float(dark.mean())
    # Read noise from a dark corner, away from the zero order.
    corner = dark[:200, :200]
    noise_std = float(corner.std())

    flat = _load(run_dir / "flat_pre.npy")
    flat_sub = np.clip(flat - bg_median, 0.0, None)
    zero_fit_mask = _disc(flat.shape, ccx, ccy, ZERO_FIT_RADIUS)

    objective = ShapeObjective(np.asarray(np.load(phases_dir / "square_seed.npz", allow_pickle=True)["target"],
                                          dtype=np.float32))
    box = objective.box
    zoom = float(np.hypot(*(camera_xy[0, 1] - camera_xy[0, 0])))
    box_x = camera_xy[..., 0][box]
    box_y = camera_xy[..., 1][box]

    frames = {
        "flat_pre": run_dir / "flat_pre.npy",
        "probe_00_dark": run_dir / "probe/00_dark_pedestal.npy",
        "probe_01_flat": run_dir / "probe/01_flat.npy",
        "probe_02_zero_a": run_dir / "probe/02_zero_a.npy",
        "probe_03_z4": run_dir / "probe/03_z4_defocus.npy",
        "probe_04_zero_b": run_dir / "probe/04_zero_b.npy",
        "zero": run_dir / "plan_a/square_seed_0_zero.npy",
        "self": run_dir / "plan_a/square_seed_1_self.npy",
        "other": run_dir / "plan_a/square_seed_2_other.npy",
        "transfer": run_dir / "plan_a/square_seed_3_transfer.npy",
    }

    rows: dict[str, Any] = {}
    sampled: dict[str, np.ndarray] = {}
    for name, path in frames.items():
        frame = _load(path)
        frame_sub = np.clip(frame - bg_median, 0.0, None)
        alpha = float((frame_sub[zero_fit_mask] * flat_sub[zero_fit_mask]).sum()
                      / max((flat_sub[zero_fit_mask] ** 2).sum(), 1e-12))
        frame_no_zero = np.clip(frame_sub - alpha * flat_sub, 0.0, None)

        win_raw = _sample(frame, camera_xy)
        win_sub = _sample(frame_sub, camera_xy)
        win_no_zero = _sample(frame_no_zero, camera_xy)
        sampled[name] = win_raw

        disc_zero = _disc(frame.shape, ccx, ccy, ZERO_ORDER_RADIUS)
        half = win_raw.shape[1] // 2
        grid_cx = half + (ccx - float(camera_xy[half, half, 0])) / zoom
        grid_cy = half + (ccy - float(camera_xy[half, half, 1])) / zoom
        window_disc = _disc(win_raw.shape, grid_cx, grid_cy, ZERO_ORDER_RADIUS / zoom)

        rows[name] = {
            "file": str(path.relative_to(run_dir)).replace("\\", "/"),
            "shape": list(frame.shape),
            "peak_raw": _peak(frame),
            "frozen": _caliber_metrics(win_raw, objective, float(frame.sum())),
            "pedestal": _caliber_metrics(win_sub, objective, float(frame_sub.sum())),
            "no_zero": _caliber_metrics(win_no_zero, objective, float(frame_no_zero.sum())),
            "alpha_zero_order": alpha,
            "zero_order": {
                "radius_px": ZERO_ORDER_RADIUS,
                "centre_ccd": [ccx, ccy],
                "disc_px": int(disc_zero.sum()),
                "counts_raw": float(frame[disc_zero].sum()),
                "counts_base_sub": float(frame_sub[disc_zero].sum()),
                "fraction_of_frame_raw": float(frame[disc_zero].sum() / max(frame.sum(), 1e-12)),
                "fraction_of_frame_base_sub": float(frame_sub[disc_zero].sum()
                                                     / max(frame_sub.sum(), 1e-12)),
                "fraction_of_window_raw": float(win_raw[window_disc].sum()
                                                / max(win_raw.sum(), 1e-12)),
                "fraction_of_window_base_sub": float(win_sub[window_disc].sum()
                                                     / max(win_sub.sum(), 1e-12)),
            },
            "pedestal_share_of_window_energy": float(bg_median * win_raw.size
                                                     / max(win_raw.sum(), 1e-12)),
            "pedestal_share_of_box_energy": float(bg_median * int(box.sum())
                                                  / max(float(win_raw[box].sum()), 1e-12)),
            "second_moment_full": {
                "raw": _second_moment(frame),
                "base_sub": _second_moment(frame_sub),
                "no_zero": _second_moment(frame_no_zero),
            },
            "second_moment_core_110": {
                "raw": _core_roi_moment(frame, ccx, ccy, 110),
                "base_sub": _core_roi_moment(frame_sub, ccx, ccy, 110),
                "no_zero": _core_roi_moment(frame_no_zero, ccx, ccy, 110),
            },
            "top_centroid_raw": _top_centroid(frame),
            "top_centroid_pedestal": _top_centroid(frame_sub),
            "top_centroid_no_zero": _top_centroid(frame_no_zero),
            "peak_pedestal": _peak(frame_sub),
            "peak_no_zero": _peak(frame_no_zero),
        }

    roles = ("zero", "self", "other", "transfer")
    pairs: dict[str, Any] = {}
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            diff = sampled[a] - sampled[b]
            pairs[f"{a}_v_{b}"] = {
                "pearson_window_raw": _center_pearson(sampled[a], sampled[b]),
                "diff_rms_counts": float(np.sqrt((diff ** 2).mean())),
                "diff_rms_over_noise": float(np.sqrt((diff ** 2).mean()) / max(noise_std, 1e-12)),
                "peak_shift_px": float(np.hypot(rows[a]["peak_raw"]["x"] - rows[b]["peak_raw"]["x"],
                                                rows[a]["peak_raw"]["y"] - rows[b]["peak_raw"]["y"])),
                "centroid_shift_px_pedestal": float(np.hypot(
                    rows[a]["top_centroid_pedestal"]["x"] - rows[b]["top_centroid_pedestal"]["x"],
                    rows[a]["top_centroid_pedestal"]["y"] - rows[b]["top_centroid_pedestal"]["y"])),
            }

    zero = rows["zero"]
    checks = {
        "frozen_ee_trip": bool(zero["frozen"]["ee_roi_window"] < EE_ROI_MIN),
        "pedestal_ee_trip": bool(zero["pedestal"]["ee_roi_window"] < EE_ROI_MIN),
        "no_zero_ee_trip": bool(zero["no_zero"]["ee_roi_window"] < EE_ROI_MIN),
        "frozen_cv_trip": bool(zero["frozen"]["core_cv"] > CORE_CV_MAX),
        "pedestal_cv_trip": bool(zero["pedestal"]["core_cv"] > CORE_CV_MAX),
        "no_zero_cv_trip": bool(zero["no_zero"]["core_cv"] > CORE_CV_MAX),
        "max_peak_shift_px": max(v["peak_shift_px"] for v in pairs.values()),
        "max_centroid_shift_px_pedestal": max(v["centroid_shift_px_pedestal"] for v in pairs.values()),
        "min_pair_pearson_window_raw": min(v["pearson_window_raw"] for v in pairs.values()),
    }

    return {
        "note": "diagnostic only; the run stays non-evidence, frozen judgement unchanged",
        "run_dir": str(run_dir),
        "manifest_git_head": manifest.get("git_head"),
        "pedestal": {"bg_median_counts": bg_median, "bg_mean_counts": bg_mean,
                     "read_noise_std_counts": noise_std, "source": "probe/00_dark_pedestal.npy"},
        "window": {
            "shape": list(camera_xy.shape[:2]),
            "sampling_step_px": float(zoom),
            "ccd_span_px": [float(box_x.max() - box_x.min()), float(box_y.max() - box_y.min())],
            "box_px": int(box.sum()), "core_px": int(objective.core.sum()),
            "box_ccd_x": [float(box_x.min()), float(box_x.max())],
            "box_ccd_y": [float(box_y.min()), float(box_y.max())],
        },
        "frames": rows,
        "pairs": pairs,
        "checks": checks,
    }


def _fmt(value: float | None, width: int = 6, digits: int = 3) -> str:
    return f"{'-':>{width}}" if value is None else f"{value:>{width}.{digits}f}"


def _report(result: dict[str, Any]) -> None:
    ped = result["pedestal"]
    print(f"pedestal bg={ped['bg_median_counts']:.1f} counts (median), "
          f"noise={ped['read_noise_std_counts']:.3f} counts")
    header = (f"{'frame':<15} {'peak':>6} {'EEraw':>6} {'EEsub':>6} {'EEnoz':>6} "
              f"{'CVraw':>6} {'CVsub':>6} {'CVnoz':>6} {'pear':>6} {'ped%':>6}")
    print(header)
    print("-" * len(header))
    for name, row in result["frames"].items():
        frozen, sub, no_zero = row["frozen"], row["pedestal"], row["no_zero"]
        print(f"{name:<15} {row['peak_raw']['value']:>6.0f} "
              f"{frozen['ee_roi_window']:>6.3f} {sub['ee_roi_window']:>6.3f} "
              f"{no_zero['ee_roi_window']:>6.3f} "
              f"{_fmt(frozen['core_cv'])} {_fmt(sub['core_cv'])} {_fmt(no_zero['core_cv'])} "
              f"{_fmt(frozen['target_pearson'])} "
              f"{row['pedestal_share_of_window_energy'] * 100:>6.1f}")
    print()
    print("pairwise (frozen window, raw):")
    for key, value in result["pairs"].items():
        print(f"  {key:<22} pearson={value['pearson_window_raw']:.4f} "
              f"diff_rms={value['diff_rms_counts']:7.2f} counts "
              f"({value['diff_rms_over_noise']:6.1f} sigma) "
              f"peak_shift={value['peak_shift_px']:4.1f} px "
              f"centroid_shift={value['centroid_shift_px_pedestal']:4.1f} px")
    print()
    print("checks:", json.dumps(result["checks"], ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--phases-dir", type=Path, default=DEFAULT_PHASES)
    parser.add_argument("--out", type=Path, default=None,
                        help="output JSON (default: <run-dir>/offline_hardstop_rootcause.json)")
    parser.add_argument("--dry-run", action="store_true", help="print only, write nothing")
    args = parser.parse_args(argv)

    result = analyse(args.run_dir.resolve(), args.phases_dir.resolve())
    _report(result)

    out = args.out or args.run_dir / "offline_hardstop_rootcause.json"
    if args.dry_run:
        print(f"\n[dry-run] would write {out}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
