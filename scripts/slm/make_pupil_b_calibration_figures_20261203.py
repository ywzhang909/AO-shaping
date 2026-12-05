"""Generate the derived figures for the route-(b) MIL calibration reports.

Purely offline: reads the untouched sweep frames and ``sweep_records.npz`` from
``data/model_in_loop_hw_pupil_20261202`` and writes presentation-only PNGs into
``report/shape_trials/pupil_b_calibration_20261203/figures``. It never changes a
raw frame, never recalculates a fit, and touches no device.

    python scripts/slm/make_pupil_b_calibration_figures_20261203.py

The phase panels keep the runbook's ``twilight`` convention and the far-field
panels its ``inferno`` convention; the saved PNGs are already colormapped, so
this script displays their RGB values verbatim.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_in_loop_hw_pupil_20261202"
FRAMES = DATA / "frames" / "sweep"
FIG_DIR = ROOT / "report" / "shape_trials" / "pupil_b_calibration_20261203" / "figures"

#: Representative raw frames: baseline, the narrow-coefficient fit points, the
#: large defocus outside the fit band, and four other fitted/degenerate modes.
PAIRS = (
    "flat",
    "defocus-0.75",
    "defocus+0.75",
    "defocus+4.00",
    "coma_x+0.60",
    "astig_x+1.50",
    "spherical+0.60",
    "tiltx+1.00_0",
)
MODES = ("defocus", "astig_x", "astig_y", "coma_x", "coma_y", "spherical")


def _crop_center(image: np.ndarray, size: int = 760) -> np.ndarray:
    """Crop a square around the saved CCD frame's centre for legibility."""
    h, w = image.shape[:2]
    y0 = max(0, (h - size) // 2)
    x0 = max(0, (w - size) // 2)
    return image[y0 : y0 + size, x0 : x0 + size]


def make_phase_and_far_field() -> Path:
    """One row per representative sweep point: SLM phase next to CCD frame."""
    missing = [p for p in PAIRS if not (FRAMES / f"{p}_phase.png").is_file()]
    if missing:
        raise FileNotFoundError(f"missing sweep frames: {missing}")
    fig, axes = plt.subplots(len(PAIRS), 2, figsize=(9.6, 2.05 * len(PAIRS)))
    for row, tag in enumerate(PAIRS):
        phase = imread(FRAMES / f"{tag}_phase.png")
        frame = _crop_center(imread(FRAMES / f"{tag}_ccd.png"))
        axes[row, 0].imshow(phase)
        axes[row, 0].set_title(f"{tag}: SLM phase (twilight, 0..2π)", fontsize=8)
        axes[row, 1].imshow(frame)
        axes[row, 1].set_title(f"{tag}: far field (inferno, centre crop)", fontsize=8)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        "Route (b) sweep — representative phase / far-field pairs "
        "(raw saved frames, Mono12, 0.08 ms; not used for CV/EE)",
        fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig1_sweep_phase_farfield.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def make_wrapped_phase() -> Path:
    """Show the model/hardware divergence the mod-2π wrap fixes at c=4."""
    from ao_shaping.optimizer.wfless.model_in_loop_shaping import _zernike_phase

    raw = _zernike_phase(256, 128, (2, 0), 4.0)
    wrapped = np.mod(raw, 2.0 * np.pi)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    axes[0].imshow(raw, cmap="twilight_shifted", vmin=-2 * np.pi, vmax=2 * np.pi)
    axes[0].set_title(
        f"Old unwrapped model: |peak|={np.abs(raw).max():.2f} rad > 2π",
        fontsize=9,
    )
    axes[1].imshow(wrapped, cmap="twilight", vmin=0.0, vmax=2 * np.pi)
    axes[1].set_title(
        "Wrapped model = SLM create_phase_from_array (mod 2π)", fontsize=9
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Defocus c=+4: wrapping is an identity for |c|<=1 but a real fix here",
        fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig2_wrapped_phase.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def make_sweep_metrics() -> Path:
    """FWHM response per mode and tilt centroid traces, straight from the npz."""
    with np.load(DATA / "sweep_records.npz", allow_pickle=True) as data:
        mode = data["mode"]
        coefficient = data["coefficient"]
        fwhm = data["fwhm_px"]
        cx = data["centroid_x"]
        cy = data["centroid_y"]

    fig, axes = plt.subplots(2, 4, figsize=(12, 5.8))
    for ax, name in zip(axes.flat, MODES):
        sel = mode == name
        ax.plot(coefficient[sel], fwhm[sel], "o-", ms=4)
        ax.set_title(f"{name}: FWHM vs coefficient")
        ax.set_xlabel("c")
        ax.set_ylabel("camera px")
        ax.grid(alpha=0.3)
    ax = axes.flat[6]
    ax.plot(cx[mode == "flat"], cy[mode == "flat"], "o", ms=4)
    ax.set_title("flat centroid (camera px)")
    ax.grid(alpha=0.3)
    ax = axes.flat[7]
    tilt = mode == "tilt"
    ax.scatter(cx[tilt], cy[tilt], s=8)
    ax.set_title("tilt centroids (camera px)")
    ax.grid(alpha=0.3)
    fig.suptitle(
        "Route (b) 55-point sweep — raw npz metrics (flat FWHM 15.5 camera px)",
        fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig3_sweep_metrics.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in (make_phase_and_far_field(), make_wrapped_phase(), make_sweep_metrics()):
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
