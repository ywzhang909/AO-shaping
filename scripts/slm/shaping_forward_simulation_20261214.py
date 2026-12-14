"""Simulate square/star/triangle shaping by driving ``FrozenDefocusForward.predict``.

This is a *simulation* of the frozen physical forward model, not a bench result.

口径 (identical to the bench capture ``run_20261210T020143Z``, so the two figures
line up panel for panel)
-------------------------------------------------------------------
* Sampling window: ``camera_xy.npy`` (221x221, 2 CCD px per sample) — the same
  frozen grid the model was fitted on.
* Origin: ``flat_pre.npy`` of that run is passed as ``reference_frame``, so the
  model's zero order lands where the bench flat spot landed instead of where the
  bare parameter file would put it.  Without this the target would have to be
  moved to the model's own centroid and the comparison would charge a window
  geometry offset to the shaping result.
* Target: the ``target`` array stored in ``{shape}_seed.npz`` — the exact mask the
  bench capture optimised toward (side 33-41 window px = 80 μm at the capture's
  sampling), not a re-derived shape.
* Pupil gate: the measured illuminated disc, centre (1050, 712.5), R = 262 px.
  On the 240 control grid the disc is 3363 nodes, ~65 nodes across, which bounds
  how much detail the command can carry.

Contract notes
--------------
* The command phase lives on the frozen control grid (``grid_size`` = 240);
  ``*_seed.npz`` ``model_phase`` is on a 384 grid and cannot be fed directly.
* The checkpoint carries ``bias_counts``, so ``predict`` requires ``exposure_ms``.
  It adds ``bias_counts / exposure_ms`` as a flat pedestal; that pedestal is
  removed again below, so its value changes nothing but must be explicit.

Usage: ``.venv/Scripts/python.exe scripts/slm/shaping_forward_simulation_20261214.py``
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (  # noqa: E402,E501
    FrozenDefocusForward, load_frozen_parameters)
from ao_shaping.utils.wavefront.pupil_gate import PupilGate  # noqa: E402

CKPT = ROOT / "data/debug/slm_transfer/20261211_205924/fit/frozen_parameters.json"
BENCH = ROOT / "data/debug/target_phase_bench_capture_20261209"
XY = BENCH / "phases/camera_xy.npy"
FLAT = BENCH / "run_20261210T020143Z/flat_pre.npy"
OUT = ROOT / "docs" / "dev"
SHAPES = ("square", "star", "triangle")
PUPIL_CENTRE, PUPIL_R = (1050.0, 712.5), 262.0
STEPS, LR = 600, 0.08
EXPOSURE_MS = 1.0  # only satisfies the bias_counts contract; pedestal removed below
ROI = 96  # display crop (px) around the target centre


def physical(fwd, gain, bg, bias, phase):
    """predict -> pure physical intensity (>=0), bias/gain/background removed."""
    with torch.no_grad():
        raw = fwd.predict(phase, exposure_ms=EXPOSURE_MS)[0]
    return torch.clamp((raw - bg - bias / EXPOSURE_MS) / gain, min=0.0)


def centroid(img):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    s = max(img.sum(), 1e-12)
    return float((img * xx).sum() / s), float((img * yy).sum() / s)


def metrics(img, tgt):
    m = tgt > 0.5 * tgt.max()
    s = img[m]
    pred = img > 0.5 * img.max()
    inter = np.logical_and(pred, m).sum()
    union = np.logical_or(pred, m).sum()
    return dict(
        pearson=float(np.corrcoef(img.ravel(), tgt.ravel())[0, 1]),
        cv_in_mask=float(s.std() / max(s.mean(), 1e-12)),
        ee_roi=float(s.sum() / max(img.sum(), 1e-12)),
        iou_halfmax=float(inter / max(union, 1)),
        mask_pixels=int(m.sum()),
        pred_pixels=int(pred.sum()),
    )


def fwhm(profile):
    h = profile.max() / 2
    idx = np.where(profile >= h)[0]
    return float(idx[-1] - idx[0] + 1) if len(idx) else 0.0


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    params = load_frozen_parameters(CKPT).effective_parameters()
    xy = np.load(XY)
    flat = np.load(FLAT)
    gate = PupilGate(centre_xy_px=PUPIL_CENTRE, radius_px=PUPIL_R)
    fwd = FrozenDefocusForward(params, xy, device=dev, pupil_gate=gate, amplitude_gate=gate,
                               reference_frame=flat)
    g0, b0 = float(params.gain), float(params.background)
    bias = float(params.bias_counts)
    grid = int(params.grid_size)
    size = int(xy.shape[0])

    zero = torch.zeros((grid, grid), dtype=torch.float32, device=dev)
    ref = physical(fwd, g0, b0, bias, zero).cpu().numpy().astype(np.float64)
    cx, cy = centroid(ref)
    cy_i, cx_i = int(round(cy)), int(round(cx))
    psf = dict(centroid_xy=[round(cx, 2), round(cy, 2)],
               fwhm_x=fwhm(ref[cy_i, :]), fwhm_y=fwhm(ref[:, cx_i]))
    print(f"device={dev} grid={grid} origin={fwd.origin.tolist()} gain={g0:.1f} "
          f"bg={b0:.2f} bias={bias:.3f} zero-order xy=({cx:.2f}, {cy:.2f}) "
          f"PSF FWHM={psf['fwhm_x']}x{psf['fwhm_y']} px", flush=True)

    res = {}
    for shape in SHAPES:
        t0 = time.time()
        npz = np.load(BENCH / "phases" / f"{shape}_seed.npz", allow_pickle=True)
        tgt = np.asarray(npz["target"], dtype=np.float64)
        ty, tx = np.nonzero(tgt > 0.5 * tgt.max())
        tgt_side = int(max(ty.max() - ty.min() + 1, tx.max() - tx.min() + 1))
        tcx, tcy = centroid(tgt)
        half = ROI // 2
        sl = (slice(max(int(tcy) - half, 0), min(int(tcy) + half, size)),
              slice(max(int(tcx) - half, 0), min(int(tcx) + half, size)))
        t = torch.as_tensor(tgt / tgt.sum(), dtype=torch.float32, device=dev)
        gen = torch.Generator().manual_seed(0)
        ph = (1e-2 * torch.randn(grid, grid, generator=gen)).to(dev).requires_grad_(True)
        opt = torch.optim.Adam([ph], lr=LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR / 20)
        for step in range(STEPS):
            opt.zero_grad(set_to_none=True)
            ip = torch.clamp(
                (fwd.predict(ph, exposure_ms=EXPOSURE_MS)[0] - b0 - bias / EXPOSURE_MS) / g0,
                min=0.0)
            p = ip / ip.sum().clamp_min(1e-12)
            loss = ((p - t) ** 2).sum() * 1e4
            loss.backward()
            opt.step()
            sched.step()
            if step % 100 == 0 or step == STEPS - 1:
                print(f"  {shape} step {step:3d} loss={float(loss.detach()):.3e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        img = physical(fwd, g0, b0, bias, ph).cpu().numpy().astype(np.float64)
        m = metrics(img, tgt)
        ph_np = ph.detach().cpu().numpy().astype(np.float64)
        res[shape] = m
        print(f"{shape}: {m}  ({time.time() - t0:.0f}s)", flush=True)

        # Phase display: crop to the modulated pupil disc, wrap to (-pi, pi]
        # (what the panel actually displays) on a cyclic colour map, and mask the
        # piston fill outside the disc.  Display only; values are untouched.
        disc = gate.grid_mask(fwd.panel_x, fwd.panel_y).detach().cpu().numpy().astype(bool)
        nz = np.argwhere(disc)
        (y0, x0), (y1, x1) = nz.min(0), nz.max(0)
        pad = 4
        psl = (slice(max(y0 - pad, 0), min(y1 + pad + 1, grid)),
               slice(max(x0 - pad, 0), min(x1 + pad + 1, grid)))
        ph_c = ph_np[psl]
        vlim = float(np.abs(ph_c).max())
        # display: wrap to (-pi, pi] (what the SLM actually shows) on a cyclic map;
        # outside the modulated disc is masked so the piston fill does not read as data
        disc_c = disc[psl]
        ph_w = np.ma.masked_where(~disc_c, np.angle(np.exp(1j * ph_c)))

        fig, ax = plt.subplots(1, 3, figsize=(13.6, 4.4))
        ax[0].imshow(tgt[sl], cmap="inferno")
        ax[0].contour(tgt[sl], levels=[0.5], colors="cyan", linewidths=0.8)
        ax[0].set_title(f"target (stored in {shape}_seed.npz, bbox {tgt_side} px)",
                        fontsize=10)
        cmap_w = plt.get_cmap("twilight_shifted").copy()
        cmap_w.set_bad("white")
        im1 = ax[1].imshow(ph_w, cmap=cmap_w, vmin=-np.pi, vmax=np.pi,
                           interpolation="nearest")
        ax[1].set_title(f"command phase wrapped to (-π, π], {ph_c.shape[0]}x{ph_c.shape[1]} disc of "
                        f"{grid}x{grid}\nraw std {ph_c.std():.2f} rad, |max| {vlim:.2f} rad", fontsize=9)
        cb = fig.colorbar(im1, ax=ax[1], fraction=0.046, label="rad")
        cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        cb.set_ticklabels(["-π", "-π/2", "0", "π/2", "π"])
        ax[2].imshow(img[sl], cmap="inferno")
        ax[2].contour(tgt[sl], levels=[0.5], colors="cyan", linewidths=0.8)
        ax[2].set_title("FrozenDefocusForward.predict", fontsize=10)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
        fig.suptitle(f"{shape}  Pearson={m['pearson']:.3f}  CV={m['cv_in_mask']:.3f}  "
                     f"EE(ROI)={m['ee_roi']:.3f}  IoU={m['iou_halfmax']:.3f}   "
                     f"(simulation: FrozenDefocusForward, R=262 gate, {ROI}px crop)",
                     fontsize=11, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(OUT / f"shaping_simulation_{shape}_20261214.png", dpi=200)
        plt.close(fig)
        m_phase = dict(std=float(ph_c.std()), min=float(ph_np.min()),
                       max=float(ph_np.max()), disc_nodes=int(disc.sum()))
        res[shape] = {**m, "phase": m_phase}

    payload = dict(
        model="FrozenDefocusForward.predict",
        kind="simulation (model self-consistency), not a bench measurement",
        checkpoint="data/debug/slm_transfer/20261211_205924/fit/frozen_parameters.json",
        reference_frame="data/debug/target_phase_bench_capture_20261209/"
                        "run_20261210T020143Z/flat_pre.npy",
        pupil_gate=dict(centre_px=PUPIL_CENTRE, radius_px=PUPIL_R,
                        disc_nodes=int(disc.sum())),
        window_px=size, grid_size=grid,
        target="target array stored in data/debug/target_phase_bench_capture_20261209/"
               "phases/{shape}_seed.npz",
        optimiser=dict(kind="Adam on the normalised target distribution",
                       steps=STEPS, lr=LR, loss="sum((p - t)^2) * 1e4"),
        exposure_ms=EXPOSURE_MS, zero_order=psf, results=res)
    (OUT / "shaping_simulation_metrics_20261214.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["results"], indent=2))


if __name__ == "__main__":
    main()
