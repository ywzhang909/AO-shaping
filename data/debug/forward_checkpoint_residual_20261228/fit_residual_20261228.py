"""仅在两张十字帧内按留一误差选择离焦、PSF和非相干尖峰。"""
import hashlib
import json
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from ao_shaping.algorithm.signal_processing.forward_residual_layers import ZeroOrderLayer  # noqa: E402
from scripts.slm.forward_model_validation_20261228 import (  # noqa: E402
    DEFAULT_PSF_SIGMA,
    FROZEN_CAPTURE,
    PLATES_DIR,
    _build_forward,
    _diagnostics,
    _predict,
    _sample_window,
    apply_affine,
    fit_affine_nuisance,
    load_checkpoint,
    panel_grid,
)

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / 'forward_checkpoint_20261228/frozen_parameters.json'
FRAMES = [FROZEN_CAPTURE / f'cross_transfer_{i:03d}.npy' for i in (0, 1)]
XY = PLATES_DIR / 'camera_xy.npy'
PHASE = PLATES_DIR / 'cross_transfer_phase_rad.npy'
EXPOSURE = 1.2


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name: str, data: dict) -> Path:
    path = OUT / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    return path


def solve(base: np.ndarray, spot: np.ndarray, frame: np.ndarray) -> tuple[float, float, float]:
    design = np.column_stack((base.ravel(), spot.ravel(), np.ones(base.size)))
    scale, amp, offset = np.linalg.lstsq(design, frame.ravel(), rcond=None)[0]
    if scale <= 0 or amp < 0:
        raise ValueError('非物理的增益或振幅')
    return float(scale), float(amp / scale), float(offset)


def main() -> None:
    torch.set_num_threads(4)
    params, _ = load_checkpoint(OLD)
    xy = np.load(XY)
    grid = panel_grid(np.load(PHASE), params.grid_size)
    frames = [_sample_window(np.load(path), xy) for path in FRAMES]
    mean = np.mean(frames, axis=0)
    trials = []
    best = np.inf
    for focus, sigma in product((0.025, 0.035, 0.045), (DEFAULT_PSF_SIGMA, (6., 6.), (8., 8.), (7., 10.))):
        model = _build_forward('bench_gate_psf', replace(params, defocus_diopter=focus), xy, 'cpu', sigma)
        base = _predict(model, grid, EXPOSURE, 'cpu')
        cal = apply_affine(base, fit_affine_nuisance(base, frames))
        if focus == params.defocus_diopter and sigma == DEFAULT_PSF_SIGMA:
            reference = cal
        for cx, width in product((1272., 1274.), (3.5, 4.5, 5.5)):
            layer = ZeroOrderLayer(1., (cx,1164.), (width,width), EXPOSURE)
            spot = layer.pattern(xy, EXPOSURE)
            folds = []
            for i, train in enumerate(frames):
                scale, amp, offset = solve(base, spot, train)
                pred = scale*(base+amp*spot)+offset
                folds.append(_diagnostics(pred, frames[1-i]))
            score = float(np.mean([fold['relative_l2'] for fold in folds]))
            trials.append(dict(focus=focus, sigma=sigma, cx=cx, width=width, loo_l2=score, folds=folds,
                               without_spot_l2=_diagnostics(cal,mean)['relative_l2']))
            if score < best:
                best = score
                winner = trials[-1]
                scale, amp, offset = solve(base, spot, mean)
                fitted = replace(layer, amplitude_counts=amp)
                raw = base + fitted.pattern(xy, EXPOSURE)
    ckpt = json.loads(OLD.read_text(encoding='utf8'))
    ckpt.update(defocus_diopter=winner['focus'], blaze_sigma_actual_ccd_px=winner['sigma'], zero_order=asdict(fitted))
    path = save('frozen_parameters.json', ckpt)
    nuisance = fit_affine_nuisance(raw, frames)
    prediction = apply_affine(raw, nuisance)
    x,y = xy[...,0],xy[...,1]
    r = np.hypot(x-1274,y-1164)
    zones = {'left':(x<1330)&(abs(y-1106)<150), 'target_box':(abs(x-1654.8)<=300)&(abs(y-1107.1)<=300)}
    diagnostics = {}
    for key, image in [('baseline',reference),('residual',prediction)]:
        err = (image-mean)**2
        diagnostics[key] = dict(frames=[_diagnostics(image,f) for f in frames],
            squared_error_fraction={k:float(err[m].sum()/err.sum()) for k,m in zones.items()})
    save('fit_meta.json',dict(fit_frames=[p.stem for p in FRAMES],device_touched=False,holdout_used_for_selection=False,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [OLD,XY,PHASE,*FRAMES]},
        new_checkpoint_sha256=sha(path),grid_size=params.grid_size,origin_xy=params.origin_xy,
        nuisance=nuisance, winner=winner,diagnostics=diagnostics,
        radial_means=[dict(inner_px=a,outer_px=b,counts=[float(img[(r>=a)&(r<b)].mean()) for img in (mean,reference,prediction)]) for a,b in [(0,4),(4,8),(8,16),(16,32),(32,64)]], trials=trials))


if __name__ == '__main__':
    main()
