"""离线动态整形先导。三因素按光度拟合、累积倾斜、提前停止排列。"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.dynamic_feedback import Tracker, estimate
from ao_shaping.utils.image.offaxis_roi import FULL_SCALE, TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration
from scripts.slm import dynamic_feedback_physics as p

OUT = p.ROOT / 'data/debug/dynamic_feedback_factorial_20261231'
ARMS = ('open', 'fixed', *(''.join(bits) for bits in product('01', repeat=3)))
FACTORS = ('photometry', 'inherit', 'adaptive')


@dataclass(frozen=True)
class Scenario:
    name: str
    drift: float
    varying: bool = False
    delayed: bool = False
    aberration: tuple[float, ...] = ()
    switch: bool = False


CASES = (
    Scenario('baseline', 0), Scenario('static5', 5), Scenario('static9', 9), Scenario('stress14', 14),
    Scenario('light', 5, varying=True), Scenario('delay', 5, varying=True, delayed=True),
    Scenario('mismatch', 5, varying=True, aberration=(0.65, -0.3, 0.2, 0.15, -0.1)),
    Scenario('switch', 5, switch=True),
)


def _spec(shape: str) -> TargetSpec:
    w, h = (42., 42.) if shape == 'ring' else p.SHAPE_HALF_PX[shape]
    return TargetSpec(shape=shape, half_w_px=w, half_h_px=h)


def _run(cal: Stage1Calibration, case: Scenario, shape: str, seed: int, arm: str,
         device: str, preview: Path | None = None) -> dict[str, Any]:
    drift = np.array(p.DRIFT_DIRECTION) * case.drift
    bench = p.DriftBench(cal, drift_px=tuple(drift), seed=seed, device=device)
    sh = bench._shaper
    if case.aberration:
        coeff = torch.tensor(case.aberration, device=sh.device, dtype=torch.float32)
        bench._drift_tilt += torch.tensordot(coeff, sh._zernike_basis_t, dims=1)
    photo, inherit, adaptive = (bit == '1' for bit in arm) if arm in ARMS[2:] else (True, False, False)
    tracker = Tracker()
    tilt = np.zeros(2)
    zeros = torch.zeros_like(sh.mask_t)
    rng = np.random.default_rng(seed + 1)
    records = []
    pending = None
    frozen = False
    updates = 0
    frames = []
    start = time.perf_counter()
    # 切换前两帧用于准备光路状态。新目标单独获得五帧预算。
    for i in range(-2 if case.switch else 0, 5 + int(case.delayed)):
        if i == 0 or i == -2:
            spec = _spec('square' if i < 0 else shape)
            ctx = sh.prepare_target_context(spec, *cal.roi_size[::-1])
            eff = ctx.target_t.clone()
            phase = sh.smooth_quadratic_init(spec)
            if not inherit:
                tilt.fill(0)
        if not frozen and i <= 4 and (i in (-2, 0) or arm != 'open'):
            phase, _ = sh.optimize_phase(eff, ctx.core_f_t, phase,
                steps=p.SOLVE_STEPS if i in (-2, 0) else p.REFINE_STEPS, lr=p.LR,
                min_lr_ratio=p.MIN_LR_RATIO, beta1=p.ADAM_BETA1, beta2=p.ADAM_BETA2,
                core_128_cached=(ctx.core_128_f_t, ctx.core_128_count_t))
        push = phase + sh.shift_phase_analytically(zeros, tuple(tilt))
        gray, _ = sh.compose_panel_gray(push)
        cmd = (np.array(gray, dtype=np.uint16, copy=True), tilt.copy())
        displayed, actual = pending if case.delayed and pending is not None else cmd
        pending = cmd
        frame = bench.push_and_grab(displayed, settle_s=0., discard_frames=0, n_avg=1)
        j = min(max(i, 0), 4)
        if case.varying:
            gain = (1., .9, 1.1, .9, 1.1)[j]
            offset = (0., 90., -80., 100., -110.)[j]
            noise = rng.normal(0., (0., 2., 2., 3., 3.)[j], frame.shape)
            signal = (frame.astype(float) - 15.) * gain + 15. + offset + noise
            frame = np.clip(np.rint(signal), 0, FULL_SCALE).astype(np.uint16)
        if preview is not None:
            frames.append(frame)
        metrics, excess, _ = sh.evaluate_roi_gpu(frame, ctx, need_preview=False)
        # 仿真台架的标称灰度标定。两组均不能用实测帧的极值做归一化。
        pred = p._predict_roi(sh, phase, frame.shape)
        pred *= 2400. * (bench.exposure_ms / 3.2) / max(pred.max(), 1e-12)
        motion = estimate(pred + 15., frame, photometry=photo)
        aligned, _, _ = sh.evaluate_roi_gpu(p._align_frame_px(frame, motion.dx, motion.dy), ctx, need_preview=False)
        passed = bool(metrics.passes_gate())
        rec = dict(round=i, target=spec.shape, metrics=asdict(metrics), aligned=asdict(aligned),
                   passed=passed, aligned_passed=bool(aligned.passes_gate()), motion=p._round_motion(motion),
                   sigma=motion.sigma_px if math.isfinite(motion.sigma_px) else None,
                   residual=float(np.linalg.norm(drift + actual)), tilt=actual.tolist(),
                   elapsed_ms=1000*(time.perf_counter()-start), updates=updates, frozen=frozen)
        records.append(rec)
        if frozen or i >= 4 or arm == 'open':
            continue
        if arm != 'fixed':
            action = tracker.update(motion, passed, adaptive=adaptive and i >= 0, switched=case.switch and i == 0)
            rec['decision'] = action.kind
            if action.stop:
                frozen = True
                continue
            if action.kind != 'hold':
                step = np.array([action.dx, action.dy])
                tilt = tilt + step if inherit else step
        if i != -1:
            eff = sh.update_effective_target_citl_gpu(eff, ctx, excess, gain=p.CITL_GAIN, smooth_sigma=p.CITL_SMOOTH_SIGMA)
            if i >= 0:
                updates += 1
    if preview is not None:
        np.save(preview, np.stack(frames))
    final = records[-1]
    return dict(scenario=case.name, shape=shape, seed=seed, arm=arm, records=records,
                passed=final['passed'], aligned_passed=final['aligned_passed'], residual=final['residual'],
                pearson=final['metrics']['target_pearson_roi'], feedback=updates,
                first_pass=next((r['round'] for r in records if r['round'] >= 0 and r['passed']), None),
                elapsed_ms=final['elapsed_ms'])


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """平衡设计下，正负编码乘积两组的均值差包含主效应、二阶及三阶交互。"""
    summary = {}
    for case in sorted({r['scenario'] for r in rows}):
        group = [r for r in rows if r['scenario'] == case]
        cells = {a: [r for r in group if r['arm'] == a] for a in ARMS}
        measures = ('passed', 'aligned_passed', 'feedback', 'residual', 'pearson', 'elapsed_ms')
        averages = {a: {k: mean(float(r[k]) for r in cell) for k in measures} for a, cell in cells.items()}
        effects = {}
        for size in (1, 2, 3):
            for indices in combinations(range(3), size):
                signs = {a: math.prod(2*int(a[i])-1 for i in indices) for a in ARMS[2:]}
                effects['*'.join(FACTORS[i] for i in indices)] = {
                    k: sum(s*averages[a][k] for a,s in signs.items()) / 4 for k in measures}
        summary[case] = dict(n=len(group), means=averages, effects=effects)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cal = Stage1Calibration.from_record_file(p.DEFAULT_CALIBRATION)
    rows = []
    for case in CASES:
        shapes = ('ring',) if case.switch else ('square', 'circle', 'cross')
        for shape, seed, arm in product(shapes, (20261230, 20261231), ARMS):
            preview = None
            if case.name == 'static9' and shape == 'cross' and seed == 20261230 and arm in ('fixed', '111'):
                preview = args.out / f'{arm}.npy'
            rows.append(_run(cal, case, shape, seed, arm, args.device, preview))
        data = dict(calibration=str(p.DEFAULT_CALIBRATION), device=args.device, scenarios=[asdict(c) for c in CASES],
                    tracker=asdict(Tracker()), runs=rows, summary=summarize(rows))
        (args.out / 'factorial.json').write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf8')
        print(case.name, len(rows), flush=True)


if __name__ == '__main__':
    main()
