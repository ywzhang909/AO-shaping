"""仅离线复核原生帧、零级位置与冻结窗，不移动图案。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.slm import hwverify_halfplane_20261214 as hp
from scripts.slm import pupil_recheck_20261222 as pr

OLD_ZERO = np.array([1234., 1106.])
OLD_BOX = np.array([1654.8, 1107.1])


def check_run(run: Path) -> dict[str, Any]:
    rec = json.loads((run / 'optical_path_record.json').read_text(encoding='utf8'))
    raw = run / 'raw' if (run / 'raw').exists() else run
    frames = {f['label']: f for f in rec['frames']}
    pr.require(len(frames) == len(rec['frames']) and set(frames) == {p.stem for p in raw.glob('*.npy')}, '帧清单异常')
    peaks, positions = {}, {}
    sat = guard = 0
    for label, f in frames.items():
        file = raw / f'{label}.npy'
        a = np.load(file, mmap_mode='r')
        pr.require(a.dtype == np.uint16 and a.shape == (1944, 2592) and file.stat().st_size < 100_000_000, label)
        peak = peaks[label] = int(a.max())
        n = int(hp.S1B._frame_stats(a, hp.FULL_SCALE)['saturated_px'])
        g = int(np.count_nonzero(a >= hp.SAT_LEVEL))
        pr.require((peak, n, g) == (f['peak'], f['saturated_px'], f['sat_px_sat_level']), label)
        sat += n
        guard += g
        if label.startswith(('flat_', 'zero_check_')) or label in ('precheck_0', 'precheck_1', 'precheck_3'):
            positions[label] = list(map(int, np.unravel_index(a.argmax(), a.shape)[::-1]))
    out: dict[str, Any] = dict(count=len(frames), saturated_px=sat, guard_px=guard,
        peak_range=[min(peaks.values()), max(peaks.values())] if peaks else [], flat_peaks_xy=positions,
        verdict=rec['verdict'], events=rec['events'], errors=rec['errors'], fits={})
    steps = rec.get('exposure', {}).get('history', [])
    if steps and 'final_ms' in rec['exposure']:
        names = [f'flat_{len(steps)-1}_{j}' for j in (0, 1)]
        names.extend(k for k in ('precheck_0', 'precheck_1', 'precheck_3') if k in positions)
        pair_xy = np.array([positions[k] for k in names[:2]])
        midpoint = pair_xy.mean(axis=0)
        out['pair_diagnostic_only'] = dict(midpoint=midpoint, span=np.ptp(pair_xy, axis=0),
            delta_from_old=midpoint-OLD_ZERO, offset=OLD_BOX-midpoint,
            candidate=midpoint+(OLD_BOX-OLD_ZERO), peaks=[peaks[k] for k in names[:2]],
            readback_ms=[frames[k]['exposure_ms'] for k in names[:2]])
        if all(pr.OK_LO <= peaks[k] <= pr.OK_HI for k in names):
            xy = np.array([positions[k] for k in names])
            z = np.median(xy, axis=0)
            out['anchor'] = dict(labels=names, peaks=[peaks[k] for k in names], median_xy=z,
                peak_span=np.ptp(xy, axis=0), actual_ms=[frames[k]['exposure_ms'] for k in names],
                drift=z-OLD_ZERO, old_offset=OLD_BOX-z, proposed_box=z+(OLD_BOX-OLD_ZERO))
    for axis, passes in rec.get('passes', {}).items():
        for i, entry in enumerate(passes, start=1):
            stored = entry['frozen']['E64_frozen_window']
            lo, hi, step = hp.SWEEP_X if axis == 'x' else hp.SWEEP_Y
            edges = np.arange(lo, hi + 1e-9, step)
            zero = hp.S1B._peak_xy(np.load(raw / 'precheck_0.npy'))
            fo = hp.S2B1._first_order_peak(np.load(raw / f'ref_{axis}_{i}.npy'), zero[:2])
            energies, sats = [], []
            for j in range(len(edges)):
                k = f'{axis}_{i}_{j:04}'
                energies.append(pr.energy(np.load(raw / f'{k}.npy'), *fo['peak_cam']))
                sats.append({'saturated_px': frames[k]['saturated_px']})
            np.testing.assert_array_equal(energies, stored['E'])
            result = hp.analyze_axis(axis, edges, np.asarray(energies), fo, {'zero_peak_counts': zero[2]}, sats)
            pr.require(result['passes'] == stored['passes'], '冻结门禁不一致')
            for key in ('fit', 'fit_linear'):
                for field in ('R', 'cx'):
                    np.testing.assert_allclose(result[key][field], stored[key][field], rtol=1e-8)
            out['fits'][f'{axis}_{i}'] = result
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(hp._jsonable(check_run(parser.parse_args().run)), ensure_ascii=True, indent=2))
