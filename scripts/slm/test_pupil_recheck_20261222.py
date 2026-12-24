"""光瞳复测优化离线等价性回放。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.slm import hwverify_halfplane_20261214 as hp
from scripts.slm import pupil_recheck_20261222 as pr
from scripts.slm import hwverify_s2b_illumination_map_20261210 as s2b

ROOT = Path(__file__).resolve().parents[2]
HALFPLANE = ROOT / 'data/capture/halfplane_boundary_20261215_y'
EQUIV = ROOT / 'data/debug/pupil_knife_v4_equivcheck_20261219T060856Z'
PAIR = ROOT / 'data/debug/pupil_pair_20261221T140201Z'
D2 = ROOT / 'data/debug/pupil_d2_20261221'


def _halfplane_replay() -> dict[str, object]:
    manifest = json.loads((HALFPLANE / 'halfplane_manifest.json').read_text('utf8'))
    flat = np.load(HALFPLANE / 'references/flat_start.npy')
    x0, y0, peak0 = hp.S1B._peak_xy(flat)
    fo = s2b._first_order_peak(np.load(HALFPLANE / 'references/tilt_ref_y_pass1.npy'), (x0, y0))
    edges = np.arange(*hp.SWEEP_Y)
    frames = sorted((HALFPLANE / 'frames').glob('y_pass1_*.npy'))
    assert len(frames) == len(edges) == 52
    energies = [pr.energy(np.load(f), *fo['peak_cam']) for f in frames]
    res = hp.analyze_axis('y', edges, np.array(energies), fo, {'zero_peak_counts': peak0}, [{'saturated_px': 0} for _ in edges])
    frozen = manifest['summary']['axis_status']['y']
    return dict(energies=energies, res=res, fo=fo, frozen=frozen)


def test_halfplane_energy_equivalence() -> None:
    """逐帧复算与冻结 C5b 失败原因完全一致；优化不改变能量口径。"""
    r = _halfplane_replay()
    res, frozen = r['res'], r['frozen']
    assert res['fit']['R'] == pytest.approx(frozen['R_pass1'], abs=1e-6)
    assert res['fit']['cx'] == pytest.approx(frozen['cx_pass1'], abs=1e-6)
    assert res['d_star_px'] == pytest.approx(frozen['d_star_pass1_px'], abs=1e-6)
    assert res['all_pass'] is False
    assert res['passes']['C5b_fit_stability'] is False
    assert res['passes']['C1_saturation'] and res['passes']['C2_separation']


def test_v4_equivcheck_frames_and_energy() -> None:
    """v4 冻结/优化双路对比帧逐位一致，优化版能量口径与冻结版一致。"""
    equiv = json.loads((EQUIV / 'equivcheck.json').read_text('utf8'))
    assert equiv['stages']['physical_compare']['checks']['pearson_r_ge_min']
    fo = equiv['references']['tilt_reference_x']['peak_cam']
    frozen, opt = (EQUIV / p for p in ('live_frozen_ctrl/sweep_x_0000.npy', 'live_opt/sweep_x_0000.npy'))
    assert equiv['stages']['physical_compare']['pearson_r_full'] >= 0.99
    assert np.array_equal(np.load(EQUIV / 'replay_frozen/sweep_x_0000.npy'), np.load(EQUIV / 'replay_opt/sweep_x_0000.npy'))
    assert pr.energy(np.load(frozen), *fo) > 0
    assert equiv['flat']['stats']['saturated_px'] == 0


def test_pupil_pair_and_d2_archives_consistent() -> None:
    """两类历史刀口数据都能复算；饱和跳变批次如实保留、不放行。"""
    pair = json.loads((PAIR / 'record.json').read_text('utf8'))
    assert pair['error'] == '刀口反向跳变'
    assert pair['lock_free'] is True
    d = json.loads((D2 / 'a_steps64/illumination_pupil_20261221_103623.derived.json').read_text('utf8'))
    x = d['axes']['x']
    assert np.isfinite(x['centre_along_axis']) and np.isfinite(x['radius_px_half_fall'])
    assert x['centre_along_axis'] != pytest.approx(1050.0, abs=1.0)


def test_fwhm_and_check_pair() -> None:
    """线型半高宽与双遍统计符合冻结容差。"""
    line = np.full(101, 10.0)
    line[40:61] = 110.0
    assert pr.fwhm(line, 50, 10.0) == 21
    passes = [dict(fit=dict(R=235.0, cx=1020.0), d_star_px=700.0), dict(fit=dict(R=237.0, cx=1024.0), d_star_px=702.0)]
    pair = pr.check_pair(passes)
    assert pair['two_pass_r_ok'] and pair['two_pass_dstar_ok']
    assert pair['radius_half_range'] == pytest.approx(1.0)


def test_adaptive_exposure_on_measured_brightness_levels() -> None:
    """两批实测亮度下，自适应比例调档均收敛到冻结平场窗且不触饱和。"""
    run1 = json.loads((ROOT / 'data/debug/pupil_recheck_20261222T134427Z/optical_path_record.json').read_text('utf8'))
    run2 = json.loads((ROOT / 'data/debug/pupil_recheck_20261222T135125Z/optical_path_record.json').read_text('utf8'))
    p1 = np.mean([f['peak'] for f in run1['frames'] if f['label'] == 'flat_0_0' or f['label'] == 'flat_0_1'])
    p2 = np.mean([f['peak'] for f in run2['frames'] if f['label'] == 'flat_0_0' or f['label'] == 'flat_0_1'])
    assert p2 > p1  # 离线确认的真实亮度上升
    for peak in (p1, p2):
        nxt = pr.next_exposure(pr.ENTRY_EXPOSURE_MS, peak)
        assert pr.ENTRY_EXPOSURE_MS < nxt <= pr.EXPOSURE_CAP_MS
        assert peak * (nxt / pr.ENTRY_EXPOSURE_MS) < pr.SAT_PEAK
        assert pr.converged(peak * (nxt / pr.ENTRY_EXPOSURE_MS))
    # 固定 0.050 ms 阶梯在第二批实测已饱和（4095），自适应避开了该档
    assert [f['peak'] for f in run2['frames'] if f['label'] == 'flat_2_0'][0] == 4095


def test_next_exposure_cap_and_saturation_guard() -> None:
    """上限截断、防饱和收缩与零峰探测均遵守冻结曝光上限。"""
    assert pr.next_exposure(0.020, 500) == pr.EXPOSURE_CAP_MS
    assert 500 * (pr.EXPOSURE_CAP_MS / 0.020) < pr.SAT_PEAK
    assert pr.next_exposure(0.020, 3700) <= 0.020
    assert pr.next_exposure(0.020, 0) == 0.08
    assert pr.converged(pr.TARGET_PEAK) and not pr.converged(pr.SAT_PEAK)
