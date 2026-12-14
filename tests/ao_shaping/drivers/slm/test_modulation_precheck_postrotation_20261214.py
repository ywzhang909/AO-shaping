from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

# 离线测试：不打开任何设备。脚本位于 scripts/slm，按路径加载。
_REPO = Path(__file__).resolve().parents[4]
_SCRIPT = _REPO / 'scripts' / 'slm' / 'modulation_precheck_postrotation_20261214.py'
_spec = importlib.util.spec_from_file_location('mpp_20261214', _SCRIPT)
assert _spec is not None and _spec.loader is not None
mpp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mpp)

H, W = 400, 400
CX, CY = 200, 200
SIGMA = 8.0
_REFS = _REPO / 'data' / 'capture' / 'halfplane_boundary_20261214' / 'references'


def _spot(amp: float = 3000.0) -> np.ndarray:
    # 合成零级光斑：背景 50 + 高斯
    yy, xx = np.mgrid[0:H, 0:W]
    return 50.0 + amp * np.exp(-((xx - CX) ** 2 + (yy - CY) ** 2) / (2 * SIGMA ** 2))


def _half_dark(f0: np.ndarray, depth: float) -> np.ndarray:
    # 在光斑范围内、x>=CX 的一半压暗 depth，模拟半盘调制
    yy, xx = np.mgrid[0:H, 0:W]
    m = ((xx - CX) ** 2 + (yy - CY) ** 2 <= (3 * SIGMA) ** 2) & (xx >= CX)
    f2 = f0.copy()
    f2[m] *= 1.0 - depth
    return f2


def _p(R: float, E: float = 1.0, B: float | None = 1.0, R0: float = 9.0, exp: float = 0.023, sat: int = 0) -> dict:
    # 构造单遍分析结果，用于直接测试 judge 的分支
    return {
        'R0_px': R0,
        'R': {'raw': R, 'bgsub': R, 'n_px': 10},
        'E': E,
        'B': None if B is None else {'raw': B, 'bgsub': B, 'n_px': 10},
        'saturated_px': {'f0': sat, 'f2': sat},
        'exposure_ms': exp,
    }


def test_centroid_and_hwhm_recover_spot():
    f0 = _spot()
    iy, ix = np.unravel_index(int(np.argmax(f0)), f0.shape)
    x0, y0 = mpp.centroid_near(f0, ix, iy, 50, 0.25)
    assert abs(x0 - CX) < 0.5 and abs(y0 - CY) < 0.5
    hw = mpp.radial_hwhm(f0, x0, y0)
    assert abs(hw - 1.17741 * SIGMA) < 1.5


def test_judge_pass():
    res = mpp.judge([_p(0.85), _p(0.86)])
    assert res['verdict'] == 'PASS'
    assert res['R_post'] == pytest.approx(0.855)


def test_judge_needs_decision_on_repeatability():
    assert mpp.judge([_p(0.85), _p(0.70)])['verdict'] == 'needs_decision'


def test_judge_needs_decision_on_r0_pair():
    assert mpp.judge([_p(0.85, R0=9.0), _p(0.85, R0=12.0)])['verdict'] == 'needs_decision'


def test_judge_needs_decision_on_back_ratio():
    assert mpp.judge([_p(0.85, B=1.2), _p(0.86, B=1.0)])['verdict'] == 'needs_decision'


def test_judge_needs_decision_on_energy():
    assert mpp.judge([_p(0.85, E=1.2), _p(0.86)])['verdict'] == 'needs_decision'


def test_judge_needs_decision_on_exposure():
    assert mpp.judge([_p(0.85, exp=0.2), _p(0.86)])['verdict'] == 'needs_decision'


def test_judge_incomplete_without_f3_or_second_pass():
    assert mpp.judge([_p(0.85, B=None)])['verdict'] == 'incomplete'


def test_judge_unconfirmed_at_or_above_gate():
    assert mpp.judge([_p(0.97)])['verdict'] == 'modulation_unconfirmed'
    assert mpp.judge([_p(0.95), _p(0.95)])['verdict'] == 'modulation_unconfirmed'


def test_end_to_end_synthetic_pass():
    f0 = _spot()
    f2 = _half_dark(f0, 0.3)
    p1 = mpp.analyze_pass(f0, f2, f0.copy(), 0.023)
    p2 = mpp.analyze_pass(f0, f2, f0.copy(), 0.023)
    assert 0.05 < p1['R']['raw'] < 0.95
    res = mpp.judge([p1, p2])
    assert res['verdict'] == 'PASS', res


def test_end_to_end_synthetic_unconfirmed():
    f0 = _spot()
    f2 = _half_dark(f0, 0.03)
    p = mpp.analyze_pass(f0, f2, f0.copy(), 0.023)
    assert p['R']['raw'] >= 0.95
    assert mpp.judge([p, p])['verdict'] == 'modulation_unconfirmed'


def test_end_to_end_synthetic_repeatability_fail():
    f0 = _spot()
    p1 = mpp.analyze_pass(f0, _half_dark(f0, 0.3), f0.copy(), 0.023)
    p2 = mpp.analyze_pass(f0, _half_dark(f0, 0.6), f0.copy(), 0.023)
    assert mpp.judge([p1, p2])['verdict'] == 'needs_decision'


@pytest.mark.skipif(not (_REFS / 'precheck_f0.npy').exists(), reason='真实参考帧不存在')
def test_offline_dry_run_on_real_refs_is_unconfirmed():
    res = mpp.offline(_REFS, 0.023)
    assert res['judge']['verdict'] == 'modulation_unconfirmed'
    assert res['judge']['checks']['P5'] is True
