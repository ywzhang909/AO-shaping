from __future__ import annotations

import math

import numpy as np

from ao_shaping.gui.mosquito_tracker.association import (
    INVALID_COST,
    AssociationConfig,
    KalmanXY,
    TrackState,
    associate,
    detect_merges,
    estimate_global_translation,
    solve_assignment,
)
from ao_shaping.gui.mosquito_tracker.spot_detector import Spot


def _spot(x: float, y: float, area: float = 16.0, peak: float = 200.0) -> Spot:
    return Spot(x=x, y=y, area=area, peak=peak)


def test_kalman_constant_velocity_prediction() -> None:
    kf = KalmanXY(
        0.0,
        0.0,
        dt=1.0,
        accel_noise=0.05,
        measurement_noise=1.0,
        init_velocity_var=25.0,
    )
    for step in range(1, 16):
        kf.predict()
        kf.update(2.0 * step, 0.5 * step)
    last_x = 2.0 * 15
    kf.predict()
    pred_x, pred_y = kf.predicted_xy
    truth_x, truth_y = 2.0 * 16, 0.5 * 16
    assert abs(pred_x - truth_x) < abs(last_x - truth_x)
    assert abs(pred_y - truth_y) < abs(0.5 * 15 - truth_y)
    assert abs(pred_x - truth_x) < 2.0
    assert kf.state[2] > 1.0

    before = kf.state.copy()
    kf.shift(-3.0, 4.0)
    assert math.isclose(kf.state[0], before[0] - 3.0)
    assert math.isclose(kf.state[1], before[1] + 4.0)
    assert np.allclose(kf.state[2:], before[2:])


def test_hungarian_optimum_and_numpy_fallback() -> None:
    assert AssociationConfig().gate_chi2 == 13.816
    cost = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
    rows, cols = solve_assignment(cost, use_scipy=False)
    assert list(zip(rows, cols, strict=True)) == [(0, 1), (1, 0), (2, 2)]
    assert math.isclose(float(cost[rows, cols].sum()), 5.0)

    rows_s, cols_s = solve_assignment(cost, use_scipy=False)
    assert rows_s.tolist() == rows.tolist()
    assert cols_s.tolist() == cols.tolist()

    rect = np.array([[5.0, 1.0, 4.0], [2.0, 3.0, 0.0]])
    for use_scipy in (True, False):
        r, c = solve_assignment(rect, use_scipy=use_scipy)
        assert list(zip(r, c, strict=True)) == [(0, 1), (1, 2)]

    invalid = np.full((2, 2), INVALID_COST, dtype=float)
    invalid[0, 1] = 2.0
    invalid[1, 0] = 3.0
    r, c = solve_assignment(invalid, use_scipy=False)
    assert list(zip(r, c, strict=True)) == [(0, 1), (1, 0)]

    empty_r, empty_c = solve_assignment(np.empty((0, 3)))
    assert len(empty_r) == 0 and len(empty_c) == 0


def test_association_hard_gates() -> None:
    def track(tid: int, x: float, y: float, confirmed: bool = True) -> TrackState:
        kf = KalmanXY(
            x,
            y,
            dt=1.0,
            accel_noise=0.01,
            measurement_noise=1.0,
            init_velocity_var=4.0,
        )
        return TrackState(track_id=tid, kf=kf, confirmed=confirmed, area_ema=50.0)

    tr = track(1, 10.0, 10.0)
    mah_cfg = AssociationConfig(use_mahalanobis=True, gate_chi2=13.816)
    # 新息协方差 [[2,0],[0,2]]，偏移 6px 的马氏平方 18 > 13.816 应拒绝
    assert associate([tr], [_spot(16.0, 10.0)], mah_cfg) == []
    # 偏移 sqrt(2)*2=2.83px，马氏平方 4 <= 13.816 通过
    assert associate([tr], [_spot(12.0, 10.0)], mah_cfg) == [(0, 0)]

    euc_cfg = AssociationConfig(use_mahalanobis=False, gate_distance=5.0)
    assert associate([tr], [_spot(16.0, 10.0)], euc_cfg) == []
    assert associate([tr], [_spot(13.0, 10.0)], euc_cfg) == [(0, 0)]


def test_association_global_optimum_and_confirmed_priority() -> None:
    def track(tid: int, x: float, y: float, confirmed: bool = True) -> TrackState:
        kf = KalmanXY(
            x,
            y,
            dt=1.0,
            accel_noise=0.01,
            measurement_noise=1.0,
            init_velocity_var=4.0,
        )
        return TrackState(track_id=tid, kf=kf, confirmed=confirmed, area_ema=50.0)

    cfg = AssociationConfig(use_mahalanobis=False, gate_distance=10.0)
    tracks = [track(1, 0.0, 0.0), track(2, 2.0, 0.0)]
    dets = [_spot(1.9, 0.0), _spot(2.5, 0.0)]
    pairs = associate(tracks, dets, cfg)
    assert pairs == [(0, 0), (1, 1)]

    prio_cfg = AssociationConfig(
        use_mahalanobis=False,
        gate_distance=50.0,
        prioritize_confirmed=True,
    )
    priority_tracks = [
        track(1, 40.0, 40.0, confirmed=True),
        track(2, 10.0, 10.0, confirmed=False),
    ]
    det = _spot(10.0, 10.0)
    assert associate(priority_tracks, [det], prio_cfg) == [(0, 0)]
    plain_cfg = AssociationConfig(
        use_mahalanobis=False,
        gate_distance=50.0,
        prioritize_confirmed=False,
    )
    assert associate(priority_tracks, [det], plain_cfg) == [(1, 0)]


def test_merge_detection_area_ratio_and_frozen_tracks() -> None:
    def track(tid: int, x: float, y: float, area_ema: float = 100.0, confirmed: bool = True) -> TrackState:
        kf = KalmanXY(
            x,
            y,
            dt=1.0,
            accel_noise=0.01,
            measurement_noise=1.0,
            init_velocity_var=4.0,
        )
        return TrackState(
            track_id=tid, kf=kf, confirmed=confirmed, area_ema=area_ema
        )

    cfg = AssociationConfig(merge_area_ratio=1.7)
    tracks = [track(1, 50.0, 50.0), track(2, 60.0, 50.0)]
    decision = detect_merges(tracks, [_spot(55.0, 50.0, area=300.0)], cfg)
    assert decision.merged_detections == {0}
    assert decision.frozen_tracks == {0, 1}
    assert decision.tracks_to_freeze == {0, 1}

    below_ratio = detect_merges(tracks, [_spot(55.0, 50.0, area=150.0)], cfg)
    assert below_ratio.merged_detections == set()
    assert below_ratio.frozen_tracks == set()

    far = detect_merges(tracks, [_spot(110.0, 50.0, area=300.0)], cfg)
    assert far.merged_detections == set()

    one_confirmed = [
        track(1, 50.0, 50.0),
        track(2, 60.0, 50.0, confirmed=False),
    ]
    unconfirmed = detect_merges(one_confirmed, [_spot(55.0, 50.0, area=300.0)], cfg)
    assert unconfirmed.merged_detections == set()


def test_phase_correlation_translation_and_gates() -> None:
    rng = np.random.default_rng(20261219)
    base = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    curr = np.zeros_like(base)
    curr[7:, 5:] = base[:-7, :-5]
    curr[:7, :] = 30
    curr[:, :5] = 30
    dx, dy = estimate_global_translation(base, curr, min_response=0.05, max_shift=80.0)
    assert abs(dx - 5.0) < 0.6
    assert abs(dy - 7.0) < 0.6

    bx, by = estimate_global_translation(curr, base, min_response=0.05, max_shift=80.0)
    assert abs(bx + 5.0) < 0.6
    assert abs(by + 7.0) < 0.6

    # 响应低于门限时归零（同对帧的响应约 0.89）
    assert estimate_global_translation(
        base, curr, min_response=0.95, max_shift=80.0
    ) == (0.0, 0.0)
    flat = np.full((64, 64), 80, np.uint8)
    fx, fy = estimate_global_translation(flat, flat, min_response=0.05)
    assert abs(fx) < 1e-3 and abs(fy) < 1e-3
    # 尺寸不一致或过小
    assert estimate_global_translation(flat, flat[:32, :32]) == (0.0, 0.0)
    assert estimate_global_translation(flat[:4, :4], flat[:4, :4]) == (0.0, 0.0)

    # 单轴超过 max_shift 上限时归零
    big = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
    shifted = np.full_like(big, 128)
    shifted[:, 90:] = big[:, :-90]
    capped = estimate_global_translation(big, shifted, min_response=0.05, max_shift=80.0)
    assert capped == (0.0, 0.0)
    allowed = estimate_global_translation(
        big, shifted, min_response=0.05, max_shift=100.0
    )
    assert abs(allowed[0] - 90.0) < 1.0
