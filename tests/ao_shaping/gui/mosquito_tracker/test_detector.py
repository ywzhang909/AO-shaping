"""合成数据锁定蚊虫检测/跟踪口径（离线，不开相机、不依赖 Qt）。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.detector import (
    BackgroundAccumulator,
    Detection,
    DetectionConfig,
    DetectorPipeline,
    Observation,
    Tracker,
    build_background,
    detect,
    median_uint8,
    select_nearest,
    with_bg_frames,
)

SHAPE = (96, 120)


def _noise_frames(count: int = 5, shape: tuple[int, int] = SHAPE, value: int = 0) -> list[np.ndarray]:
    return [np.full(shape, value, np.uint8) for _ in range(count)]


def _frame(blobs: list[tuple[int, int, int]], shape: tuple[int, int] = SHAPE, base: int = 0) -> np.ndarray:
    image = np.full(shape, base, dtype=np.uint8)
    for x0, y0, value in blobs:
        image[y0 : y0 + 3, x0 : x0 + 3] = value
    return image


def _pipeline(bg: list[np.ndarray] | None = None, **kwargs: object) -> DetectorPipeline:
    cfg = with_bg_frames(DetectionConfig(), 5)
    if kwargs:
        cfg = DetectionConfig(**{**cfg.__dict__, **kwargs})
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(bg if bg is not None else _noise_frames())
    return pipeline


def test_detect_finds_small_blob_with_weighted_centroid() -> None:
    bg = build_background(_noise_frames(), with_bg_frames(DetectionConfig(), 5))
    frame = _frame([(60, 40, 40)])
    found = detect(frame, bg, with_bg_frames(DetectionConfig(), 5))
    assert len(found) == 1
    det = found[0]
    assert det.area == 9
    assert 59.5 <= det.cx <= 61.5 and 39.5 <= det.cy <= 41.5
    assert det.bbox_w == 3 and det.bbox_h == 3
    assert det.score >= 0.20


def test_background_requires_min_frames() -> None:
    cfg = with_bg_frames(DetectionConfig(), 5)
    with pytest.raises(ValueError, match="预卷帧不足"):
        build_background(_noise_frames(count=3), cfg)


def test_raw_floor_and_gamma_double_threshold() -> None:
    cfg = with_bg_frames(DetectionConfig(), 5)
    # 绝对残差 D=3 < raw_floor=4：即使归一化后超过 G 门限也不应检出。
    faint = _frame([(30, 30, 3)])
    bg = build_background(_noise_frames(), cfg)
    assert detect(faint, bg, cfg) == []


def test_bright_background_region_is_rejected() -> None:
    cfg = with_bg_frames(DetectionConfig(), 5)
    bright_bg = np.zeros(SHAPE, np.uint8)
    bright_bg[10:30, 10:30] = 250
    bg = build_background([bright_bg.copy() for _ in range(5)], cfg)
    frame = _frame([(20, 20, 255), (80, 70, 40)])
    found = detect(frame, bg, cfg)
    assert [det for det in found if 10 <= det.cx <= 30] == []
    assert len(found) == 1
    assert 79 <= found[0].cx <= 82


def test_oversized_component_is_rejected() -> None:
    cfg = with_bg_frames(DetectionConfig(), 5)
    bg = build_background(_noise_frames(), cfg)
    frame = np.zeros(SHAPE, np.uint8)
    frame[50, 10:90] = 60  # 宽 80 > max_dim=64
    frame[20:23, 20:23] = 40
    found = detect(frame, bg, cfg)
    assert len(found) == 1
    assert 19 <= found[0].cx <= 22


def test_two_adjacent_frames_confirm_but_single_flash_does_not() -> None:
    pipeline = _pipeline()
    first = pipeline.analyze(_frame([(50, 50, 40)]), 1)
    assert first.confirmed == () and first.target is None

    second = pipeline.analyze(_frame([(52, 50, 40)]), 2)
    # 确认帧按权威口径同时发出种子观测(帧1)与本帧观测(帧2) → confirmed 计数为 2。
    assert sorted(o.frame_index for o in second.confirmed) == [1, 2]
    assert len(second.current_confirmations) == 1
    assert second.current_confirmations[0].frame_index == 2
    assert second.target is not None
    assert second.target.track_id == 1
    assert second.target.frame_index == 2
    assert 51 <= second.target.cx <= 53

    # 孤立闪点：第 4 帧的检测在第 5 帧消失，不可能成为轨迹。
    flash = pipeline.analyze(_frame([(20, 70, 60)]), 4)
    assert flash.target is None and flash.confirmed == ()
    quiet = pipeline.analyze(_frame([]), 5)
    assert quiet.confirmed == () and quiet.target is None

    late = pipeline.analyze(_frame([(20, 70, 60)]), 6)
    assert late.confirmed == () and late.target is None


def test_confirmation_requires_adjacent_frame_numbers_even_if_nearby() -> None:
    tracker = Tracker(with_bg_frames(DetectionConfig(), 5))
    tracker.step(10, [Detection(30.0, 30.0, 29, 29, 3, 3, 9, 0.5)])
    observations = tracker.step(12, [Detection(31.0, 30.0, 30, 29, 3, 3, 9, 0.5)])
    assert observations == []


def test_nearest_of_multiple_confirmed_targets_and_delta() -> None:
    pipeline = _pipeline()
    frame_a = _frame([(40, 45, 40), (80, 80, 40)])
    frame_b = _frame([(41, 45, 40), (81, 80, 40)])
    pipeline.analyze(frame_a, 1)
    analysis = pipeline.analyze(frame_b, 2)
    # 两条轨迹在帧2同时确认：每条发出种子(帧1)+本帧(帧2) → 共 4 条。
    assert len(analysis.confirmed) == 4
    assert len(analysis.current_confirmations) == 2
    assert sorted(o.track_id for o in analysis.current_confirmations) == [1, 2]
    center = analysis.center
    assert center == (59.5, 47.5)
    nearest = select_nearest(analysis.current_confirmations, center)
    assert nearest is not None
    # (41,46) 比 (81,81) 更靠近中心。
    assert nearest.cx < 60
    assert analysis.target is not None and analysis.target.track_id == nearest.track_id
    dx, dy = analysis.delta
    assert pytest.approx(dx, abs=1e-6) == analysis.target.cx - center[0]
    assert pytest.approx(dy, abs=1e-6) == analysis.target.cy - center[1]


def test_no_detection_clears_target_and_never_emits_prediction() -> None:
    pipeline = _pipeline()
    pipeline.analyze(_frame([(50, 50, 40)]), 1)
    confirmed = pipeline.analyze(_frame([(51, 50, 40)]), 2)
    assert confirmed.target is not None
    for index in range(3, 6):
        analysis = pipeline.analyze(_frame([]), index)
        assert analysis.target is None
        assert analysis.delta is None
        assert analysis.confirmed == ()


def test_exposure_jump_invalidates_frame_without_resetting_background() -> None:
    pipeline = _pipeline()
    bg_before = pipeline.background.image.copy()
    normal = pipeline.analyze(_frame([(40, 40, 40)]), 1)
    assert normal.valid
    jumped = pipeline.analyze(_frame([], base=50), 2)
    assert not jumped.valid
    assert "曝光突变" in jumped.invalid_reason
    assert jumped.detections == () and jumped.target is None
    assert np.array_equal(pipeline.background.image, bg_before)
    # 曝光恢复后依然可以检测；无效帧本身不产生确认。
    recovered = pipeline.analyze(_frame([(40, 40, 40)]), 3)
    assert recovered.valid
    assert recovered.target is None  # 第 2 帧无效，第 3 帧只能作为 tentative 种子


def test_frozen_background_is_not_absorbed_by_moving_target() -> None:
    pipeline = _pipeline()
    bg_before = pipeline.background.image.copy()
    detections_per_frame = []
    for index in range(1, 25):
        analysis = pipeline.analyze(_frame([(10 + index * 3, 40, 40)]), index)
        detections_per_frame.append(len(analysis.detections))
    assert all(count >= 1 for count in detections_per_frame)
    assert np.array_equal(pipeline.background.image, bg_before)
    assert pipeline.background.n_frames == 5


def test_velocity_gate_rejects_far_jump_but_keeps_near_step() -> None:
    pipeline = _pipeline()
    pipeline.analyze(_frame([(40, 40, 40)]), 1)
    pipeline.analyze(_frame([(42, 40, 40)]), 2)
    # 已确认轨迹速度约 2 px/帧；跳 20 px 超出 gate。
    far = pipeline.analyze(_frame([(62, 40, 40)]), 3)
    assert far.confirmed == () and far.target is None
    near = pipeline.analyze(_frame([(44, 40, 40)]), 4)
    assert near.target is not None


def test_select_nearest_empty() -> None:
    assert select_nearest([], (0.0, 0.0)) is None
    one = Observation(1, 1, 5.0, 5.0, 4, 4, 1, 1, 0.5, 0.5)
    assert select_nearest([one], (0.0, 0.0)) is one


def test_track_priority_over_closer_tentative() -> None:
    """已确认轨迹优先于更近的 tentative（对齐权威 detection.py:758-760）。

    几何（全部 cy=10，blob 间留有间隔避免合并）：f2 确认 track1@cx=10（静止）；
    f3 track1 保持 cx=10 且出现 tentative@cx=17；f4 仅 (15,10) 一个检测。
    tentative 距 (15,10) 为 2 px，track1 预测（cx=10）距 5 px，二者都在各自门限内。
    若按距离优先会把检测判给 tentative 并误发 track2；正确行为是 track1 延续、
    active 不增、目标仍是 track_id=1。
    """
    pipeline = _pipeline()
    pipeline.analyze(_frame([(9, 9, 40)]), 1)  # 种子 cx=10
    confirmed = pipeline.analyze(_frame([(9, 9, 40)]), 2)  # track1 cx=10（确认）
    assert confirmed.target is not None and confirmed.target.track_id == 1
    assert confirmed.target.cx == 10

    third = pipeline.analyze(_frame([(9, 9, 40), (16, 9, 40)]), 3)  # track1 cx=10 + tentative cx=17
    assert third.target is not None and third.target.track_id == 1
    assert third.target.cx == 10

    decision = pipeline.analyze(_frame([(14, 9, 40)]), 4)  # 仅 (15,10)
    assert decision.target is not None
    assert decision.target.track_id == 1  # 老轨迹胜出，不误发 track2
    assert 14 <= decision.target.cx <= 16
    assert len(decision.confirmed) == 1
    assert decision.delta is not None


def test_confirmation_counts_seed_but_render_filter_excludes_it() -> None:
    """确认帧按权威口径写入 seed + current，但当帧渲染只含 current。

    权威 detection.py:797-813 在确认时把种子观测（tentative 帧 ``first_frame``）与本帧观测
    一起写入 emitted（供离线导出/计数）；本仓库 ``_confirm`` 现已对齐该口径，因此
    ``FrameAnalysis.confirmed`` 计数含 seed。但渲染/录像画框用 ``current_confirmations``
    （``frame_index == 当前绝对帧号``），绝不把上一帧的种子框画到当帧；右侧 target/Δ
    也只取本帧确认。此测试同时锁定「计数含 seed」与「当帧渲染不含 seed」。
    """
    pipeline = _pipeline()
    seed_frame = pipeline.analyze(_frame([(50, 50, 40)]), 100)   # tentative（未确认）
    assert seed_frame.confirmed == () and seed_frame.target is None

    confirm_frame = pipeline.analyze(_frame([(52, 50, 40)]), 101)  # 紧邻下一帧 → 确认
    # 计数含 seed：种子(帧100) + 本帧(帧101)。
    assert len(confirm_frame.confirmed) == 2
    assert sorted(o.frame_index for o in confirm_frame.confirmed) == [100, 101]
    assert {o.track_id for o in confirm_frame.confirmed} == {1}
    # 当帧渲染/录像不含 seed：只保留 frame_index == 101。
    assert len(confirm_frame.current_confirmations) == 1
    assert confirm_frame.current_confirmations[0].frame_index == 101
    # 右侧 target 也只取本帧确认。
    assert confirm_frame.target is not None
    assert confirm_frame.target.frame_index == 101


def test_median_uint8_matches_numpy_pixel_for_pixel() -> None:
    """奇偶 N、行带不整除的分块中值必须与 np.median(...).astype(np.uint8) 逐像素一致。"""
    rng = np.random.default_rng(20261214)
    for n in (1, 2, 3, 4, 7, 8, 20, 21):
        for shape in ((5, 7), (96, 120)):
            stack = rng.integers(0, 256, size=(n, *shape), dtype=np.uint8)
            expected = np.median(stack, axis=0).astype(np.uint8)
            for band in (1, 3, 64):
                got = median_uint8(stack, row_band=band)
                assert got.dtype == np.uint8
                assert np.array_equal(got, expected), (n, shape, band)


def test_accumulator_build_matches_numpy_median_pixel_for_pixel() -> None:
    """预分配累加器的冻结背景与旧 np.median 口径逐像素一致（奇偶 N 各一次）。"""
    rng = np.random.default_rng(7)
    cfg = with_bg_frames(DetectionConfig(), 21)
    for n in (20, 21):
        frames = [rng.integers(0, 256, size=(37, 53), dtype=np.uint8) for _ in range(n)]
        acc = BackgroundAccumulator((37, 53), n)
        for frame in frames:
            acc.add(frame)
        background = acc.build(cfg, row_band=5)
        expected = np.median(np.stack(frames), axis=0).astype(np.uint8)
        assert background.n_frames == n
        assert np.array_equal(background.image, expected), n
