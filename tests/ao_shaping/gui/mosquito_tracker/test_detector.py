"""合成数据锁定蚊虫检测/跟踪口径（离线，不开相机、不依赖 Qt）。"""

from __future__ import annotations

import os

import math

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.detector import (
    CONTINUITY_CONFIG,
    DEFAULT_CONFIG,
    JITTER_CONFIG,
    BackgroundAccumulator,
    Detection,
    DetectionConfig,
    DetectorPipeline,
    Observation,
    Tracker,
    build_background,
    detect,
    displacement_gate,
    median_uint8,
    select_nearest,
    select_sticky,
    speed_gate_limits,
    static_frames_required,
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


def _det(cx: float, cy: float = 10.0) -> Detection:
    return Detection(
        cx=cx,
        cy=cy,
        bbox_x=0,
        bbox_y=0,
        bbox_w=3,
        bbox_h=3,
        area=9,
        score=0.5,
    )


def test_detect_finds_small_blob_with_weighted_centroid() -> None:
    bg = build_background(_noise_frames(), with_bg_frames(DetectionConfig(), 5))
    frame = _frame([(60, 40, 40)])
    found = detect(frame, bg, with_bg_frames(DetectionConfig(), 5))
    assert len(found) == 1
    det = found[0]
    assert det.area == 9
    assert 59.5 <= det.cx <= 61.5 and 39.5 <= det.cy <= 41.5
    assert det.bbox_w == 3 and det.bbox_h == 3
    assert det.score >= 0.30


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


def test_noise_floor_suppresses_pixel_noise_but_keeps_bright_blob() -> None:
    cfg = DetectionConfig()
    rng = np.random.default_rng(20261215)
    base = np.full(SHAPE, 40, dtype=np.int16)
    frames = [
        np.clip(base + rng.normal(0.0, 5.0, size=SHAPE), 0, 255).astype(np.uint8)
        for _ in range(cfg.bg_min_frames + 4)
    ]
    bg = build_background(frames, cfg)
    assert 3.0 < bg.noise_sigma < 7.0
    frame = frames[-1].copy()
    frame[30:33, 60:63] = np.clip(
        frame[30:33, 60:63].astype(np.int16) + 120, 0, 255
    ).astype(np.uint8)
    # 保留旧 thr=0.20 Only：这条断言只验证自适应底噪本身的作用，不混入新门限。
    noisy_cfg = DetectionConfig(thr=0.20, noise_floor_k=0.0, noise_area_k=0.0)
    legacy = detect(frame, bg, noisy_cfg)
    floor_cfg = DetectionConfig(noise_area_k=0.0)
    found = detect(frame, bg, floor_cfg)
    assert len(legacy) > 10  # 无自适应底噪时 1 px 噪声大量误检
    assert len(found) == 1
    assert 59 <= found[0].cx <= 63 and 29 <= found[0].cy <= 33
    assert found[0].area >= 9


def test_noise_area_suppresses_small_components_but_keeps_large_blob() -> None:
    cfg = DetectionConfig()
    rng = np.random.default_rng(20261216)
    base = np.full(SHAPE, 40, dtype=np.int16)
    frames = [
        np.clip(base + rng.normal(0.0, 5.0, size=SHAPE), 0, 255).astype(np.uint8)
        for _ in range(cfg.bg_min_frames + 4)
    ]
    bg = build_background(frames, cfg)
    frame = frames[-1].copy()
    frame[10:14, 10:14] = np.clip(
        frame[10:14, 10:14].astype(np.int16) + 120, 0, 255
    ).astype(np.uint8)
    frame[50:66, 60:76] = np.clip(
        frame[50:66, 60:76].astype(np.int16) + 120, 0, 255
    ).astype(np.uint8)
    small = DetectionConfig(noise_area_k=0.0)
    assert any(8 <= det.cx <= 12 for det in detect(frame, bg, small))
    for det in detect(frame, bg, cfg):
        assert not (8 <= det.cx <= 12)  # 4×4=16 < 6σ²≈150，被面积下限拒绝
    large = [det for det in detect(frame, bg, cfg) if 58 <= det.cx <= 78]
    assert len(large) == 1 and large[0].area >= 150


def test_noise_area_k_rejects_negative() -> None:
    with pytest.raises(ValueError, match="noise_area_k"):
        DetectionConfig(noise_area_k=-1.0).validate()


def test_noise_floor_k_rejects_negative() -> None:
    with pytest.raises(ValueError, match="noise_floor_k"):
        DetectionConfig(noise_floor_k=-1.0).validate()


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


def test_exposure_jump_stabilizes_then_requests_background_rebuild() -> None:
    """曝光突变后连续稳帧达到阈值置恢复标志；重建背景后状态复位并恢复检测。"""
    pipeline = _pipeline(exposure_stable_frames=3)
    jump = np.full(SHAPE, 80, np.uint8)

    first = pipeline.analyze(jump, 1)
    assert not first.valid
    assert pipeline.exposure_guard_active
    assert pipeline.exposure_stable_frames == 0
    assert not pipeline.exposure_recovery_ready

    second = pipeline.analyze(jump, 2)
    assert not second.valid
    assert pipeline.exposure_stable_frames == 1
    assert not pipeline.exposure_recovery_ready

    third = pipeline.analyze(jump, 3)
    assert pipeline.exposure_stable_frames == 2
    assert not pipeline.exposure_recovery_ready

    fourth = pipeline.analyze(jump, 4)
    assert pipeline.exposure_recovery_ready
    assert pipeline.exposure_stable_frames == 3
    assert "已稳定" in fourth.invalid_reason

    # 重建冻结背景后曝光保护/恢复状态复位，同一稳定画面内正例恢复检测。
    pipeline.set_background([jump.copy() for _ in range(5)])
    assert not pipeline.exposure_guard_active
    assert not pipeline.exposure_recovery_ready
    blob = jump.copy()
    blob[40:43, 20:23] = 200
    resumed = pipeline.analyze(blob, 5)
    assert resumed.valid


def test_exposure_jump_with_unstable_frames_never_recovers() -> None:
    """相邻帧平均亮度持续抖动时不计稳帧，不会触发重建。"""
    pipeline = _pipeline()
    for index in range(12):
        value = 80 if index % 2 == 0 else 100
        analysis = pipeline.analyze(np.full(SHAPE, value, np.uint8), index + 1)
        assert not analysis.valid
        assert not pipeline.exposure_recovery_ready
        assert pipeline.exposure_stable_frames == 0


def test_exposure_stability_config_validation() -> None:
    base = with_bg_frames(DetectionConfig(), 5)
    for kwargs in (
        {"exposure_stable_mean_abs": 0.0},
        {"exposure_stable_seconds": 0.0},
        {"exposure_stable_seconds": float("inf")},
        {"exposure_stable_frames": 0},
    ):
        cfg = DetectionConfig(**{**base.__dict__, **kwargs})
        with pytest.raises(ValueError):
            cfg.validate()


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

    track1 以 1 px/帧 合法移动：f2 确认 track1@cx=11（vx=1）；f3 track1 续到
    cx=12 且出现 tentative@cx=18；f4 仅 (16,10) 一个检测。tentative 距 2 px，
    track1 预测（cx=13）距 3 px，且 track1 本步位移 4 px/帧在速度门限
    [0, 4] 内。若按距离优先会把检测判给 tentative 并误发 track2；正确行为是
    track1 延续、active 不增、目标仍是 track_id=1。
    """
    pipeline = _pipeline()
    pipeline.analyze(_frame([(9, 9, 40)]), 1)  # 种子 cx=10
    confirmed = pipeline.analyze(_frame([(10, 9, 40)]), 2)  # track1 cx=11（确认）
    assert confirmed.target is not None and confirmed.target.track_id == 1
    assert confirmed.target.cx == 11

    third = pipeline.analyze(_frame([(11, 9, 40), (17, 9, 40)]), 3)  # track1 cx=12 + tentative cx=18
    assert third.target is not None and third.target.track_id == 1
    assert third.target.cx == 12

    decision = pipeline.analyze(_frame([(15, 9, 40)]), 4)  # 仅 (16,10)
    assert decision.target is not None
    assert decision.target.track_id == 1  # 老轨迹胜出，不误发 track2
    assert 15 <= decision.target.cx <= 17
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


def test_speed_gate_limits_px_per_second_conversion_and_px_per_frame_fallback() -> None:
    cfg = DetectionConfig()
    # fps 未知（None/<=0）：回退 px/帧口径默认 (0, 4) px/帧。
    assert speed_gate_limits(cfg) == (0.0, 4.0)
    assert speed_gate_limits(cfg, 0.0) == (0.0, 4.0)
    assert speed_gate_limits(cfg, -5.0) == (0.0, 4.0)
    # fps 已知：px/s 除以 fps 换算成 px/帧；60 fps 下与默认 px/帧口径自洽。
    assert speed_gate_limits(cfg, 60.0) == pytest.approx((0.0, 4.0))
    assert speed_gate_limits(cfg, 30.0) == pytest.approx((0.0, 8.0))
    assert speed_gate_limits(cfg, 120.0) == pytest.approx((0.0, 2.0))
    assert speed_gate_limits(cfg, 13.0)[1] == pytest.approx(240.0 / 13.0)


def test_displacement_gate_accepts_static_and_rejects_jump_with_fps_conversion() -> None:
    cfg = DetectionConfig()
    # 真实视频中大量真实观测相邻帧质心位移恰为 0：下限取 0 后静止配对必须通过。
    assert displacement_gate(cfg, 0.0, 0.0)
    assert displacement_gate(cfg, 0.49, 0.0)
    # 门限边界为闭区间：合位移按 hypot，恰为 4 px/帧时通过。
    assert displacement_gate(cfg, 4.0, 0.0)
    assert displacement_gate(cfg, 3.0, math.sqrt(7.0))
    assert displacement_gate(cfg, 2.86, 0.0)  # 真实窗口相邻观测的最大值
    # 过快 / 跳变拒绝（紧邻超限）。
    assert not displacement_gate(cfg, 4.01, 0.0)
    assert not displacement_gate(cfg, 3.0, 3.0)
    # 帧间隔 dt_frames 把总位移归一为每帧平均位移。
    assert displacement_gate(cfg, 8.0, 0.0, dt_frames=2)
    assert not displacement_gate(cfg, 8.1, 0.0, dt_frames=2)
    with pytest.raises(ValueError, match="dt_frames"):
        displacement_gate(cfg, 1.0, 0.0, dt_frames=0)
    # fps 给定后走 px/s 口径：50 px/帧在 60 fps 为 3000 px/s > 240 拒绝；
    # 同样的 5 px/帧在 30 fps 为 150 px/s 通过，在 120 fps 为 600 px/s 拒绝。
    assert not displacement_gate(cfg, 50.0, 0.0, fps=60.0)
    assert displacement_gate(cfg, 5.0, 0.0, fps=30.0)
    assert not displacement_gate(cfg, 5.0, 0.0, fps=120.0)


def test_detection_config_validates_displacement_and_speed_gate_fields() -> None:
    with pytest.raises(ValueError, match="min_displacement_px"):
        DetectionConfig(min_displacement_px=-0.1).validate()
    with pytest.raises(ValueError, match="max_displacement_px"):
        DetectionConfig(min_displacement_px=5.0, max_displacement_px=1.0).validate()
    with pytest.raises(ValueError, match="min_speed_px_s"):
        DetectionConfig(min_speed_px_s=-1.0).validate()
    with pytest.raises(ValueError, match="max_speed_px_s"):
        DetectionConfig(min_speed_px_s=100.0, max_speed_px_s=50.0).validate()
    DetectionConfig(min_displacement_px=0.0, max_displacement_px=0.0).validate()
    DetectionConfig(min_speed_px_s=0.0, max_speed_px_s=0.0).validate()


def test_tracker_accepts_zero_displacement_tentative_with_real_video_gate() -> None:
    """真实视频中 165/267 对相邻观测质心位移为 0，下限取 0 后必须确认。"""
    tracker = Tracker(with_bg_frames(DetectionConfig(), 5))
    assert tracker.step(1, [_det(10.0)]) == []
    obs = tracker.step(2, [_det(10.0)])
    assert [(o.track_id, o.frame_index, o.cx) for o in obs] == [
        (1, 1, 10.0),
        (1, 2, 10.0),
    ]
    assert tracker.active_track_count == 1


def test_tracker_speed_gate_rejects_jump_tentative_above_max_displacement() -> None:
    # 放大 seed_gate 让候选能进入配对，单独验证位移上限 4 px/帧拒绝跳变。
    cfg = with_bg_frames(DetectionConfig(seed_gate_px=100.0), 5)
    tracker = Tracker(cfg)
    assert tracker.step(1, [_det(10.0)]) == []
    assert tracker.step(2, [_det(60.0)]) == []  # 50 px/帧 > 4 px/帧
    assert tracker.step(3, [_det(60.5)]) == []  # 被拒检测未复活为 tentative
    assert tracker.active_track_count == 0


def test_tracker_speed_gate_active_rejection_counts_as_miss_and_valid_passes() -> None:
    # 过快：预测门限放宽到 100 px，确认后跳 50 px/帧 > 4 被位移门控拒绝，
    # 按 miss 处理（max_misses=0 立即终止），且跳变检测不生成新 tentative。
    cfg = with_bg_frames(DetectionConfig(gate_px=100.0, max_misses=0), 5)
    tracker = Tracker(cfg)
    assert tracker.step(1, [_det(10.0)]) == []
    confirmed = tracker.step(2, [_det(11.0)])
    assert [o.frame_index for o in confirmed] == [1, 2]
    assert tracker.active_track_count == 1
    assert tracker.step(3, [_det(61.0)]) == []  # 50 px/帧 > 4
    assert tracker.active_track_count == 0
    assert tracker.step(4, [_det(61.0)]) == []  # 被拒检测未被复活为 tentative
    assert tracker.gate_rejections == 1  # 唯一的过快配对被速度门控拒绝；帧4无活跃轨迹可配对
    tracker.reset()
    assert tracker.gate_rejections == 0

    # 合法低速延续（1 px/帧）仍通过，同一 track_id 继续。
    valid_cfg = with_bg_frames(DetectionConfig(gate_px=100.0, max_misses=0), 5)
    valid = Tracker(valid_cfg)
    valid.step(1, [_det(10.0)])
    first = valid.step(2, [_det(11.0)])
    second = valid.step(3, [_det(12.5)])
    back = valid.step(4, [_det(14.0)])
    assert first[0].track_id == second[0].track_id == back[0].track_id
    assert [o.frame_index for o in back] == [4]


def test_pipeline_analyze_fps_switches_to_px_per_second_gate() -> None:
    # 5 px/帧位移：30 fps 为 150 px/s < 240 通过；60 fps 为 300 px/s 被拒。
    ok_pipeline = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    ok_pipeline.analyze(_frame([(60, 40, 40)]), 1, fps=30.0)
    ok = ok_pipeline.analyze(_frame([(65, 40, 40)]), 2, fps=30.0)
    assert ok.target is not None and ok.target.track_id == 1

    fast_pipeline = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    fast_pipeline.analyze(_frame([(60, 40, 40)]), 1, fps=60.0)
    too_fast = fast_pipeline.analyze(_frame([(65, 40, 40)]), 2, fps=60.0)
    assert too_fast.target is None

    # 同一位移在 120 fps 为 600 px/s，同样被拒：帧率换算生效。
    fast120 = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    fast120.analyze(_frame([(60, 40, 40)]), 1, fps=120.0)
    assert fast120.analyze(_frame([(65, 40, 40)]), 2, fps=120.0).target is None

    # 不传 fps 保持旧调用可用（回退 px/帧口径，3 px/帧 < 4 通过）。
    legacy = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    legacy.analyze(_frame([(60, 40, 40)]), 1)
    kept = legacy.analyze(_frame([(63, 40, 40)]), 2)
    assert kept.target is not None


# ----------------------------------------------------------------- 持续静止判定


def test_static_frames_required_seconds_conversion_and_frame_fallback() -> None:
    cfg = DetectionConfig()
    # 默认 0.25 s：60 fps → 15 帧，30 fps → 8 帧，120 fps → 30 帧（向上取整）。
    assert static_frames_required(cfg, 60.0) == 15
    assert static_frames_required(cfg, 30.0) == 8
    assert static_frames_required(cfg, 120.0) == 30
    assert static_frames_required(cfg, 13.0) == 4
    # 帧率未知/非法：回退显式帧数；关闭判定返回 0。
    assert static_frames_required(cfg) == cfg.static_frames == 15
    assert static_frames_required(cfg, 0.0) == 15
    assert static_frames_required(DetectionConfig(static_enabled=False), 60.0) == 0
    custom = DetectionConfig(static_seconds=0.5, static_frames=40)
    assert static_frames_required(custom, 60.0) == 30
    assert static_frames_required(custom) == 40
    assert static_frames_required(DetectionConfig(static_seconds=0.01, static_frames=1)) == 2


def test_tracker_static_run_ends_track_counts_rejection_and_allows_new_track() -> None:
    cfg = DetectionConfig(static_frames=5, static_seconds=99.0)
    tracker = Tracker(cfg)
    for frame_index in range(1, 7):
        emitted = tracker.step(frame_index, [_det(10.0)])
        if frame_index == 1:
            assert emitted == []  # 种子帧尚未确认
        elif frame_index < 6:
            assert emitted, frame_index
        else:
            # 连续 5 帧静止（确认帧算第 1 帧）→ 当前帧观测被拒、轨迹结束。
            assert emitted == []
    assert tracker.static_rejections == 1
    assert tracker.static_track_ends == 1
    assert tracker.active_track_count == 0
    # 结束后同位置的新目标可以重新确认，id 继续递增。
    tracker.step(7, [_det(10.0)])
    assert [o.track_id for o in tracker.step(8, [_det(10.0)])] == [2, 2]


def test_tracker_static_rule_disabled_or_moving_track_is_not_rejected() -> None:
    disabled = Tracker(DetectionConfig(static_frames=3, static_enabled=False))
    for frame_index in range(1, 8):
        assert bool(disabled.step(frame_index, [_det(10.0)])) == (frame_index > 1)
    assert disabled.static_rejections == 0
    assert disabled.static_track_ends == 0
    assert disabled.active_track_count == 1

    # 每帧位移 0.6 px > 0.5 px 静止阈值：连续移动不会被当成静态亮点。
    moving = Tracker(DetectionConfig(static_frames=3, static_seconds=99.0))
    for frame_index in range(1, 8):
        assert bool(moving.step(frame_index, [_det(10.0 + 0.6 * frame_index)])) == (
            frame_index > 1
        )
    assert moving.static_rejections == 0
    assert moving.active_track_count == 1


def test_tracker_static_rejection_uses_seconds_when_fps_known() -> None:
    # 30 fps × 0.25 s = 8 帧；确认帧为第 1 帧，第 9 帧被拒。
    tracker = Tracker(DetectionConfig(static_seconds=0.25, static_frames=99))
    for frame_index in range(1, 10):
        emitted = tracker.step(frame_index, [_det(20.0)], fps=30.0)
        assert bool(emitted) == (1 < frame_index < 9)
    assert tracker.static_rejections == 1
    assert tracker.static_track_ends == 1
    # 同一配置在 60 fps 需要 15 帧，第 9 帧仍正常确认。
    fast = Tracker(DetectionConfig(static_seconds=0.25, static_frames=99))
    for frame_index in range(1, 9):
        fast.step(frame_index, [_det(20.0)], fps=60.0)
    assert fast.step(9, [_det(20.0)], fps=60.0)


def test_pipeline_exposes_static_counters_and_config_validation() -> None:
    pipeline = _pipeline(static_frames=4, static_seconds=99.0)
    for frame_index in range(1, 6):
        pipeline.analyze(_frame([(60, 40, 40)]), frame_index)
    assert pipeline.static_rejections == 1
    assert pipeline.static_track_ends == 1
    pipeline.reset_tracking()
    assert pipeline.static_rejections == 0

    with pytest.raises(ValueError, match="static_displacement_px"):
        DetectionConfig(static_displacement_px=-0.1).validate()
    with pytest.raises(ValueError, match="static_seconds"):
        DetectionConfig(static_seconds=0.0).validate()
    with pytest.raises(ValueError, match="static_frames"):
        DetectionConfig(static_frames=1).validate()


def test_static_empty_scene_negative_control_has_no_detections_or_confirmations() -> None:
    """USB 静态空场负控制：暗场噪声 + 偶发单像素热点不得检出/确认目标。

    依据 2026-12-15 FHD Webcam 静态实测：背景 p50≈3、时间σ≈0.3–0.5，
    长时无运动。这里用同量级合成噪声锁定该负例，防止噪声门限/面积门限回退。
    """
    rng = np.random.default_rng(20261215)
    shape = (96, 120)
    bg_frames = [
        np.clip(3 + rng.normal(0, 0.35, shape), 0, 255).astype(np.uint8)
        for _ in range(20)
    ]
    cfg = with_bg_frames(DetectionConfig(), 20)
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(bg_frames)

    det_frames = conf_frames = target_frames = observations = 0
    for index in range(300):
        frame = np.clip(3 + rng.normal(0, 0.35, shape), 0, 255).astype(np.uint8)
        # 偶发单像素亮噪声（真实静态现场可见），面积门限应拒绝。
        if index % 75 == 0:
            frame[20, 30] = 13
        analysis = pipeline.analyze(frame, index, fps=30.0)
        det_frames += bool(analysis.detections)
        conf_frames += bool(analysis.current_confirmations)
        target_frames += analysis.target is not None
        observations += len(analysis.confirmed)

    assert det_frames == 0
    assert conf_frames == 0
    assert target_frames == 0
    assert observations == 0
    assert pipeline.static_rejections == 0
    assert pipeline.static_track_ends == 0


def test_low_score_usb_style_blobs_are_rejected_but_bright_hits_survive() -> None:
    """联合标定负/正控制：0.20–0.28 分 USB 误检被拒，0.32+ 亮斑仍检出。

    USB 5 分钟静态实测 128 个误检框 score ≤ 0.2744；MiiCam 5 ms 已确认
    命中 score ≥ 0.327。新默认 ``thr=0.30`` 必须落在这两者之间。
    """
    cfg = with_bg_frames(DetectionConfig(), 20)
    bg = build_background(_noise_frames(20, value=3), cfg)
    # 背景 p50=3、headroom=252：D=18 → G≈0.237；D=24 → G≈0.274；D=30 → G≈0.32。
    low = _frame([(30, 30, 21)], base=3)  # D=18
    medium = _frame([(30, 30, 27)], base=3)  # D=24
    bright = _frame([(30, 30, 40)], base=3)  # D=37
    assert detect(low, bg, cfg) == []
    assert detect(medium, bg, cfg) == []
    found = detect(bright, bg, cfg)
    assert len(found) == 1 and found[0].score >= 0.30

    # 旧门限能检出同一低分斑，证明拒绝来自 thr 上调而非门限之外的过滤。
    legacy = DetectionConfig(thr=0.20, noise_area_k=0.0)
    assert detect(low, bg, legacy) and detect(medium, bg, legacy)


def test_jitter_preset_is_explicit_and_leaves_defaults_unchanged() -> None:
    """快速抖动预设是显式配置，不改写全局默认（权威 AVI / MiiCam 口径不变）。"""
    assert DEFAULT_CONFIG.thr == pytest.approx(0.30)
    assert DEFAULT_CONFIG.max_displacement_px == pytest.approx(4.0)
    assert DEFAULT_CONFIG.max_speed_px_s == pytest.approx(240.0)
    assert DEFAULT_CONFIG.max_misses == 8
    assert DEFAULT_CONFIG.target_lock is True

    assert JITTER_CONFIG.thr == pytest.approx(0.35)
    assert JITTER_CONFIG.min_area == 4
    assert JITTER_CONFIG.max_dim == 20
    assert JITTER_CONFIG.gate_px == pytest.approx(60.0)
    assert JITTER_CONFIG.gate_speed_px == pytest.approx(1.0)
    assert JITTER_CONFIG.seed_gate_px == pytest.approx(70.0)
    assert JITTER_CONFIG.max_displacement_px == pytest.approx(120.0)
    assert JITTER_CONFIG.max_speed_px_s == pytest.approx(1400.0)
    assert JITTER_CONFIG.max_misses == 16
    assert JITTER_CONFIG.target_lock is True
    # 快速抖动预设不启用核心重定位，也不改 min_area/max_misses 之外的默认。
    assert JITTER_CONFIG.core_frac == pytest.approx(1.0)
    assert JITTER_CONFIG.min_area == 4
    assert JITTER_CONFIG.max_misses == 16


def test_continuity_preset_values_and_defaults_untouched() -> None:
    """「抖动·优先连续」预设值正确，且不改写全局默认与快速抖动预设。"""
    assert CONTINUITY_CONFIG.core_frac == pytest.approx(0.5)
    assert CONTINUITY_CONFIG.min_area == 8
    assert CONTINUITY_CONFIG.max_misses == 24
    assert CONTINUITY_CONFIG.thr == DEFAULT_CONFIG.thr
    assert CONTINUITY_CONFIG.max_dim == DEFAULT_CONFIG.max_dim
    assert CONTINUITY_CONFIG.target_lock == DEFAULT_CONFIG.target_lock
    # 全局默认与快速抖动预设保持原值（core_frac=1.0 关闭）。
    assert DEFAULT_CONFIG.core_frac == pytest.approx(1.0)
    assert DEFAULT_CONFIG.min_area == 1
    assert DEFAULT_CONFIG.max_misses == 8
    assert JITTER_CONFIG.core_frac == pytest.approx(1.0)
    assert JITTER_CONFIG.min_area == 4
    assert JITTER_CONFIG.max_misses == 16
    # with_bg_frames 不触碰核心重定位。
    assert with_bg_frames(CONTINUITY_CONFIG, 5).core_frac == pytest.approx(0.5)


def test_core_frac_validation() -> None:
    with pytest.raises(ValueError, match="core_frac"):
        DetectionConfig(core_frac=1.2).validate()
    with pytest.raises(ValueError, match="core_frac"):
        DetectionConfig(core_frac=0.0).validate()
    DetectionConfig(core_frac=0.5).validate()


def test_core_relocation_reshapes_oversized_component() -> None:
    """core_frac<1：细长拖尾 + 亮核的连通域取最亮核为检测，不被尺寸门限丢弃。"""
    cfg = with_bg_frames(DetectionConfig(core_frac=0.5), 5)
    bg = build_background(_noise_frames(), cfg)
    frame = np.zeros(SHAPE, np.uint8)
    frame[50, 10:90] = 40  # 细长拖尾（宽 80 > max_dim）
    frame[49:52, 44:47] = 220  # 亮核 3×3
    found = detect(frame, bg, cfg)
    assert len(found) == 1
    det = found[0]
    assert det.bbox_w <= cfg.max_dim and det.bbox_h <= cfg.max_dim
    assert det.bbox_x >= 44 and det.bbox_x + det.bbox_w <= 47
    assert det.bbox_y >= 49 and det.bbox_y + det.bbox_h <= 52
    assert det.area == 9
    assert 44.0 <= det.cx <= 47.0 and 49.0 <= det.cy <= 52.0
    assert det.score >= 0.30


def test_core_frac_disabled_keeps_oversized_component_dropped() -> None:
    """core_frac=1.0（默认）：超尺寸连通域照旧被尺寸门限丢弃。"""
    cfg = with_bg_frames(DetectionConfig(core_frac=1.0), 5)
    bg = build_background(_noise_frames(), cfg)
    frame = np.zeros(SHAPE, np.uint8)
    frame[50, 10:90] = 40
    frame[49:52, 44:47] = 220
    assert detect(frame, bg, cfg) == []


@pytest.mark.skipif(
    not os.path.exists(
        r"tests/ao_shaping/gui/mosquito_tracker/hw_out/icspring_color_probe_20261216/raw_bgr_frames.npz"
    ),
    reason="离线实测序列未在本机生成",
)
def test_continuity_holdout_metrics_via_production_logic() -> None:
    """生产检测逻辑（detect+Tracker+select_sticky）下，预设较默认在留出段更均衡。

    用离线 600 帧序列：前 90 帧建冻结背景，留出段 340–599 帧评估。
    预测不计入实测（target 只取本帧真实观测）；静态空场由该段无目标帧覆盖。
    """
    import math

    import cv2

    raw = np.load(
        r"tests/ao_shaping/gui/mosquito_tracker/hw_out/icspring_color_probe_20261216/raw_bgr_frames.npz"
    )["frames"]
    grays = np.stack(
        [cv2.cvtColor(raw[i], cv2.COLOR_BGR2GRAY) for i in range(raw.shape[0])]
    )
    fps, bg_n, lo, hi = 29.78, 90, 340, 600
    cor = (490, 190, 560, 345)
    head_ref: dict[int, tuple[float, float] | None] = {}
    for fi in range(bg_n, grays.shape[0]):
        x0, y0, x1, y1 = cor
        sub = grays[fi][y0:y1, x0:x1].astype(np.float32)
        thr = float(np.percentile(sub, 99.0))
        ys, xs = np.nonzero(sub >= thr) if thr > 0 else (None, None)
        head_ref[fi] = (x0 + float(xs.mean()), y0 + float(ys.mean())) if len(xs) else None

    def run(cfg):
        cfg = with_bg_frames(cfg, bg_n)
        pipeline = DetectorPipeline(cfg)
        pipeline.set_background(grays[:bg_n])
        targets = {}
        for fi in range(bg_n, grays.shape[0]):
            analysis = pipeline.analyze(grays[fi], fi, fps=fps)
            target = analysis.target
            targets[fi] = (
                None
                if target is None
                else (target.track_id, target.cx, target.cy,
                      (target.bbox_x, target.bbox_y, target.bbox_w, target.bbox_h))
            )
        return targets

    def metrics(targets):
        seg = [(fi, targets.get(fi)) for fi in range(lo, hi)]
        n = len(seg)
        frames = [(fi, t) for fi, t in seg if t is not None]
        coverage = len(frames) / n
        switches = 0
        prev_id = None
        for _, target in seg:
            if target is None:
                continue
            if prev_id is not None and target[0] != prev_id:
                switches += 1
            prev_id = target[0]
        longest = cur = 0
        for _, target in seg:
            if target is None:
                cur += 1
            else:
                longest = max(longest, cur)
                cur = 0
        longest = max(longest, cur)
        hdists = []
        for fi, target in frames:
            head = head_ref.get(fi)
            if head is not None:
                hdists.append(math.hypot(target[1] - head[0], target[2] - head[1]))
        return coverage, switches, longest, (sum(hdists) / len(hdists) if hdists else 0.0)

    base_cov, base_sw, base_miss, base_hd = metrics(run(DEFAULT_CONFIG))
    cont_cov, cont_sw, cont_miss, cont_hd = metrics(run(CONTINUITY_CONFIG))
    # 预设较默认：覆盖提升、最长漏跟缩短、头部偏差改善；不靠固定坐标或未来帧。
    assert cont_cov > base_cov
    assert cont_miss <= base_miss
    assert cont_hd < base_hd


def test_jitter_preset_tracks_fast_oscillation_with_single_id() -> None:
    """快速抖动预设：30 px/帧往返振荡仍沿同一轨迹，不产生 ID 切换。"""
    cfg = with_bg_frames(JITTER_CONFIG, 5)
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(_noise_frames())

    ids: set[int] = set()
    positions: list[float] = []
    for index in range(1, 21):
        x = 20 if index % 2 else 50
        analysis = pipeline.analyze(_frame([(x, 40, 120)]), index, fps=31.0)
        if index == 1:
            assert analysis.target is None  # 种子帧尚未确认
            continue
        assert analysis.target is not None, index
        ids.add(analysis.target.track_id)
        positions.append(analysis.target.cx)
        assert [o.track_id for o in analysis.current_confirmations] == [1]

    assert ids == {1}
    assert len(positions) == 19
    assert max(positions) - min(positions) >= 28.0  # 确实在快速往返
    assert pipeline.gate_rejections == 0
    assert pipeline.static_rejections == 0


def test_select_sticky_keeps_previous_track_and_falls_back_when_absent() -> None:
    """target_lock：沿用上一帧轨迹优先；轨迹缺席或关闭锁定时回退最近中心。"""
    far = Observation(1, 2, 5.0, 10.0, 4, 9, 3, 3, 9, 0.8)
    near = Observation(2, 2, 55.0, 10.0, 54, 9, 3, 3, 9, 0.8)
    center = (59.5, 47.5)
    assert select_sticky([far, near], center, 1, True) is far
    assert select_sticky([far, near], center, 9, True) is near
    assert select_sticky([far, near], center, 1, False) is near
    assert select_sticky([], center, 1, True) is None


def test_jitter_preset_static_negative_does_not_report_constant_or_empty_field() -> None:
    """快速抖动预设不得把静态空场或静止亮点当成目标。"""
    cfg = with_bg_frames(JITTER_CONFIG, 5)
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(_noise_frames())
    for index in range(1, 41):
        analysis = pipeline.analyze(_frame([]), index, fps=31.0)
        assert analysis.detections == ()
        assert analysis.current_confirmations == ()
        assert analysis.target is None
    assert pipeline.static_rejections == 0

    static_pipeline = DetectorPipeline(cfg)
    static_pipeline.set_background(_noise_frames())
    saw_target = False
    saw_missing_after_confirm = False
    for index in range(1, 13):
        analysis = static_pipeline.analyze(
            _frame([(40, 30, 120)]), index, fps=31.0
        )
        if analysis.target is not None:
            saw_target = True
        elif saw_target:
            saw_missing_after_confirm = True
    assert saw_target
    assert saw_missing_after_confirm
    assert static_pipeline.static_rejections >= 1
    assert static_pipeline.static_track_ends >= 1


def test_continuity_preset_static_negative_does_not_report_constant_or_empty_field() -> None:
    """抖动·优先连续预设同样不得把静态空场或静止亮点当成目标。"""
    cfg = with_bg_frames(CONTINUITY_CONFIG, 5)
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(_noise_frames())
    for index in range(1, 41):
        analysis = pipeline.analyze(_frame([]), index, fps=31.0)
        assert analysis.detections == ()
        assert analysis.current_confirmations == ()
        assert analysis.target is None
    assert pipeline.static_rejections == 0

    static_pipeline = DetectorPipeline(cfg)
    static_pipeline.set_background(_noise_frames())
    saw_target = False
    saw_missing_after_confirm = False
    for index in range(1, 13):
        analysis = static_pipeline.analyze(
            _frame([(40, 30, 120)]), index, fps=31.0
        )
        if analysis.target is not None:
            saw_target = True
        elif saw_target:
            saw_missing_after_confirm = True
    assert saw_target
    assert saw_missing_after_confirm
    assert static_pipeline.static_rejections >= 1
    assert static_pipeline.static_track_ends >= 1
