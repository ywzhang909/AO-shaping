"""合成数据锁定蚊虫检测/跟踪口径（离线，不开相机、不依赖 Qt）。"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, replace

import cv2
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
    _canonical_labels,
    adaptive_raw_floor,
    build_background,
    denoise_residual,
    detect,
    displacement_gate,
    enhance_frame,
    exposure_gain,
    mask_from_residuals,
    median_uint8,
    raw_floor_threshold,
    residual_maps,
    select_nearest,
    select_sticky,
    speed_gate_limits,
    static_frames_required,
    with_bg_frames,
)

from ao_shaping.gui.mosquito_tracker.scene_background import (
    Mog2Background,
    SceneBackgroundConfig,
    SelectiveMeanBackground,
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


def test_numeric_constraint_switches_default_on_and_validate_bool_types() -> None:
    cfg = DetectionConfig()
    for name in (
        "thresholds_enabled",
        "size_constraints_enabled",
        "exposure_gain_limits_enabled",
        "association_gates_enabled",
        "motion_limits_enabled",
        "exposure_guard_limits_enabled",
        "debug_log_every_enabled",
    ):
        assert getattr(cfg, name) is True
    cfg.validate()
    for name in (
        "thresholds_enabled",
        "size_constraints_enabled",
        "exposure_gain_limits_enabled",
        "association_gates_enabled",
        "motion_limits_enabled",
        "exposure_guard_limits_enabled",
        "debug_log_every_enabled",
    ):
        with pytest.raises(ValueError, match=name):
            replace(cfg, **{name: 1}).validate()


def test_numeric_constraint_switches_disable_their_constraints() -> None:
    cfg = DetectionConfig(
        association_gates_enabled=False,
        motion_limits_enabled=False,
        exposure_gain_limits_enabled=False,
    )
    assert speed_gate_limits(cfg, fps=60) == (0.0, float("inf"))
    assert displacement_gate(cfg, 1e6, 0.0, fps=60) is True
    # 关闭 exposure_gain_limits 后，增益不再被夹到 [0.35, 2.5]；255/1 的原始比值
    # 应远大于 2.5。exposure_gain 需要 Background 对象，用 build_background 构造。
    one_frames = [np.full((4, 4), 1, np.uint8) for _ in range(5)]
    bg = build_background(one_frames, with_bg_frames(cfg, 5))
    assert exposure_gain(np.full((4, 4), 255, np.uint8), bg, cfg) > 100


def test_numeric_switches_thresholds_off_skips_headroom_floor_and_mask() -> None:
    """thresholds_enabled=False：headroom/raw_floor/thr 三组门限均不参与判定。"""
    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    # 这里只测既有三组门限开关；近过曝掩膜是独立安全掩膜，另由专项测试覆盖。
    off = replace(cfg, thresholds_enabled=False, highlight_mask_enabled=False)
    # 亮背景（headroom=5 < headroom_min=8）：默认不被支持，关闭后全部支持。
    bright_bg = build_background([np.full(SHAPE, 250, np.uint8) for _ in range(5)], cfg)
    assert not bright_bg.supported.any()
    bright_off = build_background([np.full(SHAPE, 250, np.uint8) for _ in range(5)], off)
    assert bright_off.supported.all()
    # 噪声 σ=0 时 raw_floor 默认=8，关闭后=0。
    bg = build_background(_noise_frames(), cfg)
    assert raw_floor_threshold(bg, cfg) == pytest.approx(8.0)
    assert raw_floor_threshold(bg, off) == 0.0
    # 全零残差 + 全零增强：默认掩膜全 False，关闭后全 True。
    zeros = np.zeros(SHAPE, dtype=np.float32)
    assert not mask_from_residuals(zeros, zeros, bg, cfg).any()
    assert mask_from_residuals(zeros, zeros, bg, off).all()


def test_numeric_switches_size_constraints_off_accepts_oversized_component() -> None:
    """size_constraints_enabled=False：面积/尺寸约束不参与判定，超宽分量被保留。"""
    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    bg = build_background(_noise_frames(), cfg)
    wide = np.zeros(SHAPE, dtype=np.uint8)
    wide[50, 10:90] = 60  # 宽 80 > max_dim=64
    assert detect(wide, bg, cfg) == []  # 开启：被尺寸约束拒绝
    off = replace(cfg, size_constraints_enabled=False)
    found = detect(wide, bg, off)
    assert len(found) >= 1


def test_numeric_switches_association_gates_off_skips_distance_and_misses() -> None:
    """association_gates_enabled=False：关联门限与 max_misses 均不参与判定。"""
    base = DetectionConfig(
        seed_gate_px=1.0,
        gate_px=1.0,
        max_misses=0,
        motion_limits_enabled=False,  # 隔离位移门控，只观察关联门限
    )
    cfg_on = with_bg_frames(base, 5)
    cfg_off = replace(cfg_on, association_gates_enabled=False)
    on = Tracker(cfg_on)
    off = Tracker(cfg_off)
    # 帧1种子在 x=10；帧2检测跳到 x=60（远超门限 1 px）。
    for tracker in (on, off):
        assert tracker.step(1, [_det(10.0)]) == []
    assert on.step(2, [_det(60.0)]) == []  # 开启：超门限不确认
    confirmed = off.step(2, [_det(60.0)])  # 关闭：门限跳过 → 确认并续轨
    assert len(confirmed) == 2


def test_numeric_switches_exposure_guard_off_accepts_jump_and_zero_stable() -> None:
    """exposure_guard_limits_enabled=False：曝光跳变/稳帧门限不参与判定。"""
    cfg_on = with_bg_frames(DEFAULT_CONFIG, 5)
    cfg_off = replace(cfg_on, exposure_guard_limits_enabled=False)
    pipeline_on = _pipeline()
    pipeline_off = _pipeline(exposure_guard_limits_enabled=False)
    assert pipeline_on._exposure_stable_required(None) > 0
    assert pipeline_off._exposure_stable_required(None) == 0
    normal_on = pipeline_on.analyze(_frame([], base=0), 1)
    normal_off = pipeline_off.analyze(_frame([], base=0), 1)
    assert normal_on.valid and normal_off.valid
    jumped_on = pipeline_on.analyze(_frame([], base=50), 2)
    jumped_off = pipeline_off.analyze(_frame([], base=50), 2)
    assert not jumped_on.valid and "曝光突变" in jumped_on.invalid_reason
    assert jumped_off.valid  # 关闭后跳变不再判无效


def test_numeric_switches_debug_log_every_off_logs_all_frames() -> None:
    """debug_log_every_enabled=False：调试输出周期不参与判定，逐帧都打点。"""
    from loguru import logger

    lines: list[str] = []

    def collect(message: object) -> None:
        lines.append(str(message))

    sink = logger.add(collect, level="DEBUG")
    try:
        # 周期=100、帧号 1–3：开启时不打点，关闭时逐帧打点。
        on = _pipeline(debug_log=True, debug_log_every=100)
        for index in range(1, 4):
            on.analyze(_frame([(60, 40, 40)]), index, fps=20.0)
        assert [line for line in lines if "frame=" in line] == []
        lines.clear()
        off = _pipeline(debug_log=True, debug_log_every=100, debug_log_every_enabled=False)
        for index in range(1, 4):
            off.analyze(_frame([(60, 40, 40)]), index, fps=20.0)
        assert len([line for line in lines if "frame=" in line]) == 3
    finally:
        logger.remove(sink)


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
    # 关掉全部门限噪声抑制（thr/D/area 都放到最松），只验证自适应底噪本身的作用：
    # 新默认把 thr/raw_floor/min_area 一起抬高后，0.20 已不足以让 1 px 噪点成域。
    noisy_cfg = DetectionConfig(
        thr=0.10, raw_floor=1.0, noise_floor_k=0.0, noise_area_k=0.0, min_area=1,
        texture_gate_enabled=False,
    )
    legacy = detect(frame, bg, noisy_cfg)
    floor_cfg = DetectionConfig(noise_area_k=0.0, texture_gate_enabled=False)
    found = detect(frame, bg, floor_cfg)
    assert len(legacy) > 10  # 无自适应底噪时 1 px 噪声大量误检
    assert len(found) == 1
    assert 59 <= found[0].cx <= 63 and 29 <= found[0].cy <= 33
    assert found[0].area >= 9


# 改前默认（2026-12-15 落库值）：thr 0.30 / raw_floor 4 / noise_floor_k 6 / min_area 1。
_LEGACY_GATE = dict(
    thr=0.30, raw_floor=4.0, noise_floor_k=6.0, noise_area_k=6.0, min_area=1,
    # 也要关掉 2026-12-19 的帧亮度门控与局部纹理门控，才等价于「新门控之前」的行为。
    frame_bright_max=255, frame_saturated_frac=1.01, texture_gate_enabled=False,
)


def _speckle_sequence(
    count: int, *, base: int = 20, sigma: float = 2.0, seed: int = 20261218
) -> list[np.ndarray]:
    """可复现的静态空场噪声序列：固定底 + 高斯帧噪声，无目标。

    对应 2026-12-18 USB 静态空场的形态（背景灰度 ≈3、逐帧最大 8–13 灰度、
    偶发 1–6 px 细碎高值点），只是把底灰度和 σ 放大到能在 96×120 小画面上
    稳定产生同量级噪点，避免依赖大分辨率实采缓存。
    """
    rng = np.random.default_rng(seed)
    shape = (96, 120)
    flat = np.full(shape, float(base))
    return [
        np.clip(np.rint(flat + rng.normal(0.0, sigma, shape)), 0, 255).astype(np.uint8)
        for _ in range(count)
    ]


def _low_sigma_mixed_background(
    count: int, *, seed: int = 11, sigma: float = 0.3
) -> list[np.ndarray]:
    """暗底 30 + 右上亮块 220 的可复现低噪声帧序列。

    低 σ（≈0.3）使 ``noise_area_k × σ² ≈ 0.08 → ceil = 1``，面积下限不再被
    噪声自适应项抬升，min_area 与 raw_floor 得以作为绑定门限分别参与判定。
    亮块（灰度 220，headroom≈35）用于让 raw_floor 绑定——只有低 headroom 下
    thr=0.30 的等效原始差才降到 raw_floor 以下，raw_floor 才真正生效。

    对应 2026-12-18 USB 静态空场（hw_out/usb_static_20261215）的形态：
    背景灰度 ≈3、逐帧时间 σ_est 0.132、headroom≈252；这里把底灰度抬高到 30、
    σ 放大到 0.3，以在小画面（96×120）上稳定复现"暗底 + 偶发 1 px 亮点"与
    "亮区 + 低幅细碎"两类绑定场景。
    """
    rng = np.random.default_rng(seed)
    base = np.full(SHAPE, 30.0)
    base[60:70, 60:70] = 220.0
    return [
        np.clip(np.rint(base + rng.normal(0.0, sigma, SHAPE)), 0, 255).astype(np.uint8)
        for _ in range(count)
    ]


def test_new_default_sparse_noise_rejected_but_real_target_survives() -> None:
    """新默认（thr 0.32 / raw_floor 8 / noise_floor_k 8 / min_area 2）拒绝稀疏噪点。

    依据：2026-12-18 USB 静态空场复测（hw_out/usb_static_20261215，5 min / 7979 帧）
    在旧默认下报出 7 个误检，score 0.204–0.2744；该数据时间σ_est 0.132、
    背景灰度 ≈3、headroom≈252。误检多为 1×1 area1 与 1×3 area3 的细碎条目。

    在同一冻结背景的单帧上，同时构造两类在旧默认下可成域、新默认拒绝的噪点，
    并保留真实目标：
    - 暗区（headroom≈250）1 px、D≈30 亮点：旧默认 min_area=1 接受，新默认
      min_area=2 拒绝（G≈0.33 已过 thr 0.32，面积是绑定门限）；
    - 亮区（headroom≈35）2×2、D≈6 亮点：旧默认 raw_floor=4 接受，新默认
      raw_floor=8 拒绝（G≈0.38 已过 thr，raw_floor 是绑定门限）；
    - 真实目标 3×3、+60 灰度（面积 9 px、残差远高于底噪）：两种默认都检出。

    同一数据上改前 vs 改后的量化对比（脚本离线复算，详见本任务报告）：
    - 依据 AVI 真目标窗口（_2026-12-01_18_23_43_476.avi，预卷 100 帧、评估 400 帧，
      背景σ≈0）：命中帧 111→105；
    - icspring 实采 600 帧（raw_bgr_frames.npz，预卷 90 帧、评估 260 帧）：
      每帧平均检出 1.93→2.04，与参考头部位置 30 px 内的命中帧 95→98；
    - USB 静态采样 JPEG 19 帧（逐帧用其余帧中值当冻结背景）：改前改后均为 0 误检。
    """
    cfg = DetectionConfig()
    assert (cfg.thr, cfg.raw_floor, cfg.noise_floor_k, cfg.min_area) == (0.32, 8.0, 8.0, 2)

    frames = _low_sigma_mixed_background(cfg.bg_min_frames + 4)
    bg = build_background(frames, cfg)
    frame = frames[-1].copy()
    # 暗区 1 px 单点高值（旧默认 area>=1 接受，新默认 min_area=2 拒绝）。
    frame[20, 20] = 60
    # 亮区 2×2 细碎，残差 D≈6（旧默认 raw_floor 4 接受，新默认 raw_floor 8 拒绝）。
    frame[62:64, 62:64] = 226
    # 真实目标：3×3、+60 灰度，面积 9 px。
    frame[40:43, 50:53] = np.clip(frame[40:43, 50:53].astype(np.int16) + 60, 0, 255).astype(np.uint8)

    legacy_cfg = replace(cfg, **_LEGACY_GATE)
    legacy = detect(frame, bg, legacy_cfg)
    legacy_extra = [d for d in legacy if d.area < 9 or d.bbox_x >= 60 or d.bbox_y >= 60]
    assert len(legacy_extra) == 2, "改前默认应会把暗区 1 px 与亮区 2×2 噪点都放进检测"

    found = detect(frame, bg, cfg)
    assert len(found) == 1
    det = found[0]
    assert 49 <= det.cx <= 53 and 39 <= det.cy <= 43
    assert det.area >= 9
    # 噪点位置无任何检测。
    assert [d for d in found if d.bbox_x >= 60 or d.bbox_y >= 60] == []


def test_new_default_static_noise_sequence_has_no_false_detections() -> None:
    """静态空场噪声序列：新默认逐帧 0 误检，改前默认至少产生过一个误检。

    用 140 帧可复现低噪声（同 ``_low_sigma_mixed_background``），前
    ``bg_min_frames`` 帧建冻结背景，其余逐帧检测——无目标、偶发 1 px 亮点，
    任何检测都是误检。对应 USB 静态空场（σ_est 0.132、底灰度 3、headroom≈252）
    在 7979 帧中报出 7 个误检的形态，只是把底灰度抬高到 30、σ 放大到 0.3 以在
    小画面上稳定复现该失效模式。

    量化：本序列 120 个评估帧中旧默认累计 17 个误检（0.142/帧），新默认 0。
    """
    cfg = DetectionConfig()
    rng = np.random.default_rng(21)
    base = np.full(SHAPE, 30.0)
    frames: list[np.ndarray] = []
    for i in range(140):
        f = np.clip(np.rint(base + rng.normal(0.0, 0.3, SHAPE)), 0, 255).astype(np.uint8)
        if i >= cfg.bg_min_frames and i % 7 == 0:
            f[10, 10] = 60  # 稀疏 1 px 亮点
        frames.append(f)
    bg = build_background(frames[: cfg.bg_min_frames], cfg)
    legacy_cfg = replace(cfg, **_LEGACY_GATE)

    def false_counts(config: DetectionConfig) -> list[int]:
        return [len(detect(f, bg, config)) for f in frames[cfg.bg_min_frames :]]

    legacy = false_counts(legacy_cfg)
    new = false_counts(cfg)
    assert sum(legacy) > 0
    assert sum(new) == 0
    assert sum(new) <= sum(legacy)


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
    small = DetectionConfig(noise_area_k=0.0, min_area=1)
    assert any(8 <= det.cx <= 12 for det in detect(frame, bg, small))
    # 2026-12-18：noise_area_k 不再参与判定（面积下限改由 min_area 决定；σ² 抬升会
    # 把真机尺度目标整块滤掉），默认 min_area=2 仍拒绝 1 px 孤立点，但 4×4 连通块
    # 必须先进入检测、再交由跟踪端做持续静止判定，故此处只断言默认配置不改判大幅面。
    large = [det for det in detect(frame, bg, cfg) if 58 <= det.cx <= 78]
    assert len(large) == 1 and large[0].area >= 150
    area_floor = replace(cfg, min_area=20)
    assert all(not (8 <= det.cx <= 12) for det in detect(frame, bg, area_floor))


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

    # 孤立闪点：第 4 帧的检测在第 5 帧消失，不可能成为轨迹。闪点须落在已确认
    # 轨迹（帧2 时 cx≈52）的门控之外，否则它只是「同一目标的一帧观测」，与
    # 「孤立闪点」语义不同；默认 gate_px=40 下 48 px 距离已超门。
    flash = pipeline.analyze(_frame([(90, 80, 60)]), 4)
    assert flash.target is None and flash.confirmed == ()
    quiet = pipeline.analyze(_frame([]), 5)
    assert quiet.confirmed == () and quiet.target is None

    # 孤立闪点之后的远处弱目标：距 track1 末观测 (≈52,50) 有 65 px，且与闪点
    # (90,80) 相距极远，故帧6 只产生 tentative、不确认（确认须相邻帧 + 门控内）。
    late_mover = pipeline.analyze(_frame([(5, 5, 60)]), 6)
    assert late_mover.confirmed == () and late_mover.target is None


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
    """相邻帧平均亮度跳变判该帧无效，不重置背景；稳帧达标才请求重建。"""
    pipeline = _pipeline(exposure_stable_frames=2, dynamic_background=True)
    bg_before = pipeline.background.image.copy()
    normal = pipeline.analyze(_frame([(40, 40, 40)]), 1)
    assert normal.valid
    jumped = pipeline.analyze(_frame([], base=50), 2)
    assert not jumped.valid
    assert "曝光突变" in jumped.invalid_reason
    assert jumped.detections == () and jumped.target is None
    assert np.array_equal(pipeline.background.image, bg_before)
    assert pipeline.exposure_guard_active
    # 恢复期内的稳帧仍不产生检测，直到连续稳帧达到阈值。
    stable1 = pipeline.analyze(_frame([], base=50), 3)
    assert not stable1.valid
    assert pipeline.exposure_stable_frames == 1
    assert not pipeline.exposure_recovery_ready
    stable2 = pipeline.analyze(_frame([], base=50), 4)
    assert not stable2.valid
    assert pipeline.exposure_recovery_ready
    assert "已稳定" in stable2.invalid_reason


def test_exposure_jump_stabilizes_then_requests_background_rebuild() -> None:
    """曝光突变后连续稳帧达到阈值置恢复标志；重建背景后状态复位并恢复检测。"""
    pipeline = _pipeline(exposure_stable_frames=3, dynamic_background=True)
    jump = np.full(SHAPE, 80, np.uint8)
    prime = pipeline.analyze(np.zeros(SHAPE, np.uint8), 1)  # 首帧无上一帧不触发
    assert prime.valid

    first = pipeline.analyze(jump, 2)
    assert not first.valid
    assert pipeline.exposure_guard_active
    assert pipeline.exposure_stable_frames == 0
    assert not pipeline.exposure_recovery_ready

    second = pipeline.analyze(jump, 3)
    assert not second.valid
    assert pipeline.exposure_stable_frames == 1
    assert not pipeline.exposure_recovery_ready

    third = pipeline.analyze(jump, 4)
    assert pipeline.exposure_stable_frames == 2
    assert not pipeline.exposure_recovery_ready

    fourth = pipeline.analyze(jump, 5)
    assert pipeline.exposure_recovery_ready
    assert pipeline.exposure_stable_frames == 3
    assert "已稳定" in fourth.invalid_reason

    # 重建冻结背景后曝光保护/恢复状态复位，同一稳定画面内正例恢复检测。
    pipeline.set_background([jump.copy() for _ in range(5)])
    assert not pipeline.exposure_guard_active
    assert not pipeline.exposure_recovery_ready
    blob = jump.copy()
    blob[40:43, 20:23] = 200
    resumed = pipeline.analyze(blob, 6)
    assert resumed.valid


def test_slow_brightness_drift_does_not_invalidate_or_rebuild() -> None:
    """相邻帧平均亮度变化不超跳变门限的缓慢漂移不判无效、不重建背景。

    即使相对背景累计偏移远大于旧诊断门限 exposure_guard_mean_abs，
    旧残差统计只作诊断，不触发无效/重建（用户澄清后的新判据）。
    """
    pipeline = _pipeline(exposure_stable_frames=3)
    bg_before = pipeline.background.image.copy()
    # 每帧 +4 灰度（< exposure_jump_mean_abs=5），累计到 48（远大于诊断门限 6）。
    for index, value in enumerate(range(0, 52, 4), start=1):
        analysis = pipeline.analyze(np.full(SHAPE, value, np.uint8), index)
        assert analysis.valid, analysis.invalid_reason
        assert not pipeline.exposure_guard_active
        assert not pipeline.exposure_recovery_ready
    assert np.array_equal(pipeline.background.image, bg_before)
    assert pipeline.exposure_stable_frames == 0


def test_exposure_jump_with_unstable_frames_never_recovers() -> None:
    """相邻帧平均亮度持续抖动时不计稳帧，不会触发重建。"""
    pipeline = _pipeline()
    first = pipeline.analyze(np.zeros(SHAPE, np.uint8), 1)  # 首帧不触发
    assert first.valid
    for index in range(12):
        value = 80 if index % 2 == 0 else 100
        analysis = pipeline.analyze(
            np.full(SHAPE, value, np.uint8), index + 2
        )
        assert not analysis.valid
        assert not pipeline.exposure_recovery_ready
        assert pipeline.exposure_stable_frames == 0


def test_single_frame_brightness_spike_does_not_request_rebuild() -> None:
    """静止画面上的单帧毛刺/黑帧：跳变后亮度立即回到基线，不请求重建。

    修复前：任何一次相邻帧跳变进入恢复期后，只要连续稳帧达标就请求重建，
    即使画面已回到跳变前基线（单帧黑帧/毛刺）——UVC 静态画面因此被周期性
    误触发背景重建。修复后：恢复期内亮度回落到基线以内立即撤销恢复期。
    """
    pipeline = _pipeline(exposure_stable_frames=3)
    bg_before = pipeline.background.image.copy()
    prime = pipeline.analyze(np.full(SHAPE, 100, np.uint8), 1)
    assert prime.valid

    # 单帧黑帧（跳变 -100）。
    black = pipeline.analyze(np.zeros(SHAPE, np.uint8), 2)
    assert not black.valid
    assert pipeline.exposure_guard_active
    assert not pipeline.exposure_recovery_ready

    # 下一帧亮度回到基线：撤销恢复期，不再请求重建。
    back = pipeline.analyze(np.full(SHAPE, 100, np.uint8), 3)
    assert not pipeline.exposure_recovery_ready
    assert not pipeline.exposure_guard_active

    # 回基线的后续帧恢复有效检测，背景保持不变，始终 0 次重建请求。
    for index in range(4, 40):
        analysis = pipeline.analyze(np.full(SHAPE, 100, np.uint8), index)
        assert analysis.valid, analysis.invalid_reason
        assert not pipeline.exposure_recovery_ready
        assert not pipeline.exposure_guard_active
    assert np.array_equal(pipeline.background.image, bg_before)


def test_sustained_exposure_step_requests_single_rebuild_but_return_is_transient() -> None:
    """真实、持续的电平迁移仍请求重建一次；回到原基线属于瞬时扰动，不重建。

    - 基线 100 → 150 并稳定：恢复期达标后请求重建一次（真实曝光/照明阶跃）。
    - 之后单帧回落到基线再回升：亮度只在基线附近瞬时扰动，不重复请求重建。
    """
    pipeline = _pipeline(exposure_stable_frames=3, dynamic_background=True)
    pipeline.analyze(np.full(SHAPE, 100, np.uint8), 1)

    for index in range(2, 5):
        analysis = pipeline.analyze(np.full(SHAPE, 150, np.uint8), index)
        assert not analysis.valid
        assert not pipeline.exposure_recovery_ready
    ready = pipeline.analyze(np.full(SHAPE, 150, np.uint8), 5)
    assert pipeline.exposure_recovery_ready
    assert "已稳定" in ready.invalid_reason

    # 模拟宿主重建背景（新流水线），新电平成为新基线。
    pipeline = _pipeline(exposure_stable_frames=3, dynamic_background=True)
    pipeline.set_background([np.full(SHAPE, 150, np.uint8) for _ in range(5)])
    pipeline.analyze(np.full(SHAPE, 150, np.uint8), 6)

    # 单帧回落到原基线 100（跳变 -50），再回到 150：撤销，不重复请求重建。
    down = pipeline.analyze(np.full(SHAPE, 100, np.uint8), 7)
    assert not down.valid
    assert not pipeline.exposure_recovery_ready
    up = pipeline.analyze(np.full(SHAPE, 150, np.uint8), 8)
    assert not pipeline.exposure_recovery_ready
    assert not pipeline.exposure_guard_active
    for index in range(9, 30):
        analysis = pipeline.analyze(np.full(SHAPE, 150, np.uint8), index)
        assert analysis.valid, analysis.invalid_reason
        assert not pipeline.exposure_recovery_ready


def test_exposure_stability_config_validation() -> None:
    base = with_bg_frames(DetectionConfig(), 5)
    for kwargs in (
        {"exposure_jump_mean_abs": 0.0},
        {"exposure_jump_mean_abs": float("nan")},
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
    # 已确认轨迹速度约 2 px/帧；跳 200 px 超出 gate（默认 gate_px=40）。
    far = pipeline.analyze(_frame([(240, 40, 40)]), 3)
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
    cfg = replace(
        with_bg_frames(DetectionConfig(), 21), highlight_mask_enabled=False
    )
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
    # fps 未知（None/<=0）：回退 px/帧口径默认 (0, 40) px/帧。
    assert speed_gate_limits(cfg) == (0.0, 40.0)
    assert speed_gate_limits(cfg, 0.0) == (0.0, 40.0)
    assert speed_gate_limits(cfg, -5.0) == (0.0, 40.0)
    # fps 已知：px/s 除以 fps 换算成 px/帧；20 fps 下与默认 px/帧口径自洽（800/20）。
    assert speed_gate_limits(cfg, 20.0) == pytest.approx((0.0, 40.0))
    assert speed_gate_limits(cfg, 30.0) == pytest.approx((0.0, 800.0 / 30.0))
    assert speed_gate_limits(cfg, 40.0) == pytest.approx((0.0, 20.0))
    assert speed_gate_limits(cfg, 13.0)[1] == pytest.approx(800.0 / 13.0)


def test_displacement_gate_accepts_static_and_rejects_jump_with_fps_conversion() -> None:
    cfg = DetectionConfig()
    # 真实视频中大量真实观测相邻帧质心位移恰为 0：下限取 0 后静止配对必须通过。
    assert displacement_gate(cfg, 0.0, 0.0)
    assert displacement_gate(cfg, 0.49, 0.0)
    # 门限边界为闭区间：合位移按 hypot，恰为 40 px/帧时通过。
    assert displacement_gate(cfg, 40.0, 0.0)
    assert displacement_gate(cfg, 30.0, math.sqrt(100.0))
    assert displacement_gate(cfg, 12.5, 0.0)  # motivation 视频帧间位移 p50
    assert displacement_gate(cfg, 25.0, 0.0)  # p95
    # 过快 / 跳变拒绝（紧邻超限）。
    assert not displacement_gate(cfg, 40.01, 0.0)
    assert not displacement_gate(cfg, 30.0, 30.0)
    # 帧间隔 dt_frames 把总位移归一为每帧平均位移。
    assert displacement_gate(cfg, 80.0, 0.0, dt_frames=2)
    assert not displacement_gate(cfg, 80.1, 0.0, dt_frames=2)
    with pytest.raises(ValueError, match="dt_frames"):
        displacement_gate(cfg, 1.0, 0.0, dt_frames=0)
    # fps 给定后走 px/s 口径：200 px/帧在 20 fps 为 4000 px/s > 800 拒绝；
    # 同样的 20 px/帧在 40 fps 为 800 px/s 通过，在 80 fps 为 1600 px/s 拒绝。
    assert not displacement_gate(cfg, 200.0, 0.0, fps=20.0)
    assert displacement_gate(cfg, 20.0, 0.0, fps=40.0)
    assert not displacement_gate(cfg, 20.0, 0.0, fps=80.0)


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
    # 50 px/帧位移：20 fps 为 1000 px/s > 800 被拒；10 px/帧在 20 fps 为 200 px/s 通过。
    ok_pipeline = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    ok_pipeline.analyze(_frame([(60, 40, 40)]), 1, fps=20.0)
    ok = ok_pipeline.analyze(_frame([(70, 40, 40)]), 2, fps=20.0)
    assert ok.target is not None and ok.target.track_id == 1

    fast_pipeline = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    fast_pipeline.analyze(_frame([(60, 40, 40)]), 1, fps=20.0)
    too_fast = fast_pipeline.analyze(_frame([(110, 40, 40)]), 2, fps=20.0)
    assert too_fast.target is None

    # 同一位移在 80 fps 为 4000 px/s，同样被拒：帧率换算生效。
    fast80 = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    fast80.analyze(_frame([(60, 40, 40)]), 1, fps=80.0)
    assert fast80.analyze(_frame([(110, 40, 40)]), 2, fps=80.0).target is None

    # 不传 fps 保持旧调用可用（回退 px/帧口径，3 px/帧 < 40 通过）。
    legacy = _pipeline(seed_gate_px=100.0, gate_px=100.0)
    legacy.analyze(_frame([(60, 40, 40)]), 1)
    kept = legacy.analyze(_frame([(63, 40, 40)]), 2)
    assert kept.target is not None


# ----------------------------------------------------------------- 持续静止判定


def test_static_frames_required_seconds_conversion_and_frame_fallback() -> None:
    cfg = DetectionConfig()
    # 默认 1.0 s：60 fps → 60 帧，30 fps → 30 帧，120 fps → 120 帧（向上取整）。
    assert static_frames_required(cfg, 60.0) == 60
    assert static_frames_required(cfg, 30.0) == 30
    assert static_frames_required(cfg, 120.0) == 120
    assert static_frames_required(cfg, 13.0) == 13
    assert static_frames_required(cfg, 20.0) == 20
    # 帧率未知/非法：回退显式帧数；关闭判定返回 0。
    assert static_frames_required(cfg) == cfg.static_frames == 60
    assert static_frames_required(cfg, 0.0) == 60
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
    assert DEFAULT_CONFIG.thr == pytest.approx(0.32)
    assert DEFAULT_CONFIG.max_displacement_px == pytest.approx(40.0)
    assert DEFAULT_CONFIG.max_speed_px_s == pytest.approx(800.0)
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
    assert DEFAULT_CONFIG.min_area == 2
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
    frame[50, 10:90] = 30  # 细长拖尾（宽 80 > max_dim）
    frame[49:52, 44:47] = 160  # 亮核 3×3（明显高于拖尾、又低于 frame_bright_max=200）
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
    for index in range(1, 120):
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
    for index in range(1, 120):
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

# ---- 画面对比度增强 / 残差降噪 / 诊断日志（2026-12-18）----


def test_enhance_disabled_returns_same_object() -> None:
    # 默认关闭：返回入参本身（零拷贝），保证整条链路与原实现逐位一致。
    cfg = with_bg_frames(DetectionConfig(), 5)
    frame = _frame([(60, 40, 40)])
    assert enhance_frame(frame, cfg) is frame


def test_enhance_does_not_mutate_input_and_raises_dynamic_range() -> None:
    # 稀疏亮斑场景：CLAHE 把微弱残差摊开，动态范围不降，且原始帧不被改写。
    cfg = with_bg_frames(DetectionConfig(enhance_contrast=True), 5)
    frame = _frame([(60, 40, 40)], base=8)
    before = frame.copy()
    out = enhance_frame(frame, cfg)
    assert np.array_equal(frame, before)  # 入参未被就地修改
    assert out.dtype == np.uint8 and out.shape == frame.shape
    # 重新对中后基线应回到原始中位，绝对灰度门限口径不被均衡虚抬。
    assert abs(int(np.median(out)) - int(np.median(frame))) <= 1


def test_enhance_recenter_keeps_raw_floor_comparable() -> None:
    # 关闭重新对中时均衡会整体抬亮；开启后基线回到原位，raw_floor 仍按原口径生效。
    frame = _frame([(60, 40, 40)], base=8)
    on = enhance_frame(frame, with_bg_frames(DetectionConfig(enhance_contrast=True), 5))
    off = enhance_frame(
        frame,
        with_bg_frames(
            DetectionConfig(enhance_contrast=True, enhance_recenter=False), 5
        ),
    )
    assert abs(int(np.median(on)) - int(np.median(frame))) <= 1
    assert int(np.median(off)) >= int(np.median(frame))


def test_denoise_disabled_returns_same_object() -> None:
    cfg = with_bg_frames(DetectionConfig(), 5)
    diff = np.zeros(SHAPE, np.float32)
    assert denoise_residual(diff, cfg) is diff


def test_residual_median_rejects_target_smaller_than_kernel() -> None:
    # 5×5 中值会吞掉小于核的小目标：3×3 亮斑 D=40 降噪后不再过 raw_floor。
    # 这是「小目标场景禁用中值降噪」的硬约束，锁进测试防回退。
    cfg = with_bg_frames(DetectionConfig(), 5)
    faint = _frame([(30, 30, 40)])
    noise_bg = _noise_frames()
    bg_clean = build_background(noise_bg, cfg)
    assert len(detect(faint, bg_clean, cfg)) == 1
    med_cfg = with_bg_frames(DetectionConfig(residual_median=True), 5)
    bg_med = build_background(noise_bg, med_cfg)
    assert detect(faint, bg_med, med_cfg) == []


def test_residual_blur_keeps_large_target() -> None:
    # 3×3 盒式模糊只轻微压峰：面积数百 px 的真实亮斑仍稳定检出且质心不漂。
    cfg = with_bg_frames(DetectionConfig(), 5)
    big = np.zeros(SHAPE, np.uint8)
    big[40:52, 50:62] = 120
    blur_cfg = with_bg_frames(DetectionConfig(residual_blur=True), 5)
    bg = build_background(_noise_frames(), blur_cfg)
    found = detect(big, bg, blur_cfg)
    assert len(found) == 1
    assert abs(found[0].cx - 55.5) <= 1.5 and abs(found[0].cy - 45.5) <= 1.5


def test_debug_log_emits_one_line_per_configured_interval() -> None:
    # debug_log 开启后按 debug_log_every 打点；关闭时不产生任何 frame= 行。
    from loguru import logger

    lines: list[str] = []
    sink_id = logger.add(lambda m: lines.append(str(m)), level="DEBUG")
    try:
        on = _pipeline(debug_log=True, debug_log_every=2)
        for index in range(1, 7):
            on.analyze(_frame([(60, 40, 40)]), index, fps=20.0)
        assert len([line for line in lines if "frame=" in line]) == 3
        lines.clear()
        off = _pipeline()
        for index in range(1, 7):
            off.analyze(_frame([(60, 40, 40)]), index, fps=20.0)
        assert [line for line in lines if "frame=" in line] == []
    finally:
        logger.remove(sink_id)

def _drifting_bg_and_frame(step: float = 0.08) -> tuple:
    # 冻结背景：亮度 60、噪声 σ≈2；再来一帧整体提亮 step（模拟曝光漂移），
    # 画面不含任何目标，任何检出都只能是背景漂移造成的误检。
    rng = np.random.default_rng(7)
    cfg = with_bg_frames(DetectionConfig(), 5)
    bg_frames = [
        np.clip(np.rint(60 + rng.normal(0, 2.5, SHAPE)), 0, 255).astype(np.uint8)
        for _ in range(5)
    ]
    bg = build_background(bg_frames, cfg)
    frame = np.clip(np.rint(60 * (1.0 + step) + rng.normal(0, 2.5, SHAPE)), 0, 255).astype(np.uint8)
    return cfg, bg, frame


def test_exposure_gain_changes_raw_residual_maps() -> None:
    # 方案B（曝光增益归一化）有效性：gain 确实参与残差计算，归一后背景残差
    # 被压回 0 附近，而不归一化时整幅提亮会留下与步长同量级的残差。
    cfg, bg, frame = _drifting_bg_and_frame(0.08)
    gain = exposure_gain(frame, bg, cfg)
    assert gain > 1.0  # 提亮帧测得的增益应大于 1
    raw_on, _ = residual_maps(frame, bg, cfg, gain=gain)
    raw_off, _ = residual_maps(frame, bg, cfg, gain=1.0)
    assert not np.array_equal(raw_on, raw_off)  # 归一化不是空操作
    # 归一后中位残差显著低于不归一口径（噪声量化后 on≈0，off 与提亮步长同量级）。
    assert float(np.median(raw_on)) < float(np.median(raw_off))


def test_raw_floor_is_dominated_by_noise_sigma_and_guards_gain_benefit() -> None:
    # 方案B受系统不变式屏蔽：守卫允许的漂移 mean|I-B| ≤ exposure_guard_mean_abs，
    # 而 raw_floor_threshold ≥ noise_floor_k·σ_bg，且 raw_floor ≥ 守卫阈值，
    # 故守卫安全包络内背景残差永远压不破门限 —— B 单独无法翻转检测。
    cfg, bg, _ = _drifting_bg_and_frame(0.08)
    floor = raw_floor_threshold(bg, cfg)
    # σ_bg>0 时门限由 noise_floor_k·σ_bg 主导，且 ≥ 静态 raw_floor。
    assert bg.noise_sigma > 0
    assert floor >= cfg.noise_floor_k * bg.noise_sigma - 1e-6
    assert floor >= cfg.raw_floor
    # 不变式：静态 raw_floor 严格大于曝光守卫阈值，B 的收益在包络内不可能越过门限。
    assert cfg.raw_floor > cfg.exposure_guard_mean_abs


def test_adaptive_raw_floor_gain_rate_only_tightens() -> None:
    # 方案C（增益变化率门限收紧）：λ>0 时门限只抬不降；λ=0 退化为名义门限。
    cfg, bg, frame = _drifting_bg_and_frame(0.08)
    raw, _ = residual_maps(frame, bg, cfg, gain=exposure_gain(frame, bg, cfg))
    floor_base = adaptive_raw_floor(bg, cfg, raw, sigma_res=1.0, gain_rate=0.0)
    floor_tight = adaptive_raw_floor(bg, cfg, raw, sigma_res=1.0, gain_rate=0.01)
    assert floor_tight >= floor_base  # 只收紧
    assert floor_tight > floor_base  # 变化率显著时确有收紧量


# --------------------------------------------------------------------------- #
# 亮区/过曝区帧亮度门控（2026-12-19）
# 背景是暗底（拍背景时亮区不在场），帧里注入 ≤64 px 的亮/饱和小块——正是
# ``bg_bright_max`` 只看背景时漏掉、会被报成目标的真实故障形态。
# --------------------------------------------------------------------------- #
_BRIGHT_SHAPE = (96, 120)


def _dark_bg_cfg() -> tuple:
    cfg = with_bg_frames(DetectionConfig(), 5)
    bg = build_background(_noise_frames(shape=_BRIGHT_SHAPE, value=3), cfg)
    return cfg, bg


def _bright_frame(value: int, half: int, soft: int = 0) -> np.ndarray:
    """暗底 + 以 (48,60) 为中心的一块亮方块（边长 2·half+1，可带 soft 软边）。"""
    img = np.full(_BRIGHT_SHAPE, 3, np.uint8)
    cx, cy = 60, 48
    rr = half + soft
    ys, xs = np.mgrid[cy - rr : cy + rr + 1, cx - rr : cx + rr + 1]
    d = np.maximum(np.abs(xs - cx), np.abs(ys - cy))
    block = np.full_like(d, value, dtype=np.int16)
    if soft > 0:
        base = img[cy - rr : cy + rr + 1, cx - rr : cx + rr + 1].astype(np.int16)
        frac = np.clip((rr - d) / (soft + 1.0), 0.0, 1.0)
        block = np.where(d <= half, value, np.round(base + frac * (value - base)))
        block = np.clip(block, 0, 255).astype(np.uint8)
    else:
        block = np.where(d <= half, value, img[cy - rr : cy + rr + 1, cx - rr : cx + rr + 1]).astype(np.uint8)
    img[cy - rr : cy + rr + 1, cx - rr : cx + rr + 1] = block
    return img


def _dark_bg_with_mosquito(peak: int = 60) -> np.ndarray:
    """暗底 + 9×9 高斯亮点（真目标，帧峰值约 60，非饱和）。"""
    img = np.full(_BRIGHT_SHAPE, 3, np.uint8)
    cx, cy, r, sig = 60, 48, 4, 1.8
    for yy in range(cy - r, cy + r + 1):
        for xx in range(cx - r, cx + r + 1):
            v = int(round(math.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2)) / (2 * sig * sig)) * peak))
            img[yy, xx] = max(int(img[yy, xx]), v)
    return img


@pytest.mark.parametrize("value", [200, 230, 245, 255])
def test_bright_block_not_in_background_is_rejected(value: int) -> None:
    # 亮块不在背景里：bg 处暗 → headroom≈252 使残差很大；改前会被报成目标。
    cfg, bg = _dark_bg_cfg()
    frame = _bright_frame(value, half=4)
    assert detect(frame, bg, cfg) == [], f"帧 {value} 的亮块不应检出"


@pytest.mark.parametrize("half,soft", [(2, 0), (4, 0), (6, 4), (10, 0)])
def test_bright_block_various_sizes_rejected(half: int, soft: int) -> None:
    # 5–25 px 各样尺寸/软硬边：全部拒掉。
    cfg, bg = _dark_bg_cfg()
    frame = _bright_frame(255, half=half, soft=soft)
    assert detect(frame, bg, cfg) == []


def test_ablation_disabling_frame_bright_max_restores_false_positive() -> None:
    # 关掉帧亮度门控（frame_bright_max=255 且不触发饱和占比）后，同一块 200 亮块
    # 又会被报成目标——证明这条门控是它被判掉的原因，而不是别的偶然因素。
    cfg, bg = _dark_bg_cfg()
    off = replace(cfg, frame_bright_max=255, frame_saturated_frac=1.01)
    frame = _bright_frame(200, half=4)
    assert detect(frame, bg, off) != []  # 门控关掉 → 误检复现
    assert detect(frame, bg, cfg) == []  # 门控在 → 0 误检


def test_real_mosquito_on_dark_background_still_detected() -> None:
    # 真目标（暗底散射亮点，峰值~60，远低于 frame_bright_max=200）不得被误伤。
    cfg, bg = _dark_bg_cfg()
    found = detect(_dark_bg_with_mosquito(), bg, cfg)
    assert len(found) == 1
    det = found[0]
    assert 55 <= det.cx <= 65 and 43 <= det.cy <= 53


def test_mosquito_next_to_saturated_block_still_detected() -> None:
    # 饱和块紧邻蚊虫：块本身被拒，蚊虫照常检出（两者不连通、各自成域）。
    cfg, bg = _dark_bg_cfg()
    frame = _bright_frame(255, half=4)  # 块中心 (60,48)
    # 蚊虫放在块右外侧、独立成域（相隔 ≥3 px 空隙）
    cx, cy, r, sig = 78, 48, 4, 1.8
    for yy in range(cy - r, cy + r + 1):
        for xx in range(cx - r, cx + r + 1):
            v = int(round(math.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2)) / (2 * sig * sig)) * 60))
            frame[yy, xx] = max(int(frame[yy, xx]), v)
    found = detect(frame, bg, cfg)
    assert len(found) == 1, f"应只剩蚊虫一个检测，实际 {[(d.cx, d.cy) for d in found]}"
    assert 73 <= found[0].cx <= 83


def test_frame_is_bright_helper() -> None:
    from ao_shaping.gui.mosquito_tracker.detector import _frame_is_bright

    cfg = DetectionConfig()
    comp = np.ones((5, 5), dtype=bool)
    dark = np.full((5, 5), 40, np.uint8)
    assert not _frame_is_bright(dark, comp, cfg)
    bright = np.full((5, 5), 200, np.uint8)
    assert _frame_is_bright(bright, comp, cfg)  # 达到 frame_bright_max
    # 只验证饱和占比判据：把 frame_bright_max 放到 255，单靠饱和占比分辨。
    cfg_sat = DetectionConfig(frame_bright_max=255, saturated_gray=250, frame_saturated_frac=0.25)
    partial = np.full((5, 5), 100, np.uint8)
    partial[0, 0] = 255  # 1/25=4% 饱和 < 25%
    assert not _frame_is_bright(partial, comp, cfg_sat)
    mostly = np.full((5, 5), 255, np.uint8)
    mostly[0, 0] = 100  # 96% 饱和 >= 25%
    assert _frame_is_bright(mostly, comp, cfg_sat)


def test_default_switches_keep_legacy_floor_behaviour() -> None:
    """默认开关全开时与改动前逐位一致；显式关闭后跳过对应计算。"""
    from ao_shaping.gui.mosquito_tracker.detector import anomaly_floor

    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    assert all(
        getattr(cfg, name)
        for name in (
            "noise_floor_enabled",
            "residual_sigma_enabled",
            "gain_rate_enabled",
            "anomaly_floor_enabled",
            "bg_bright_enabled",
            "frame_bright_enabled",
            "frame_saturated_enabled",
            "texture_gate_enabled",
            "core_relocate_enabled",
            "exposure_jump_recovery_enabled",
        )
    )
    bg = replace(build_background(_noise_frames(value=10), cfg), noise_sigma=3.0)
    raw = np.full(SHAPE, 20.0, dtype=np.float32)
    assert raw_floor_threshold(bg, cfg) == pytest.approx(8.0 * 3.0)
    default_floor = adaptive_raw_floor(bg, cfg, raw, sigma_res=2.0, gain_rate=0.1)
    assert default_floor == pytest.approx(8.0 * 3.0 * (1.0 + 60.0 * 0.1))
    legacy = replace(
        cfg,
        noise_floor_enabled=False,
        gain_rate_enabled=False,
        anomaly_floor_enabled=False,
    )
    assert raw_floor_threshold(bg, legacy) == 8.0
    assert adaptive_raw_floor(
        bg, legacy, raw, sigma_res=2.0, gain_rate=0.1
    ) == 8.0
    assert anomaly_floor(raw, 2.0, cfg) is not None
    assert anomaly_floor(raw, 2.0, replace(cfg, anomaly_floor_enabled=False)) is None


def test_switch_off_skips_core_relocation_and_frame_gate() -> None:
    from ao_shaping.gui.mosquito_tracker.detector import _frame_is_bright

    cfg = with_bg_frames(
        DetectionConfig(core_frac=0.5, core_relocate_enabled=False), 5
    )
    bg = build_background(_noise_frames(), cfg)
    frame = np.zeros(SHAPE, np.uint8)
    frame[50, 10:90] = 40
    frame[49:52, 44:47] = 160
    assert detect(frame, bg, cfg) == []
    # 同一帧在核心重定位开启时仍能取回亮核（确认该帧确实走核心分支）。
    assert detect(frame, bg, replace(cfg, core_relocate_enabled=True))
    # 帧门控关闭后亮区/饱和占比都不再拒绝连通域。
    gate_cfg = replace(cfg, frame_bright_enabled=False, frame_saturated_enabled=False)
    bright = np.full((5, 5), 255, np.uint8)
    assert _frame_is_bright(bright, np.ones((5, 5), bool), cfg)
    assert not _frame_is_bright(bright, np.ones((5, 5), bool), gate_cfg)
    bg_cfg = replace(cfg, bg_bright_enabled=False)
    assert bg_cfg.bg_bright_max == cfg.bg_bright_max


def test_exposure_jump_recovery_switch_off_never_enters_recovery() -> None:
    """关闭恢复开关后亮度跳变不判无效、不累计稳帧、不请求重建。"""
    pipeline = _pipeline(
        exposure_stable_frames=2, exposure_jump_recovery_enabled=False
    )
    assert pipeline.analyze(np.zeros(SHAPE, np.uint8), 1).valid
    jumped = pipeline.analyze(np.full(SHAPE, 80, np.uint8), 2)
    assert jumped.valid
    assert not pipeline.exposure_guard_active
    assert pipeline.exposure_stable_frames == 0
    assert not pipeline.exposure_recovery_ready
    # 同一跳变在开关打开时仍按原语义判无效。
    enabled = _pipeline(exposure_stable_frames=2)
    enabled.analyze(np.zeros(SHAPE, np.uint8), 1)
    assert not enabled.analyze(np.full(SHAPE, 80, np.uint8), 2).valid
    assert enabled.exposure_guard_active


def test_residual_sigma_switch_off_keeps_sigma_zero() -> None:
    """关闭残差时间噪声统计后 σ_res 恒为 0，不受残差历史影响。"""
    pipeline = _pipeline(residual_sigma_enabled=False)
    frame = _frame([(40, 40, 40)])
    pipeline.analyze(frame, 1)
    pipeline.analyze(frame, 2)
    assert pipeline._sigma_res == 0.0
    enabled = _pipeline()
    enabled.analyze(frame, 1)
    enabled.analyze(frame, 2)
    assert enabled._sigma_res >= DEFAULT_CONFIG.residual_sigma_min


def test_bright_scene_gate_validation_bounds() -> None:
    with pytest.raises(ValueError, match="frame_bright_max"):
        DetectionConfig(frame_bright_max=300).validate()
    with pytest.raises(ValueError, match="saturated_gray"):
        DetectionConfig(saturated_gray=-1).validate()
    with pytest.raises(ValueError, match="frame_saturated_frac"):
        DetectionConfig(frame_saturated_frac=1.5).validate()
    # 合法边界不抛。
    DetectionConfig(frame_bright_max=200, saturated_gray=250, frame_saturated_frac=0.25).validate()


# --------------------------------------------------------------------------- #
# 静态反光/纹理背景门控 + 暗场曝光增益估计（2026-12-19）
# UVC 静态实验室画面：冻结背景上的金属导轨/标签高纹理结构在相邻帧间只抖动
# 1–2 灰度，旧门限仍报出上千个连通域；同时暗场中位灰度只有 6/7/8 三个量化值，
# 中值比会把增益估成 0.857/1.143/1.333，反而放大这些静态结构。
# --------------------------------------------------------------------------- #
def _texture_gate_cfg() -> DetectionConfig:
    return with_bg_frames(DetectionConfig(), 5)


def test_static_high_gradient_reflection_rejected_by_texture_gate() -> None:
    """低 std 高梯度的细亮线反光：旧门限放行，纹理门控拒掉。"""
    cfg = _texture_gate_cfg()
    bg_img = np.full(SHAPE, 40, np.uint8)
    bg_img[48:50, 40:80] = 120  # 细亮线：局部 std 低、Sobel 梯度高
    bg = build_background([bg_img] * 5, cfg)
    frame = bg_img.copy()
    frame[48:50, 40:80] = 150  # 反光 +30：bg_max=120<240、frame_max=150<200
    legacy = detect(frame, bg, replace(cfg, texture_gate_enabled=False))
    assert len(legacy) == 1, f"旧口径应报出该反光，实际 {legacy}"
    assert detect(frame, bg, cfg) == []


def test_real_target_on_textured_background_survives_texture_gate() -> None:
    """纹理背景上 3×3 真目标（峰值 +90）必须仍能检出。"""
    cfg = _texture_gate_cfg()
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    tex = 40 + 8 * np.sin(xx / 12.0) + 5.6 * np.sin(yy / 15.6)
    bg_img = np.clip(np.rint(tex), 0, 255).astype(np.uint8)
    bg = build_background([bg_img] * 5, cfg)
    frame = bg_img.copy()
    frame[47:50, 58:61] = np.clip(frame[47:50, 58:61].astype(np.int16) + 90, 0, 255).astype(np.uint8)
    found = detect(frame, bg, cfg)
    assert len(found) == 1, f"真目标被纹理门控误杀：{found}"
    assert 57 <= found[0].cx <= 61 and 46 <= found[0].cy <= 50


def test_detect_from_criteria_applies_texture_gate() -> None:
    """热路径 detect_from_criteria 与 detect 判定一致；未传 raw 时补算峰值也一致。"""
    from ao_shaping.gui.mosquito_tracker.detector import (
        detect_from_criteria,
        detection_criteria,
    )

    cfg = _texture_gate_cfg()
    bg_img = np.full(SHAPE, 40, np.uint8)
    bg_img[48:50, 40:80] = 120
    bg = build_background([bg_img] * 5, cfg)
    frame = bg_img.copy()
    frame[48:50, 40:80] = 150
    gain = exposure_gain(frame, bg, cfg)
    mask, raw, enhanced = detection_criteria(frame, bg, cfg, gain=gain)
    assert detect_from_criteria(mask, frame, enhanced, bg, cfg, raw=raw, gain=gain) == []
    assert detect_from_criteria(mask, frame, enhanced, bg, cfg, gain=gain) == []
    legacy = replace(cfg, texture_gate_enabled=False)
    assert len(detect_from_criteria(mask, frame, enhanced, bg, legacy, raw=raw, gain=gain)) == 1


def test_exposure_gain_ignores_dark_quantization_jitter() -> None:
    """暗场中位灰度在 6/7/8 间跳动时增益稳定在 1，亮区变化仍能驱动增益。"""
    cfg = _texture_gate_cfg()
    bg_img = np.full(SHAPE, 6, np.uint8)
    bg_img[30:66, 30:90] = 200
    bg = build_background([bg_img] * 5, cfg)
    for dark in (6, 7, 8):
        frame = bg_img.copy()
        frame[bg_img == 6] = dark
        assert exposure_gain(frame, bg, cfg) == pytest.approx(1.0, abs=0.01)
    # 旧中值比在同一数据上会从 1.0 跳到 7/6=1.167。
    assert 7 / 6 > 1.1
    brighter = bg_img.copy()
    brighter[30:66, 30:90] = 220
    assert exposure_gain(brighter, bg, cfg) > 1.05


def test_texture_gate_config_defaults_and_validation() -> None:
    cfg = DetectionConfig()
    assert cfg.texture_gate_enabled
    assert cfg.texture_min_ratio == 3.0
    assert cfg.texture_pad == 7
    with pytest.raises(ValueError, match="texture_min_ratio"):
        DetectionConfig(texture_min_ratio=-1.0).validate()
    with pytest.raises(ValueError, match="texture_pad"):
        DetectionConfig(texture_pad=-1).validate()


# ------------------------------------------------------- 可选算子分支接入
def test_optional_branch_defaults_and_validation() -> None:
    """五个新分支默认关闭/选原路径，非法布尔与模式取值都必须被拒绝。"""
    cfg = DetectionConfig()
    assert cfg.spot_detector_enabled is False
    assert cfg.scene_background_mode == "legacy"
    assert cfg.scene_analysis_enabled is False
    assert cfg.association_mode == "greedy"
    assert cfg.foreign_tracker_enabled is False
    for name in (
        "spot_detector_enabled",
        "scene_analysis_enabled",
        "foreign_tracker_enabled",
    ):
        with pytest.raises(ValueError, match="必须是布尔值"):
            replace(cfg, **{name: "yes"}).validate()
    with pytest.raises(ValueError, match="scene_background_mode"):
        replace(cfg, scene_background_mode="bogus").validate()
    with pytest.raises(ValueError, match="association_mode"):
        replace(cfg, association_mode="bogus").validate()


def test_optional_branches_off_are_framewise_equivalent() -> None:
    """显式关闭全部新分支时，逐帧检测/确认/目标与默认路径完全一致。"""
    frames = [_frame([(48 + i, 50, 40)]) for i in range(4)]
    baseline = _pipeline()
    explicit = _pipeline(
        spot_detector_enabled=False,
        scene_background_mode="legacy",
        scene_analysis_enabled=False,
        association_mode="greedy",
        foreign_tracker_enabled=False,
    )
    for index, frame in enumerate(frames, 1):
        old = baseline.analyze(frame, index)
        new = explicit.analyze(frame, index)
        assert new.detections == old.detections
        assert new.confirmed == old.confirmed
        assert new.target_as_dict() == old.target_as_dict()
        assert new.scene_spot_count == old.scene_spot_count == 0
        assert new.local_added == old.local_added == 0
        assert new.foreign_alerts == old.foreign_alerts == ()
        assert baseline.last_association_shift == (0.0, 0.0)
        assert explicit.last_association_shift == (0.0, 0.0)


def test_spot_detector_branch_filters_existing_detections(monkeypatch) -> None:
    """光斑复核开启后只过滤既有候选；关闭时原列表逐对象不变。"""
    from ao_shaping.gui.mosquito_tracker import detector as detector_module

    monkeypatch.setattr(
        detector_module.SpotDetector,
        "detect",
        lambda self, frame, foreground_mask=None: [],
    )
    cfg = with_bg_frames(DetectionConfig(), 5)
    detections = [_det(50.0, 50.0)]
    mask = np.zeros(SHAPE, dtype=np.uint8)
    assert detector_module._spot_detector_filter(detections, mask, mask, cfg) is detections
    enabled = replace(cfg, spot_detector_enabled=True)
    assert detector_module._spot_detector_filter(detections, mask, mask, enabled) == []


def test_scene_background_branch_gates_detections(monkeypatch) -> None:
    """可选背景分支在前台有效时按位置门控检测；legacy 不做任何额外计算。"""
    legacy = _pipeline()
    assert legacy.scene_background_mode == "legacy"
    assert legacy.scene_background_jump_events == 0

    pipeline = _pipeline(scene_background_mode="mean")
    assert pipeline.scene_background_mode == "mean"

    frame = _frame([(50, 50, 40)])
    fg = np.zeros(SHAPE, dtype=np.uint8)
    fg[0, 0] = 255
    monkeypatch.setattr(pipeline._scene_background, "apply", lambda _frame, **_kwargs: fg)
    analysis = pipeline.analyze(frame, 1)
    assert analysis.detections == ()
    assert legacy.analyze(frame, 1).detections != ()


def test_scene_analysis_branch_adds_local_spots(monkeypatch) -> None:
    """局部补检开启后把新增光斑作为候选追加，并记录补检数量。"""
    from ao_shaping.gui.mosquito_tracker.scene_analysis import SceneAnalysisResult
    from ao_shaping.gui.mosquito_tracker.spot_detector import Spot

    pipeline = _pipeline(scene_analysis_enabled=True)
    result = SceneAnalysisResult(
        spots=[Spot(x=70.0, y=70.0, area=9.0, bbox=(69, 69, 3, 3), score=0.5)],
        foreign=[],
        objects=[],
        mask=np.zeros(SHAPE, dtype=np.uint8),
        spot_mask=np.zeros(SHAPE, dtype=np.uint8),
        local_added=1,
        labeled=None,
    )
    monkeypatch.setattr(pipeline._scene_analyzer, "detect", lambda *args, **kwargs: result)
    analysis = pipeline.analyze(_frame([(50, 50, 40)]), 1)
    assert analysis.local_added == 1
    assert analysis.scene_spot_count == 1
    assert len(analysis.detections) == 2
    assert any(abs(det.cx - 70.0) < 1.0 for det in analysis.detections)


def test_association_branches_keep_hard_gates_and_real_observations(
    monkeypatch,
) -> None:
    """全局关联/抖动补偿只改配对与门控，预测坐标不写观测，硬门限仍生效。"""
    from ao_shaping.gui.mosquito_tracker import detector as detector_module

    cfg = with_bg_frames(DetectionConfig(), 5)
    global_cfg = replace(cfg, association_mode="global")
    tracker = Tracker(global_cfg)
    assert tracker.step(1, [_det(50.0, 50.0)]) == []  # 首帧只建种子
    second = tracker.step(2, [_det(70.0, 50.0)])
    assert sorted(obs.frame_index for obs in second) == [1, 2]
    current = [obs for obs in second if obs.frame_index == 2]
    assert len(current) == 1
    assert current[0].cx == 70.0 and current[0].cy == 50.0
    assert tracker.step(3, [_det(200.0, 50.0)]) == []

    monkeypatch.setattr(
        detector_module,
        "estimate_global_translation",
        lambda prev, curr: (5.0, 0.0),
    )
    shake = _pipeline(association_mode="shake")
    shake.analyze(_frame([(50, 50, 40)]), 1)
    shake.analyze(_frame([(52, 50, 40)]), 2)
    assert shake.last_association_shift == (5.0, 0.0)
    assert _pipeline().last_association_shift == (0.0, 0.0)


def test_foreign_tracker_branch_confirms_repeated_candidates(monkeypatch) -> None:
    """异物通道连续五帧确认后只告警一次，且不写点目标轨迹。"""
    from ao_shaping.gui.mosquito_tracker.scene_analysis import (
        ForegroundObject,
        SceneAnalysisResult,
    )

    pipeline = _pipeline(foreign_tracker_enabled=True)
    foreign = ForegroundObject(
        bbox=(10, 10, 40, 40),
        area=1600.0,
        cx=30.0,
        cy=30.0,
        peak=120.0,
        mean=90.0,
        circularity=0.8,
        kind="foreign",
    )
    result = SceneAnalysisResult(
        spots=[],
        foreign=[foreign],
        objects=[foreign],
        mask=np.zeros(SHAPE, dtype=np.uint8),
        spot_mask=np.zeros(SHAPE, dtype=np.uint8),
        local_added=0,
        labeled=None,
    )
    monkeypatch.setattr(pipeline._scene_analyzer, "detect", lambda *args, **kwargs: result)
    alert_counts: list[int] = []
    for index in range(1, 6):
        analysis = pipeline.analyze(_frame([]), index)
        alert_counts.append(len(analysis.foreign_alerts))
        assert analysis.detections == ()
        assert analysis.target is None
    assert alert_counts == [0, 0, 0, 0, 1]


def test_stage_timing_off_by_default_and_none() -> None:
    """阶段计时默认关闭：不返回耗时，也不改变判定结果。"""
    pipeline = _pipeline()
    analysis = pipeline.analyze(_frame([(20, 20, 200)]), 0)
    assert analysis.stage_ms is None
    assert pipeline.stage_ms is None


def test_stage_timing_collects_per_stage_ms_when_enabled() -> None:
    """开启后逐段收集毫秒耗时，脚本可直接读 ``pipeline.stage_ms``。"""
    pipeline = _pipeline(stage_timing=True)
    analysis = pipeline.analyze(_frame([(20, 20, 200)]), 0)
    assert analysis.stage_ms is not None
    assert {
        "background",
        "enhance",
        "criteria",
        "detect",
        "track",
        "total",
    } <= set(analysis.stage_ms)
    assert all(value >= 0.0 for value in analysis.stage_ms.values())
    assert analysis.stage_ms["total"] >= analysis.stage_ms["criteria"]
    assert pipeline.stage_ms == analysis.stage_ms
    # 返回的是副本：外部改动不影响内部状态。
    pipeline.stage_ms["total"] = -1.0  # type: ignore[index]
    assert pipeline.stage_ms["total"] >= 0.0  # type: ignore[index]


def test_stage_timing_invalid_early_return_still_reports() -> None:
    """曝光恢复期的无效帧早退也带上已有的阶段耗时（不丢计时）。"""
    pipeline = _pipeline(stage_timing=True)
    pipeline.analyze(np.full(SHAPE, 0, np.uint8), 0)
    analysis = pipeline.analyze(np.full(SHAPE, 200, np.uint8), 1)
    assert analysis.valid is False
    assert analysis.stage_ms is not None
    assert "background" in analysis.stage_ms


def _highlight_preroll(value: int = 250, count: int = 5) -> list[np.ndarray]:
    """5 帧暗背景，仅首帧局部近过曝（灰度 250）以模拟建背景时的强反光。"""
    frames = _noise_frames(count)
    frames[0][35:39, 50:54] = value
    return frames


def test_near_highlight_region_is_masked_and_excluded_from_detection() -> None:
    """建背景阶段检出近过曝核心与光晕，掩膜区不参与背景估计，也不产生检测。"""
    from ao_shaping.gui.mosquito_tracker.detector import (
        DynamicBackgroundWindow,
        highlight_stats_from_frames,
    )

    # 关闭运行期帧亮度/饱和门控，确保抑制只来自建背景阶段的近过曝掩膜。
    cfg = with_bg_frames(
        replace(
            DEFAULT_CONFIG,
            frame_bright_enabled=False,
            frame_saturated_enabled=False,
        ),
        5,
    )
    frames = _highlight_preroll()
    bg = build_background(frames, cfg)
    # 核心 [35:39, 50:54] 外扩 2 px 后覆盖 [33:41, 48:56]。
    assert bool(bg.highlight_mask[33:41, 48:56].all())
    assert not bool(bg.supported[35:39, 50:54].any())
    assert np.all(bg.image[35:39, 50:54] == 0)
    near, core, mask = highlight_stats_from_frames(np.stack(frames, axis=-1), cfg)
    assert int(near[36, 51]) == 1
    assert bool(core[36, 51]) and bool(mask[34, 49])

    frame = _frame([(20, 20, 60)])
    frame[35:39, 50:54] = 245
    ablation_cfg = replace(cfg, highlight_mask_enabled=False)
    bg_off = build_background(frames, ablation_cfg)
    off_dets = detect(frame, bg_off, ablation_cfg)
    assert any(35 <= d.cy <= 38 and 50 <= d.cx <= 53 for d in off_dets), (
        "关闭掩膜时近过曝块应产生检测，证明抑制确由掩膜带来"
    )

    pipeline = DetectorPipeline(cfg)
    pipeline.adopt_background(bg)
    analysis = pipeline.analyze(frame, 1, want_processed=True)
    assert analysis.valid is True
    assert any(19 <= d.cy <= 23 and 19 <= d.cx <= 23 for d in analysis.detections), (
        "非过曝区域的真实目标仍应正常检出"
    )
    assert not any(33 <= d.cy <= 40 and 48 <= d.cx <= 55 for d in analysis.detections)
    assert analysis.processed is not None
    assert not bool(analysis.processed[33:41, 48:56].any())

    # 动态背景重建重算掩膜：新窗口含高光则掩膜出现，窗口恢复干净则掩膜消失。
    dyn_pipeline = DetectorPipeline(replace(cfg, dynamic_background=True))
    dyn_pipeline.adopt_background(bg)
    window = DynamicBackgroundWindow(SHAPE, 5)
    for item in frames:
        window.add(item)
    dynamic_bg = window.build(cfg)
    assert bool(dynamic_bg.highlight_mask[33:41, 48:56].all())
    dyn_pipeline.adopt_dynamic_background(dynamic_bg)
    masked = dyn_pipeline.analyze(frame, 2, want_processed=True)
    assert not any(33 <= d.cy <= 40 and 48 <= d.cx <= 55 for d in masked.detections)
    assert masked.processed is not None
    assert not bool(masked.processed[33:41, 48:56].any())

    window.clear()
    for item in _noise_frames(5):
        window.add(item)
    clean_bg = window.build(cfg)
    assert clean_bg.highlight_mask is not None
    assert not bool(clean_bg.highlight_mask.any())
    dyn_pipeline.adopt_dynamic_background(clean_bg)
    restored = dyn_pipeline.analyze(frame, 3, want_processed=True)
    assert restored.processed is not None
    assert bool(restored.processed[35:39, 50:54].any())


def test_highlight_reconfigure_preserves_or_invalidates_background() -> None:
    frames = _noise_frames(5, value=12)
    frames[0][:, :80] = 240
    pipeline = _pipeline(frames)
    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    pipeline.apply_config(replace(cfg, thr=0.2))
    bg = pipeline.background
    assert bg is not None and bg.highlight_mask[:, :82].all()
    assert not bg.image[:, :82].any()
    assert bg.noise_sigma == 0 and bg.stats_p1_p50_p99 == (12, 12, 12)
    frame = frames[0].copy()
    _, raw = detect(frame, bg, cfg, return_maps=True)
    assert not raw.any()
    assert pipeline.analyze(frames[1], 0).valid
    result = pipeline.analyze(frame, 1, want_processed=True)
    assert result.valid and not result.detections and not result.processed.any()
    assert np.array_equal(frame, frames[0])
    pipeline.apply_config(replace(cfg, highlight_gray=241))
    assert pipeline.background is None
    pipeline.set_background(frames)
    assert not pipeline.background.highlight_mask.any()


def test_highlight_mask_rule_is_configurable_and_serializable() -> None:
    """掩膜规则/阈值可配置，默认值与自定义值均可通过 JSON 序列化与 validate。"""
    from ao_shaping.gui.mosquito_tracker.detector import (
        highlight_stats_from_frames,
    )

    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    frames = _highlight_preroll()
    stack = np.stack(frames, axis=-1)
    # 首帧仅 1/5 帧近过曝：默认任意一帧即掩掉；占比下限 0.4 则要求 >=2 帧。
    _, _, default_mask = highlight_stats_from_frames(stack, cfg)
    assert bool(default_mask[36, 51])
    strict = replace(cfg, highlight_frame_frac=0.4)
    _, _, strict_mask = highlight_stats_from_frames(stack, strict)
    assert not bool(strict_mask.any())
    # 外扩半径 0 只保留核心；阈值升高后 250 不再命中。
    no_dilate = replace(cfg, highlight_dilate=0)
    _, _, core_only = highlight_stats_from_frames(stack, no_dilate)
    assert bool(core_only[36, 51]) and not bool(core_only[34, 49])
    higher = replace(cfg, highlight_gray=251)
    _, _, none_mask = highlight_stats_from_frames(stack, higher)
    assert not bool(none_mask.any())

    custom = replace(
        cfg,
        highlight_mask_enabled=False,
        highlight_gray=235,
        highlight_frame_frac=0.5,
        highlight_dilate=4,
    )
    custom.validate()
    restored = DetectionConfig(**json.loads(json.dumps(asdict(custom))))
    restored.validate()
    assert asdict(restored) == asdict(custom)
    for field, bad in (
        ("highlight_mask_enabled", 1),
        ("highlight_gray", 256),
        ("highlight_frame_frac", 1.01),
        ("highlight_dilate", -1),
    ):
        with pytest.raises(ValueError, match=field):
            replace(cfg, **{field: bad}).validate()


def test_exclude_mask_blocks_selective_mean_update_and_foreground() -> None:
    """近过曝掩膜区既不更新背景模型，也不做前景输出；非掩膜区正常检出。"""
    cfg = SceneBackgroundConfig(
        mode="mean",
        fixed_camera=False,
        jump_threshold=0.0,
        jump_std_threshold=0.0,
        alpha=0.5,
        fast_alpha=0.8,
        diff_gate=10.0,
        update_gate=20.0,
        stable_frames=3,
        morph_kernel=0,
        min_fg_area=0,
    )
    engine = SelectiveMeanBackground(cfg)
    base = np.full((24, 24), 100, np.uint8)
    for _ in range(3):
        engine.apply(base)
    slow = engine.background_image
    assert slow is not None
    assert np.allclose(slow, 100.0)

    exclude = np.zeros(base.shape, dtype=bool)
    exclude[8:12, 8:12] = True
    frame = base.copy()
    frame[8:12, 8:12] = 255
    frame[2:4, 2:4] = 180
    out = engine.apply(frame, exclude_mask=exclude)
    assert not bool(out[8:12, 8:12].any())
    assert bool(out[2:4, 2:4].all())
    assert np.allclose(slow[8:12, 8:12], 100.0)


def test_mog2_exclude_mask_blocks_learning_and_foreground() -> None:
    """MOG2 分支的近过曝掩膜区不学习、不输出前景。"""
    cfg = SceneBackgroundConfig(
        mode="mog2",
        detect_shadows=False,
        learning_rate=0.5,
        morph_kernel=0,
        min_fg_area=0,
    )
    mog = Mog2Background(cfg)
    base = np.full((32, 32), 50, np.uint8)
    for _ in range(5):
        mog.apply(base)
    before = mog.background_image
    assert before is not None
    before_copy = before.copy()

    exclude = np.zeros(base.shape, dtype=bool)
    exclude[8:12, 8:12] = True
    frame = base.copy()
    frame[8:12, 8:12] = 255
    frame[2:4, 2:4] = 180
    out = mog.apply(frame, exclude_mask=exclude)
    assert not bool(out[8:12, 8:12].any())
    assert bool(out[2:4, 2:4].any())
    after = mog.background_image
    assert after is not None
    assert np.allclose(after[8:12, 8:12], before_copy[8:12, 8:12], atol=1.0)


def test_canonical_labels_match_old_relabel_order() -> None:
    """跳过全图标签重排后，候选遍历顺序仍与旧版首像素重排逐位一致。"""
    rng = np.random.default_rng(20261223)
    for connectivity in (4, 8):
        for shape in ((9, 11), (65, 81), (512, 640)):
            for density in (0.0001, 0.03, 0.55):
                mask = (rng.random(shape) < density).astype(np.uint8)
                count, labels, stats, _ = cv2.connectedComponentsWithStats(
                    mask, connectivity=connectivity, ltype=cv2.CV_32S
                )
                first = np.full(count, labels.size + 1, dtype=np.int64)
                np.minimum.at(first, labels.ravel(), np.arange(labels.size, dtype=np.int64))
                old = np.argsort(first[1:]) + 1
                assert np.array_equal(
                    _canonical_labels(mask, labels), old
                ), (connectivity, shape, density)



def test_texture_gate_std_early_exit_matches_full_scale() -> None:
    """std 早判与完整 max(std, grad_p90) 尺度逐点等价（含空 patch 与边界等号）。"""
    from ao_shaping.gui.mosquito_tracker import detector as detector_mod

    cfg = replace(_texture_gate_cfg(), texture_min_ratio=3.0, texture_pad=7)
    bg_img = np.full(SHAPE, 40, np.uint8)
    bg_img[48:50, 40:80] = 120  # 低 std 高梯度细亮线
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    bg_img[10:30, 10:40] = np.clip(
        40 + 20 * np.sin(xx[10:30, 10:40] / 3.0), 0, 255
    ).astype(np.uint8)
    bg = build_background([bg_img] * 5, cfg)
    bboxes = [
        (40, 48, 40, 2),  # 细亮线：梯度项主导
        (10, 10, 30, 20),  # 纹理块：std 项主导
        (0, 0, 1, 1),
        (500, 500, 4, 4),  # 越界：空 patch
    ]
    for bbox in bboxes:
        scale = detector_mod._background_texture_scale(
            bg, bbox, int(cfg.texture_pad), cfg
        )
        assert math.isfinite(scale)
        boundary = cfg.texture_min_ratio * (scale + 1.0)
        for peak in (-1.0, 0.0, boundary - 1e-6, boundary, boundary + 1e-6, 50.0, 1000.0):
            expected = float(peak) < boundary
            actual = detector_mod._blocked_by_background_texture(bg, bbox, peak, cfg)
            assert actual == expected, (bbox, peak, actual, expected)


def test_texture_gate_nonfinite_peak_matches_full_scale() -> None:
    """NaN/±Inf 峰值与完整尺度判定一致（比较恒假/恒真均不抛异常）。"""
    from ao_shaping.gui.mosquito_tracker import detector as detector_mod

    cfg = replace(_texture_gate_cfg(), texture_min_ratio=3.0, texture_pad=4)
    bg_img = np.full(SHAPE, 40, np.uint8)
    bg_img[20:22, 20:60] = 120
    bg = build_background([bg_img] * 5, cfg)
    bbox = (20, 20, 40, 2)
    scale = detector_mod._background_texture_scale(bg, bbox, int(cfg.texture_pad), cfg)
    boundary = cfg.texture_min_ratio * (scale + 1.0)
    for peak in (float("nan"), float("inf"), float("-inf")):
        assert detector_mod._blocked_by_background_texture(bg, bbox, peak, cfg) == (
            float(peak) < boundary
        )


def test_texture_gate_std_early_reject_skips_gradient_quantile(monkeypatch: pytest.MonkeyPatch) -> None:
    """std 早判命中即跳过梯度分位数；未命中才调用一次。"""
    from ao_shaping.gui.mosquito_tracker import detector as detector_mod

    cfg = replace(_texture_gate_cfg(), texture_min_ratio=3.0, texture_pad=4)
    bg = build_background(_noise_frames(value=40), cfg)
    calls: list[int] = []
    real = detector_mod.region_ops.gradient_quantile

    def spy(patch: np.ndarray, q: float, backend: str = "cpu") -> float:
        calls.append(1)
        return real(patch, q, backend=backend)

    monkeypatch.setattr(detector_mod.region_ops, "gradient_quantile", spy)
    bbox = (10, 10, 5, 5)  # 平坦背景：std=0、梯度=0，门限=3
    assert detector_mod._blocked_by_background_texture(bg, bbox, 2.0, cfg) is True
    assert calls == []
    assert detector_mod._blocked_by_background_texture(bg, bbox, 4.0, cfg) is False
    assert len(calls) == 1


def test_background_texture_scale_unchanged_behavior() -> None:
    """_background_texture_scale 仍返回 max(std, gradient_quantile(0.9))。"""
    from ao_shaping.gui.mosquito_tracker import detector as detector_mod
    from ao_shaping.utils.image import region_ops as region_mod

    cfg = replace(_texture_gate_cfg(), texture_pad=5)
    bg_img = np.full(SHAPE, 40, np.uint8)
    bg_img[30:32, 20:70] = 140
    bg = build_background([bg_img] * 5, cfg)
    bbox = (20, 30, 50, 2)
    x, y, w, h = bbox
    pad = int(cfg.texture_pad)
    patch = bg.image[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
    expected = max(
        float(patch.std()),
        region_mod.gradient_quantile(patch, 0.90, backend=cfg.compute_backend),
    )
    assert detector_mod._background_texture_scale(bg, bbox, pad, cfg) == expected
    assert detector_mod._background_texture_scale(bg, (500, 500, 4, 4), pad, cfg) == 0.0


def test_exclude_highlight_mask_index_clear_bitwise_equal() -> None:
    from ao_shaping.gui.mosquito_tracker.detector import _exclude_highlight_mask

    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    bg = build_background(_highlight_preroll(), cfg)
    assert bg.has_highlight is True
    assert bg.highlight_mask is not None and bool(bg.highlight_mask.any())
    rng = np.random.default_rng(3)
    for density in (0.0, 0.001, 0.02, 0.5):
        mask = rng.random(SHAPE) < density
        mask[34:38, 49:55] = True
        before = mask.copy()
        hl_before = bg.highlight_mask.copy()
        got = _exclude_highlight_mask(mask, bg)
        expected = mask & ~bg.highlight_mask
        assert got.dtype == mask.dtype and got.shape == mask.shape
        assert np.array_equal(got, expected)
        assert np.array_equal(mask, before)
        assert np.array_equal(bg.highlight_mask, hl_before)


def test_exclude_highlight_mask_no_highlight_returns_same_mask() -> None:
    from dataclasses import replace as dc_replace

    from ao_shaping.gui.mosquito_tracker.detector import _exclude_highlight_mask

    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    bg = build_background(_noise_frames(value=40), cfg)
    assert bg.has_highlight is False
    mask = np.zeros(SHAPE, dtype=bool)
    mask[10:13, 10:13] = True
    assert _exclude_highlight_mask(mask, bg) is mask
    bg_none = dc_replace(bg, highlight_mask=None, has_highlight=None)
    assert bg_none.has_highlight is False
    assert _exclude_highlight_mask(mask, bg_none) is mask


@pytest.mark.parametrize("gain", [1.0, 1.25, 0.8])
@pytest.mark.parametrize("with_highlight", [False, True])
def test_sparse_criteria_inplace_threshold_matches_dense(
    gain: float, with_highlight: bool
) -> None:
    """就地阈值化与延迟 enhanced 在 gain/highlight 各路径与稠密口径逐位一致。"""
    from ao_shaping.gui.mosquito_tracker.detector import (
        _detection_criteria_sparse,
        detect_from_criteria,
        detection_criteria,
        residual_maps,
    )

    cfg = replace(with_bg_frames(DetectionConfig(), 5), residual_median=False, residual_blur=False)
    base_img = np.full(SHAPE, 40, np.uint8)
    bg = build_background([base_img] * 5, cfg)
    if with_highlight:
        hl = np.zeros(SHAPE, dtype=bool)
        hl[20:25, 20:25] = True
        bg = replace(bg, highlight_mask=hl)
    bg_float = bg.as_float.copy()
    frame = base_img.copy()
    frame[20:23, 20:23] = 220
    frame[50:54, 60:66] = 170
    frame[70:73, 90:93] = 60

    dense_raw, dense_enh = residual_maps(frame, bg, cfg, gain=gain)
    dense_mask, _, _ = detection_criteria(frame, bg, cfg, gain=gain)
    mask, raw, enhanced = _detection_criteria_sparse(frame, bg, cfg, gain=gain)

    assert np.array_equal(bg.as_float, bg_float), "就地阈值化不得改动背景浮点图"
    assert raw.dtype == dense_raw.dtype == np.float32
    assert np.array_equal(raw, dense_raw)
    assert raw.tobytes() == dense_raw.tobytes()
    assert mask.dtype == np.bool_
    assert np.array_equal(mask, dense_mask)
    assert enhanced.shape == raw.shape
    assert np.array_equal(enhanced[mask], dense_enh[mask])

    expected = detect_from_criteria(
        dense_mask, frame, dense_enh, bg, cfg, raw=dense_raw, gain=gain
    )
    poisoned = enhanced.copy()
    poisoned[~mask] = np.nan
    assert detect_from_criteria(mask, frame, poisoned, bg, cfg, raw=raw, gain=gain) == expected


def test_sparse_criteria_empty_candidates_lazy_enhanced_is_not_read() -> None:
    """空候选不分配整幅 enhanced；下游见空掩膜直接返回，不读取占位数组。"""
    from ao_shaping.gui.mosquito_tracker.detector import (
        _detection_criteria_sparse,
        detect_from_criteria,
    )

    cfg = replace(with_bg_frames(DetectionConfig(), 5), residual_median=False, residual_blur=False)
    base_img = np.full(SHAPE, 40, np.uint8)
    bg = build_background([base_img] * 5, cfg)
    frame = base_img.copy()

    mask, raw, enhanced = _detection_criteria_sparse(frame, bg, cfg, gain=1.0)

    assert not bool(mask.any())
    assert raw.shape == frame.shape and raw.dtype == np.float32
    assert not bool(raw.any())
    assert enhanced.shape == (0, 0)
    assert detect_from_criteria(mask, frame, enhanced, bg, cfg, raw=raw) == []
