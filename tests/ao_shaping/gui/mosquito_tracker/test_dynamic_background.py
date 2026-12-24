"""动态背景（最近干净帧逐像素众数环窗）离线单元测试。

覆盖：众数定义与平局规则、行带分块等价性、空栈/尺寸错误、配置校验、
关闭时行为不变、仅干净帧入窗（目标帧/曝光保护无效帧排除）、窗口回卷、
重建路径清空窗口，以及 ``_BackgroundBuildJob`` 异常传递。
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    BackgroundAccumulator,
    DetectionConfig,
    DetectorPipeline,
    DynamicBackgroundWindow,
    build_mode_background,
    mode_uint8,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.worker import (
    _BackgroundBuildJob,
    _dynamic_build_is_current,
)

SHAPE = (96, 120)


def _reference_mode(stack: np.ndarray) -> np.ndarray:
    """朴素参考实现：逐像素众数，多个最高频值并列时取并列值整数中位数。"""
    n, h, w = stack.shape
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            values, counts = np.unique(stack[:, y, x], return_counts=True)
            tied = values[counts == counts.max()]
            lo = int(tied[(len(tied) - 1) // 2])
            hi = int(tied[len(tied) // 2])
            out[y, x] = (lo + hi) // 2
    return out


def _dyn_cfg(**kwargs: object) -> DetectionConfig:
    base = with_bg_frames(DEFAULT_CONFIG, 5)
    params: dict[str, object] = {
        **base.__dict__,
        "dynamic_background": True,
        "dynamic_bg_frames": 5,
    }
    params.update(kwargs)
    cfg = DetectionConfig(**params)  # type: ignore[arg-type]
    cfg.validate()
    return cfg


def _clean_pipeline(**kwargs: object) -> DetectorPipeline:
    cfg = _dyn_cfg(**kwargs)
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background([np.full(SHAPE, 40, np.uint8) for _ in range(5)])
    return pipeline


# --------------------------------------------------------------- 众数定义
def test_mode_uint8_matches_reference_with_ties_and_distinct_values() -> None:
    rng = np.random.default_rng(20261219)
    # 小取值域制造大量并列频次；全不相同的列按平局规则退化为中值。
    for n in (1, 2, 3, 5, 8, 13):
        for shape in ((6, 9), (32, 48)):
            stack = rng.integers(0, 4, size=(n, *shape), dtype=np.uint8)
            expected = _reference_mode(stack)
            assert np.array_equal(mode_uint8(stack), expected), (n, shape)
    # 每像素全不相同的升序值：众数平局 → 并列值中位数（= np.median 截断）。
    values = np.arange(6, dtype=np.uint8).reshape(6, 1, 1)
    stack = np.broadcast_to(values, (6, 3, 4)).copy()
    assert np.array_equal(mode_uint8(stack), np.full((3, 4), 2, np.uint8))
    # 并列两个最高频值（2 和 5 各两次）：中位数 (2+5)//2 = 3；另一像素众数 1。
    tie = np.array(
        [[[2, 1]], [[5, 1]], [[2, 1]], [[5, 9]], [[7, 9]]], dtype=np.uint8
    )
    got = mode_uint8(tie)
    assert got[0, 0] == 3
    assert got[0, 1] == 1


def test_mode_uint8_row_band_equivalence_and_errors() -> None:
    rng = np.random.default_rng(7)
    stack = rng.integers(0, 6, size=(11, 37, 53), dtype=np.uint8)
    expected = _reference_mode(stack)
    for band in (1, 3, 16, 64):
        assert np.array_equal(mode_uint8(stack, row_band=band), expected)
    with pytest.raises(ValueError):
        mode_uint8(np.zeros((0, 4, 5), np.uint8))
    with pytest.raises(ValueError):
        mode_uint8(np.zeros((4, 5), np.uint8))
    with pytest.raises(ValueError):
        mode_uint8(np.zeros((3, 4, 5), np.float32))


# ----------------------------------------------------------- 配置与窗口
def test_dynamic_config_defaults_and_validation() -> None:
    cfg = DetectionConfig()
    assert cfg.dynamic_background is False
    assert cfg.dynamic_bg_frames == 30
    cfg.validate()
    for good in (5, 30, 360):
        DetectionConfig(dynamic_bg_frames=good).validate()
    for bad in (4, 361, 0, -1, 30.0, "30", True):
        with pytest.raises(ValueError, match="dynamic_bg_frames"):
            DetectionConfig(dynamic_bg_frames=bad).validate()  # type: ignore[arg-type]


def test_dynamic_window_ring_and_rebuild_gate() -> None:
    window = DynamicBackgroundWindow((4, 6), 3)
    assert window.count == 0 and window.full is False
    assert window.rebuild_due is False
    with pytest.raises(ValueError):
        window.snapshot()
    with pytest.raises(ValueError):
        window.build()
    frames = [
        np.full((4, 6), value, np.uint8) for value in (10, 20, 30, 40, 50)
    ]
    for frame in frames[:3]:
        window.add(frame)
    assert window.full is True and window.rebuild_due is True
    request = window.begin_build()
    assert request is not None
    snapshot, generation = request
    assert snapshot.shape == (4, 6, 3)
    assert generation == window.generation
    assert window.rebuild_due is False
    # 再积累 2 帧不满一个窗口；第 3 帧才再次到期。
    window.add(frames[3])
    assert window.rebuild_due is False
    window.add(frames[4])
    assert window.rebuild_due is False
    # 满窗回卷后窗口内容为最新 3 帧（40, 50, 30），众数 40。
    bg = window.build()
    assert bg.image.shape == (4, 6)
    assert bg.n_frames == 3
    assert int(bg.image[0, 0]) == 40
    assert window.begin_build() is None
    window.add(frames[0])
    assert window.rebuild_due is True  # 又周转满一个窗口，再次到期
    window.add(frames[1])
    # 最新 3 帧为 10, 50, 20（全不相同的平局 → 中值 20）。
    rebuilt = window.build()
    assert int(rebuilt.image[0, 0]) == 20
    assert np.array_equal(
        rebuilt.image,
        mode_uint8(np.stack([frames[0], frames[1], frames[4]])),
    )
    old_generation = window.generation
    window.clear()
    assert window.count == 0 and window.generation == old_generation + 1
    with pytest.raises(ValueError):
        window.add(np.zeros((4, 5), np.uint8))


def test_dynamic_window_rejects_non_uint8_and_bad_capacity() -> None:
    with pytest.raises(ValueError):
        DynamicBackgroundWindow((4, 6), 0)
    window = DynamicBackgroundWindow((4, 6), 3)
    with pytest.raises(ValueError):
        window.add(np.zeros((4, 6), np.float32))


def test_build_mode_background_matches_mode_and_noise() -> None:
    rng = np.random.default_rng(11)
    frames = rng.integers(10, 14, size=(5, 8, 12), dtype=np.uint8)
    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    continuous = np.ascontiguousarray(frames.transpose(1, 2, 0))
    bg = build_mode_background(continuous, cfg, row_band=2)
    assert np.array_equal(bg.image, _reference_mode(frames))
    assert bg.n_frames == 5
    assert bg.noise_sigma >= 0.0
    with pytest.raises(ValueError):
        build_mode_background(np.zeros((8, 10, 0), np.uint8), cfg)


# ----------------------------------------------------- 流水线：入窗与开关
def test_pipeline_clean_frames_only_and_off_switch_unchanged() -> None:
    pipeline = _clean_pipeline(dynamic_bg_frames=5)
    window = pipeline.dynamic_window
    assert window is None  # 首帧前不预分配
    clean = np.full(SHAPE, 40, np.uint8)
    for index in range(2):
        analysis = pipeline.analyze(clean, index)
        assert analysis.valid
        assert not analysis.detections and not analysis.confirmed
    window = pipeline.dynamic_window
    assert window is not None and window.count == 2

    # 目标帧（有候选）不入窗。
    target = clean.copy()
    target[40:43, 60:63] = 180
    analysis = pipeline.analyze(target, 2)
    assert analysis.valid and analysis.detections
    assert pipeline.dynamic_window is window
    assert window.count == 2

    # 曝光保护无效帧（整幅亮度突变）不入窗。
    overexposed = np.full(SHAPE, 250, np.uint8)
    analysis = pipeline.analyze(overexposed, 3)
    assert analysis.valid is False
    assert pipeline.dynamic_window is window
    assert window.count == 2

    # 关闭动态背景时不会建窗，行为与旧冻结背景一致。
    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    static_pipeline = DetectorPipeline(cfg)
    static_pipeline.set_background([clean for _ in range(5)])
    for index in range(4):
        static_pipeline.analyze(clean, index)
    assert static_pipeline.dynamic_window is None
    assert static_pipeline.dynamic_bg_updates == 0
    assert static_pipeline.background_is_dynamic is False


def test_pipeline_adopt_dynamic_and_rebuild_paths_clear_window() -> None:
    pipeline = _clean_pipeline(dynamic_bg_frames=5)
    clean = np.full(SHAPE, 40, np.uint8)
    for index in range(5):
        pipeline.analyze(clean, index)
    window = pipeline.dynamic_window
    assert window is not None and window.full
    request = window.begin_build()
    assert request is not None
    snapshot, generation = request
    bg = build_mode_background(snapshot, pipeline.config)
    pipeline.adopt_dynamic_background(bg)
    assert pipeline.background_is_dynamic is True
    assert pipeline.dynamic_bg_updates == 1
    assert pipeline.background is bg
    # 替换动态背景不清空窗口、不重置更新计数。
    assert pipeline.dynamic_window is window

    # 既有重建路径（adopt_background）清空窗口与动态状态。
    pipeline.adopt_background([clean for _ in range(5)])
    assert pipeline.dynamic_window is None
    assert pipeline.dynamic_bg_updates == 0
    assert pipeline.background_is_dynamic is False
    assert window.generation > generation

    # apply_config 也清空窗口与动态状态。
    pipeline2 = _clean_pipeline(dynamic_bg_frames=5)
    for index in range(3):
        pipeline2.analyze(clean, index)
    old_window = pipeline2.dynamic_window
    assert old_window is not None and old_window.count == 3
    pipeline2.apply_config(_dyn_cfg(dynamic_bg_frames=7))
    assert pipeline2.dynamic_window is None
    assert pipeline2.dynamic_bg_updates == 0
    assert old_window.count == 0
    assert old_window.generation == 1


# -------------------------------------------------- 后台构建任务异常传递
def test_background_build_job_propagates_error_without_result() -> None:
    job = _BackgroundBuildJob(
        lambda: (_ for _ in ()).throw(RuntimeError("BOOM")),
        shape=(4, 6),
        frames_used=3,
    )
    job.start()
    assert job.done.wait(timeout=5.0)
    assert isinstance(job.error, RuntimeError)
    assert job.background is None


def test_dynamic_build_identity_check_drops_stale_jobs() -> None:
    pipeline = _clean_pipeline(dynamic_bg_frames=5)
    clean = np.full(SHAPE, 40, np.uint8)
    for index in range(5):
        pipeline.analyze(clean, index)
    window = pipeline.dynamic_window
    assert window is not None
    request = window.begin_build()
    assert request is not None
    snapshot, generation = request
    job = _BackgroundBuildJob(
        lambda: build_mode_background(snapshot, pipeline.config),
        shape=window.shape,
        frames_used=int(snapshot.shape[-1]),
        window=window,
        generation=generation,
    )
    assert _dynamic_build_is_current(pipeline, job) is True
    # 窗口清空 / 替换后旧任务结果一律作废。
    window.clear()
    assert _dynamic_build_is_current(pipeline, job) is False

    pipeline2 = _clean_pipeline(dynamic_bg_frames=5)
    for index in range(5):
        pipeline2.analyze(clean, index)
    window2 = pipeline2.dynamic_window
    assert window2 is not None
    snapshot2, generation2 = window2.begin_build()  # type: ignore[misc]
    job2 = _BackgroundBuildJob(
        lambda: build_mode_background(snapshot2, pipeline2.config),
        shape=window2.shape,
        frames_used=int(snapshot2.shape[-1]),
        window=window2,
        generation=generation2,
    )
    assert _dynamic_build_is_current(pipeline2, job2) is True
    pipeline2.adopt_background([clean for _ in range(5)])
    assert _dynamic_build_is_current(pipeline2, job2) is False

    # 关闭动态背景（配置变更）同样作废旧任务。
    pipeline3 = _clean_pipeline(dynamic_bg_frames=5)
    for index in range(5):
        pipeline3.analyze(clean, index)
    window3 = pipeline3.dynamic_window
    assert window3 is not None
    snapshot3, generation3 = window3.begin_build()  # type: ignore[misc]
    job3 = _BackgroundBuildJob(
        lambda: build_mode_background(snapshot3, pipeline3.config),
        shape=window3.shape,
        frames_used=int(snapshot3.shape[-1]),
        window=window3,
        generation=generation3,
    )
    pipeline3.apply_config(with_bg_frames(DEFAULT_CONFIG, 5))
    assert _dynamic_build_is_current(pipeline3, job3) is False


def test_background_build_job_runs_off_thread() -> None:
    caller = threading.get_ident()
    worker_threads: list[int] = []
    gate = threading.Event()

    def build() -> object:
        worker_threads.append(threading.get_ident())
        gate.wait(timeout=5.0)
        raise RuntimeError("stop")

    job = _BackgroundBuildJob(build, shape=(4, 6), frames_used=1)
    job.start()
    # 调用线程应立即返回（后台线程仍被 gate 阻塞）。
    assert not job.done.is_set()
    gate.set()
    assert job.done.wait(timeout=5.0)
    assert worker_threads and worker_threads[0] != caller
