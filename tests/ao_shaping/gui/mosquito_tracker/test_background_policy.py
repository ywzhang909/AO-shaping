"""统一主开关 ``dynamic_background`` 的默认冻结背景行为测试。

默认关闭时：只在连接/切换来源/初始预卷时建立一次背景，运行期不自动更新；
曝光跳变保护仍判无效帧并提示可手动重建，但不自动重建；手动重建、预卷标定、
画面尺寸或生效灰度通道变化仍会重建。测试全部使用假数据/假相机，不触碰硬件。
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    build_mode_background,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker import worker as worker_module
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

SHAPE = (96, 120)
_BG_FRAMES = 3
_TIMEOUT_S = 6.0


def _frame(base: int = 40, blob_x: int | None = None) -> np.ndarray:
    image = np.full(SHAPE, base, np.uint8)
    if blob_x is not None:
        image[40:43, blob_x : blob_x + 3] = min(base + 80, 255)
    return image


def _pipeline(**kwargs: object) -> DetectorPipeline:
    cfg = with_bg_frames(DEFAULT_CONFIG, 5)
    params: dict[str, object] = {
        **cfg.__dict__,
        "dynamic_background": False,
        **kwargs,
    }
    cfg = type(cfg)(**params)
    cfg.validate()
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background([_frame(40) for _ in range(5)])
    return pipeline


def _wait(predicate, *, what: str, timeout: float = _TIMEOUT_S) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(f"等待超时: {what}")


class _FakeSource:
    """恒定灰度假来源；可注入一次整幅亮度阶跃。"""

    def __init__(self, *, base: int = 100, jump_to: int = 170) -> None:
        self.base = base
        self.jump_to = jump_to
        self.jump = threading.Event()
        self.open_count = 0
        self.close_count = 0
        self.read_count = 0
        self._bg_frames = _BG_FRAMES

    def open(self) -> None:
        self.open_count += 1

    def close(self) -> None:
        self.close_count += 1

    def read(self) -> np.ndarray:
        self.read_count += 1
        time.sleep(0.002)
        jumped = self.jump.is_set() and self.read_count > self._bg_frames
        value = self.jump_to if jumped else self.base
        return np.full((16, 24), value, np.uint8)

    def exposure_ms(self) -> float | None:
        return 10.0


def _worker(source: _FakeSource, **changes: object) -> TrackerWorker:
    cfg = with_bg_frames(DEFAULT_CONFIG, _BG_FRAMES)
    params: dict[str, object] = {
        **cfg.__dict__,
        "dynamic_background": False,
        **changes,
    }
    cfg = type(cfg)(**params)
    cfg.validate()
    return TrackerWorker(cfg, source_factory=lambda _spec: source)


def test_default_config_frozen_background_never_updates_during_run() -> None:
    """默认关闭：运行期不给动态窗口、不更新背景，目标检测照常。"""
    assert DEFAULT_CONFIG.dynamic_background is False
    pipeline = _pipeline()
    bg_before = pipeline.background.image.copy()

    # 干净帧不会建立动态窗口或触发后台重建。
    for index in range(1, 30):
        pipeline.analyze(_frame(40), index)
    assert pipeline.dynamic_window is None
    assert pipeline.dynamic_bg_updates == 0
    assert pipeline.background_is_dynamic is False
    assert np.array_equal(pipeline.background.image, bg_before)

    # 移动小目标照常双帧确认。
    seed = pipeline.analyze(_frame(40, 20), 30)
    assert seed.valid and seed.target is None
    confirm = pipeline.analyze(_frame(40, 23), 31)
    assert confirm.valid and confirm.target is not None
    assert pipeline.dynamic_window is None
    assert np.array_equal(pipeline.background.image, bg_before)

    # 关闭态拒绝采纳动态背景结果。
    snapshot = np.stack([_frame(40) for _ in range(5)], axis=-1)
    dynamic_bg = build_mode_background(snapshot, replace(pipeline.config, dynamic_background=True))
    with pytest.raises(RuntimeError, match="动态建立背景已关闭"):
        pipeline.adopt_dynamic_background(dynamic_bg)


def test_off_mode_exposure_jump_protects_then_hints_manual_rebuild() -> None:
    """关闭态曝光跳变仍判无效并结束恢复期，但不请求重建，后续帧继续冻结背景检测。"""
    pipeline = _pipeline(exposure_stable_frames=2)
    bg_before = pipeline.background.image.copy()
    assert pipeline.analyze(_frame(40), 1).valid

    jumped = pipeline.analyze(_frame(60), 2)
    assert not jumped.valid and "曝光突变" in jumped.invalid_reason
    assert pipeline.exposure_guard_active
    assert np.array_equal(pipeline.background.image, bg_before)

    stable1 = pipeline.analyze(_frame(60), 3)
    assert not stable1.valid
    assert pipeline.exposure_stable_frames == 1
    assert pipeline.exposure_recovery_ready is False

    stable2 = pipeline.analyze(_frame(60), 4)
    assert not stable2.valid
    assert pipeline.exposure_recovery_ready is False
    assert pipeline.exposure_rebuild_suggested is True
    assert "手动重建" in stable2.invalid_reason
    assert not pipeline.exposure_guard_active
    assert np.array_equal(pipeline.background.image, bg_before)

    # 恢复期结束后不再阻塞采集：后续帧继续针对冻结背景检测。
    after1 = pipeline.analyze(_frame(60, 20), 5)
    assert after1.valid
    assert pipeline.exposure_rebuild_suggested is True
    after2 = pipeline.analyze(_frame(60, 22), 6)
    assert after2.valid and after2.target is not None
    assert np.array_equal(pipeline.background.image, bg_before)

    # 手动重建才替换背景并清除建议标志。
    pipeline.set_background([_frame(60) for _ in range(5)])
    assert pipeline.exposure_rebuild_suggested is False
    assert not pipeline.exposure_guard_active
    assert not pipeline.exposure_recovery_ready
    assert np.array_equal(pipeline.background.image, _frame(60))


def test_off_mode_single_frame_glitch_rebound_cancels_recovery_without_hint() -> None:
    """跳变后回到原基线属于瞬时扰动：撤销恢复期且不提示重建。"""
    pipeline = _pipeline(exposure_stable_frames=2)
    pipeline.analyze(_frame(40), 1)
    assert not pipeline.analyze(_frame(60), 2).valid
    back = pipeline.analyze(_frame(40), 3)
    assert back.valid
    assert not pipeline.exposure_guard_active
    assert not pipeline.exposure_recovery_ready
    assert pipeline.exposure_rebuild_suggested is False


def test_apply_config_preserves_background_recomputes_and_clears_caches() -> None:
    """应用检测参数保留兼容背景、重算派生量、清跟踪/动态窗口/恢复与统计缓存。"""
    cfg = replace(with_bg_frames(DEFAULT_CONFIG, 5), headroom_min=100)
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background([_frame(40) for _ in range(5)])
    assert pipeline.background.supported.all()
    bg_image = pipeline.background.image.copy()

    # 先形成确认目标与跟踪状态。
    assert pipeline.analyze(_frame(40, 20), 1).valid
    confirmed = pipeline.analyze(_frame(40, 23), 2)
    assert confirmed.target is not None

    new_cfg = replace(
        cfg,
        dynamic_background=True,
        dynamic_bg_frames=5,
        headroom_min=230,
        thr=0.4,
    )
    pipeline.apply_config(new_cfg)
    assert np.array_equal(pipeline.background.image, bg_image)
    # headroom_min 改为 230 后 headroom=215 不再受支持，派生量重新计算。
    assert not pipeline.background.supported.any()
    assert np.all(pipeline.background.inv_headroom == 0.0)
    # 跟踪/锁定/恢复/统计状态清零。
    assert pipeline.gate_rejections == 0
    assert pipeline.static_rejections == 0
    assert pipeline.static_track_ends == 0
    assert not pipeline.exposure_guard_active
    assert not pipeline.exposure_recovery_ready
    assert pipeline._last_target_id is None
    # 单帧只作为新种子，不沿用旧跟踪。
    fresh = pipeline.analyze(_frame(40, 23), 3)
    assert fresh.valid and fresh.target is None

    # 关闭动态背景再次应用：保留同一背景图，清空动态窗口与动态计数。
    off_cfg = replace(new_cfg, dynamic_background=False)
    pipeline.apply_config(off_cfg)
    assert np.array_equal(pipeline.background.image, bg_image)
    assert pipeline.dynamic_window is None
    assert pipeline.dynamic_bg_updates == 0
    assert pipeline.background_is_dynamic is False
    assert pipeline.exposure_rebuild_suggested is False


def test_worker_off_mode_builds_once_keeps_background_on_configure_and_manual_rebuild() -> None:
    """默认关闭：连接建一次背景；改参数保留背景；手动重建才增加背景建立次数。"""
    source = _FakeSource(base=100)
    worker = _worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running"
            and worker.latest() is not None
            and worker.status().background_builds == 1,
            what="首次连接建一次背景",
        )
        generation = worker.generation()
        reads = source.read_count
        time.sleep(0.25)
        assert source.read_count > reads
        assert worker.status().background_builds == 1
        assert worker.generation() == generation

        worker.configure_detection(thr=0.4, static_frames=4)
        _wait(
            lambda: worker.status().state == "running"
            and worker.generation() > generation,
            what="应用检测参数后继续运行",
        )
        assert worker.status().background_builds == 1
        assert worker.status().background_rebuild_suggested is False

        worker.rebuild_background(_BG_FRAMES)
        _wait(
            lambda: worker.status().state == "running"
            and worker.status().background_builds == 2,
            what="手动重建递增背景建立次数",
        )
        assert worker.status().background_rebuild_suggested is False
    finally:
        worker.shutdown()


def test_worker_off_mode_exposure_jump_suggests_manual_rebuild_without_auto_rebuild() -> None:
    """默认关闭：画面亮度阶跃稳定后不自动重建，状态提示手动重建，采集不阻塞。"""
    source = _FakeSource(base=100, jump_to=170)
    worker = _worker(
        source,
        exposure_stable_seconds=0.001,
        exposure_stable_frames=2,
    )
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running"
            and worker.latest() is not None
            and worker.status().background_builds == 1,
            what="首次连接建一次背景",
        )
        generation = worker.generation()
        source.jump.set()
        _wait(
            lambda: worker.status().background_rebuild_suggested is True,
            what="曝光稳定后给出可手动重建提示",
        )
        reads = source.read_count
        time.sleep(0.2)
        assert source.read_count > reads
        assert worker.status().background_builds == 1
        assert worker.generation() == generation
        assert worker.status().state == "running"

        worker.rebuild_background(_BG_FRAMES)
        _wait(
            lambda: worker.status().state == "running"
            and worker.status().background_builds == 2
            and worker.status().background_rebuild_suggested is False,
            what="手动重建清除提示",
        )
    finally:
        worker.shutdown()


def test_worker_stale_dynamic_build_rejected_after_switching_off(monkeypatch) -> None:
    """动态背景构建进行中切回关闭：过期结果不得覆盖冻结背景或增加建立次数。"""
    source = _FakeSource(base=100)
    started = threading.Event()
    release = threading.Event()
    real_build = worker_module.build_mode_background

    def slow_build(snapshot, cfg):
        started.set()
        release.wait(timeout=_TIMEOUT_S)
        return real_build(snapshot, cfg)

    monkeypatch.setattr(worker_module, "build_mode_background", slow_build)
    worker = _worker(
        source,
        dynamic_background=True,
        dynamic_bg_frames=5,
        exposure_stable_seconds=0.001,
        exposure_stable_frames=2,
    )
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running"
            and worker.status().background_builds == 1,
            what="首次连接建一次背景",
        )
        assert started.wait(timeout=_TIMEOUT_S), "动态背景后台构建未启动"
        generation = worker.generation()
        worker.configure_detection(dynamic_background=False)
        # configure_detection 异步入队：必须等采集线程真正应用关闭配置（清空
        # 在途任务并递增显示代数）后再放行后台构建，否则放行瞬间可能先于
        # 关闭生效被合法采纳，使断言变成调度竞态而非陈旧任务保护验证。
        _wait(
            lambda: worker.generation() > generation,
            what="切回关闭配置已生效",
        )
        release.set()
        reads = source.read_count
        _wait(
            lambda: worker.status().state == "running"
            and source.read_count > reads + 2,
            what="切回关闭后保持运行",
        )
        assert worker.config.dynamic_background is False
        time.sleep(0.2)
        status = worker.status()
        assert status.background_builds == 1
        assert status.dynamic_bg_updates == 0
        assert status.background_rebuild_suggested is False
    finally:
        release.set()
        worker.shutdown()
