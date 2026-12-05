"""离线测试：dual_spot_fsm 的相机 rig 与采集配对（无 Qt、无 SDK、无硬件）。

覆盖:

* :class:`SimulatedCamera` 满足 ``BaseCamera`` 的全部抽象契约（可实例化）；
* 合成光斑的位置 / 运动 / 多帧平均 / 曝光钳制；
* :class:`Camera` rig 的一次触发两台各取一帧、组号单调；
* :class:`AcquisitionWorker` 1 相机 / 2 相机配对链、组号单调、配对回调；
* 配对超时（默认 3 s 语义，测试用短超时）告警并关闭相机。

实验系统用例以 ``@pytest.mark.hardware`` 标记，默认不运行（需 ``--hardware``）。
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from ao_shaping.drivers.ccd.base import BaseCamera, CameraError
from ao_shaping.tools.dual_spot_fsm.acquisition import (
    SYNC_TIMEOUT_MESSAGE,
    SYNC_TIMEOUT_S,
    AcquisitionWorker,
)
from ao_shaping.tools.dual_spot_fsm.camera import MAX_CAMERAS, Camera, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.types import AcquisitionSettings, CameraFrame


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def _centroid(image: np.ndarray, threshold: int = 128) -> tuple[float, float]:
    """返回亮斑（>= threshold）像素质心 ``(x, y)``；无亮像素时返回 ``(nan, nan)``。"""
    ys, xs = np.nonzero(image >= threshold)
    if xs.size == 0:
        return (float("nan"), float("nan"))
    return (float(xs.mean()), float(ys.mean()))


class _SlowCamera(SimulatedCamera):
    """取帧前先睡 ``delay_s`` 秒，用于触发配对超时。"""

    def __init__(self, delay_s: float, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.delay_s = float(delay_s)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        time.sleep(self.delay_s)
        return super().get_numpy_image(n_sample=n_sample, skip_first=skip_first)


@pytest.fixture
def hardware_enabled(request: pytest.FixtureRequest) -> bool:
    """``--hardware`` 是否开启；该选项不在本目录注册时视为关闭。"""
    try:
        return bool(request.config.getoption("--hardware"))
    except (ValueError, AttributeError):
        return False


# ---------------------------------------------------------------------------
# SimulatedCamera 契约
# ---------------------------------------------------------------------------
def test_simulated_camera_implements_base_camera_contract() -> None:
    """``SimulatedCamera`` 必须实现全部抽象方法，实例化不得抛异常。"""
    assert not SimulatedCamera.__abstractmethods__
    camera = SimulatedCamera(0, width=32, height=32)
    assert isinstance(camera, BaseCamera)
    assert camera.cam_id == 0
    assert camera.description() == "USB SIM-A"
    assert camera.opened is False
    camera.open()
    assert camera.opened is True
    camera.close()
    assert camera.opened is False


def test_simulated_camera_renders_spot_and_motion() -> None:
    """合成画面应为黑色背景上的高斯亮斑，并按 ``motion`` 逐帧移动。"""
    camera = SimulatedCamera(0, width=64, height=64, spot=(20.0, 30.0), peak_intensity=220.0)
    camera.open()
    first = camera.get_numpy_image(n_sample=1, skip_first=False)
    assert first.shape == (64, 64)
    assert first.dtype == np.uint8
    assert int(first.max()) >= 200
    assert int(first[0, 0]) < 10  # 角落是黑背景
    cx, cy = _centroid(first)
    assert abs(cx - 20.0) <= 1.5
    assert abs(cy - 30.0) <= 1.5

    # 光斑位置在每帧渲染之后按 motion 推进，因此 motion 生效后的第 1 帧
    # 仍在 (20, 30)，第 2 帧才到 (22, 30)。
    camera.motion = (2.0, 0.0)
    second = camera.get_numpy_image(n_sample=1, skip_first=False)
    assert camera.spot[0] == pytest.approx(22.0)
    cx2, _ = _centroid(second)
    assert abs(cx2 - 20.0) <= 1.5

    third = camera.get_numpy_image(n_sample=1, skip_first=False)
    assert camera.spot[0] == pytest.approx(24.0)
    cx3, _ = _centroid(third)
    assert abs(cx3 - 22.0) <= 1.5
    camera.close()


def test_simulated_camera_averages_and_clamps_exposure() -> None:
    """多帧平均返回 ``float32``；曝光按 ``DEFAULT_EXPOSURE_RANGE_MS`` 钳制。"""
    camera = SimulatedCamera(0, width=32, height=32)
    camera.open()
    averaged = camera.get_numpy_image(n_sample=3, skip_first=False)
    assert averaged.shape == (32, 32)
    assert averaged.dtype == np.float32

    lo, hi = camera.get_exposure_range()
    assert camera.reset_exposure_time(5.0) == pytest.approx(5.0)
    assert camera.reset_exposure_time(-1.0) == pytest.approx(lo)
    assert camera.reset_exposure_time(1e9) == pytest.approx(hi)
    assert camera.get_exposure_time_ms() == pytest.approx(hi)
    camera.close()

    with pytest.raises(AssertionError):
        camera.get_numpy_image(n_sample=0)


# ---------------------------------------------------------------------------
# Camera rig
# ---------------------------------------------------------------------------
def test_rig_rejects_wrong_camera_count() -> None:
    """rig 需要显式相机实例或相机类型，且只接受 1~2 台。"""
    with pytest.raises(CameraError):
        Camera(0)
    with pytest.raises(CameraError):
        Camera(0, [SimulatedCamera(0) for _ in range(MAX_CAMERAS + 1)])


def test_rig_trigger_two_cameras_pairs_groups() -> None:
    """一次触发每台相机各取一帧，组号由 rig 单调递增。"""
    frames: list[CameraFrame] = []
    a = SimulatedCamera(0, width=32, height=32, spot=(10.0, 16.0))
    b = SimulatedCamera(1, width=32, height=32, spot=(20.0, 16.0))
    rig = Camera(0, [a, b], on_frame=frames.append)
    ok, error = rig.open(None, 32, 32, 0, 0, 1000.0, 1.0, False)
    assert ok, error
    assert rig.camera_count == 2

    # 未 start 时不可触发
    assert rig.trigger(1) == (False, "相机未在采集")

    ok, error = rig.start()
    assert ok, error
    for group in (1, 2, 3):
        ok, error = rig.trigger(group)
        assert ok, error

    assert rig.group == 3
    assert rig.frame_count == 6
    assert len(frames) == 6
    assert [f.camera for f in frames] == [0, 1, 0, 1, 0, 1]
    assert [f.group for f in frames] == [1, 1, 2, 2, 3, 3]
    assert all(f.image is not None and f.image.shape == (32, 32) for f in frames)
    rig.close()
    assert rig.is_open is False
    assert not a.opened and not b.opened


def test_rig_single_camera_alias() -> None:
    """1 台相机时组号仍逐次递增，描述中只出现 A。"""
    frames: list[CameraFrame] = []
    rig = Camera(0, [SimulatedCamera(0, width=16, height=16)], on_frame=frames.append)
    assert rig.camera_count == 1
    assert "A:" in rig.description()
    assert rig.open(None, 16, 16, 0, 0, 1000.0, 1.0, False)[0]
    assert rig.start()[0]
    assert rig.trigger(7)[0]
    assert rig.group == 7
    assert [f.camera for f in frames] == [0]
    rig.close()


# ---------------------------------------------------------------------------
# AcquisitionWorker
# ---------------------------------------------------------------------------
def test_worker_two_camera_pairing() -> None:
    """2 相机链路：帧到齐即配对，组号单调，A/B 同组。"""
    pairs: list[tuple[CameraFrame, CameraFrame | None]] = []
    warnings: list[str] = []
    states: list[tuple[bool, str, int]] = []
    worker = AcquisitionWorker(
        on_warning=warnings.append,
        on_pair_ready=lambda a, b: pairs.append((a, b)),
        on_acquiring_changed=lambda acquiring, text, group: states.append(
            (acquiring, text, group)
        ),
    )
    a = SimulatedCamera(0, width=32, height=32, spot=(10.0, 16.0))
    b = SimulatedCamera(1, width=32, height=32, spot=(22.0, 16.0))
    worker.open_cameras(AcquisitionSettings(width=32, height=32), cameras=[a, b])

    assert worker.running is True
    assert worker.camera_count == 2
    assert states and states[0][0] is True
    opened_pairs = len(pairs)  # open_cameras 自己触发了第 1 组

    done = worker.run(max_groups=2)
    assert done == 2
    assert warnings == []

    assert len(pairs) == opened_pairs + 2
    groups = [pair[0].group for pair in pairs]
    assert groups == list(range(1, len(groups) + 1))
    for a_frame, b_frame in pairs:
        assert a_frame.camera == 0
        assert b_frame is not None
        assert b_frame.camera == 1
        assert a_frame.group == b_frame.group
        assert a_frame.image is not None and b_frame.image is not None

    worker.close_cameras()
    assert worker.running is False
    assert states[-1][0] is False
    assert not a.opened and not b.opened


def test_worker_single_camera_pairing() -> None:
    """1 相机链路：配对回调的 B 帧为 ``None``，组号仍递增。"""
    pairs: list[tuple[CameraFrame, CameraFrame | None]] = []
    warnings: list[str] = []
    worker = AcquisitionWorker(
        on_warning=warnings.append,
        on_pair_ready=lambda a, b: pairs.append((a, b)),
    )
    worker.open_cameras(
        AcquisitionSettings(width=24, height=24),
        cameras=[SimulatedCamera(0, width=24, height=24, spot=(12.0, 12.0))],
    )
    assert worker.camera_count == 1
    done = worker.run(max_groups=2)
    assert done == 2
    assert warnings == []
    assert all(pair[1] is None for pair in pairs)
    assert all(pair[0].camera == 0 for pair in pairs)
    assert [pair[0].group for pair in pairs] == list(range(1, len(pairs) + 1))
    worker.close_cameras()


def test_worker_simulate_settings_builds_pair() -> None:
    """``settings.simulate`` 时无需传相机实例，自动构造一对模拟相机。"""
    pairs: list[tuple[CameraFrame, CameraFrame | None]] = []
    worker = AcquisitionWorker(on_pair_ready=lambda a, b: pairs.append((a, b)))
    settings = AcquisitionSettings(width=64, height=64, simulate=True)
    worker.open_cameras(settings)
    assert worker.running is True
    assert worker.camera_count == 2
    assert worker.run(max_groups=1) == 1
    assert pairs and pairs[-1][1] is not None
    assert pairs[-1][0].image is not None and pairs[-1][1].image is not None
    assert pairs[-1][0].image.shape == (64, 64)
    worker.close_cameras()


def test_worker_timeout_warns_and_closes() -> None:
    """对端相机超时未回帧：告警「同步帧超时，采集已停止」并关闭相机。"""
    warnings: list[str] = []
    worker = AcquisitionWorker(on_warning=warnings.append, timeout_s=0.2)
    fast = SimulatedCamera(0, width=32, height=32, spot=(16.0, 16.0))
    slow = _SlowCamera(0.6, cam_id=1, width=32, height=32, spot=(16.0, 16.0))
    # open_cameras 会立刻触发一组；B 相机阻塞 0.6 s，0.2 s 时超时先发生。
    worker.open_cameras(AcquisitionSettings(width=32, height=32), cameras=[fast, slow])
    assert worker.running is False
    assert warnings == [SYNC_TIMEOUT_MESSAGE]
    # 设备 IO 互斥：close 要等正在进行的取帧结束，故等关闭真正落地。
    deadline = time.monotonic() + 2.0
    while (fast.opened or slow.opened) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not fast.opened and not slow.opened
    assert worker.group >= 1
    worker.close_cameras()


def test_default_sync_timeout_is_three_seconds() -> None:
    """原工程的 3000 ms 配对超时必须保留为默认值。"""
    assert SYNC_TIMEOUT_S == pytest.approx(3.0)
    assert AcquisitionWorker()._timeout_s == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 实验系统（默认不运行）
# ---------------------------------------------------------------------------
@pytest.mark.hardware
def test_hardware_daheng_single_camera(hardware_enabled: bool) -> None:
    """实验系统：大恒相机注册表构造 + 单相机 rig 触发一帧（需 ``--hardware``）。"""
    if not hardware_enabled:
        pytest.skip("未启用 --hardware")
    from ao_shaping.drivers.ccd.common import create_camera

    try:
        camera = create_camera("daheng", cam_id=0)
    except ImportError:
        pytest.skip("大恒 SDK 不可用")

    rig = Camera(0, [camera])
    ok, error = rig.open(None, 64, 64, 0, 0, 2000.0, 1.0, False)
    if not ok:
        pytest.skip(f"相机打开失败: {error}")
    try:
        ok, error = rig.trigger(1)
        assert ok, error
        assert rig.group == 1
    finally:
        rig.close()
