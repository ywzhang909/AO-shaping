"""离线回归：A/B 相机的曝光 / 自动曝光 / 类型 / 超时彼此独立。

覆盖（全部使用仿真相机，不访问 SDK 或真实硬件）：

* 旧采集会话的配对超时回调不得关闭重开后的新会话 / 新组；
* 配对超时按「各台设备回读曝光的串行之和 + 有界裕量」放宽，长曝光慢帧不再被
  固定 3 s 误杀，而真正无帧的死等仍然有界；
* A/B 的曝光与自动曝光彼此独立：打开沿用设备值，只有显式设置才按相机下发；
* ``AcquisitionWorker`` 的 A/B 相机类型分别交给 ``create_camera``；``cam_id``
  是后端局部索引，异后端可同为 0，仅同后端同 ``cam_id`` 才拒绝；
* 单相机与旧 ``AcquisitionSettings`` 位置参数行为不变。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from ao_shaping.drivers.ccd import common as ccd_common
from ao_shaping.tools.dual_spot_fsm.acquisition import (
    SYNC_TIMEOUT_MESSAGE,
    AcquisitionWorker,
    pairing_deadline_s,
)
from ao_shaping.tools.dual_spot_fsm.camera import Camera, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.types import AcquisitionSettings, CameraFrame


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
class _DelayCamera(SimulatedCamera):
    """取帧前先睡 ``delay_s`` 秒；记录 ``close`` 次数。"""

    def __init__(self, *args: Any, delay_s: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.delay_s = float(delay_s)
        self.close_calls = 0

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True):
        time.sleep(self.delay_s)
        return super().get_numpy_image(n_sample=n_sample, skip_first=skip_first)

    def close(self) -> None:
        self.close_calls += 1
        super().close()


class _BlockingCamera(SimulatedCamera):
    """取帧时阻塞在事件上，用于制造「触发进行中又关闭 / 重开」的竞态。"""

    def __init__(self, *args: Any, gate: threading.Event, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._gate = gate

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True):
        self._gate.wait(timeout=5.0)
        return super().get_numpy_image(n_sample=n_sample, skip_first=skip_first)


class _ManualTimer:
    """记录型定时器：不自启，测试可显式触发回调模拟「已排队的旧定时器」。"""

    instances: list["_ManualTimer"] = []

    def __init__(self, interval: float, function: Any, args: Any = None, kwargs: Any = None) -> None:
        self.interval = float(interval)
        self.function = function
        self.args = tuple(args or ())
        self.kwargs = dict(kwargs or {})
        self.daemon = False
        self.cancelled = False
        self.started = False
        self.instances.append(self)

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        """无视 ``cancel`` 直接执行回调（模拟回调已在队列中的真实竞态）。"""
        self.function(*self.args, **self.kwargs)


@pytest.fixture
def manual_timers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[_ManualTimer]]:
    """把 ``acquisition`` 模块用的 ``threading.Timer`` 换成手动定时器。"""
    _ManualTimer.instances = []
    monkeypatch.setattr(threading, "Timer", _ManualTimer)
    yield _ManualTimer.instances


# ---------------------------------------------------------------------------
# (a) 旧 generation 的超时回调不得杀死新会话
# ---------------------------------------------------------------------------
def test_stale_timeout_does_not_close_reopened_session(
    manual_timers: list[_ManualTimer],
) -> None:
    """旧会话遗留的超时回调在新会话中必须被忽略。"""
    warnings: list[str] = []
    gate = threading.Event()
    a_old = SimulatedCamera(0, width=16, height=16)
    b_old = _BlockingCamera(1, width=16, height=16, gate=gate)
    worker = AcquisitionWorker(
        on_warning=warnings.append,
        timeout_s=5.0,
        cameras=[a_old, b_old],
    )
    worker.open_cameras(AcquisitionSettings(width=16, height=16, exposure_us=1000.0))

    trigger = threading.Thread(target=worker.issue_trigger, daemon=True)
    trigger.start()
    deadline = time.monotonic() + 2.0
    while not manual_timers and time.monotonic() < deadline:
        time.sleep(0.005)
    assert manual_timers, "触发未启动配对超时"
    stale = manual_timers[0]
    assert stale.started

    # 采集线程仍卡在旧 B 相机上时关闭并重开一个新会话。
    worker.close_cameras()
    a_new = SimulatedCamera(0, width=16, height=16)
    b_new = SimulatedCamera(1, width=16, height=16)
    worker.open_cameras(
        AcquisitionSettings(width=16, height=16, exposure_us=1000.0),
        cameras=[a_new, b_new],
    )
    # ``open_cameras`` 自身已触发第 1 组，这里再触发第 2 组。
    worker.issue_trigger()
    assert worker.running
    assert worker.group == 2

    # 旧定时器回调此刻才被调度（真实竞态：close 时 cancel 已太晚）。
    stale.fire()
    gate.set()
    trigger.join(timeout=2.0)

    assert worker.running, "旧超时回调关闭了新会话"
    assert worker.rig is not None
    assert not any(SYNC_TIMEOUT_MESSAGE in w for w in warnings), warnings

    # 新会话仍能继续触发下一组。
    worker.issue_trigger()
    assert worker.group == 3
    worker.close_cameras()


# ---------------------------------------------------------------------------
# (b) 超时以曝光预算为依据：长曝光不被误杀，死等仍有界
# ---------------------------------------------------------------------------
def test_pairing_deadline_uses_exposure_budget() -> None:
    """截止时间 = max(固定超时, 曝光 × 系数 + 有界裕量)。"""
    assert pairing_deadline_s(3.0, 0.001) == pytest.approx(3.0)
    long_deadline = pairing_deadline_s(3.0, 10.0)
    assert long_deadline > 10.0
    assert long_deadline < 20.0
    # 配置的短超时仍然是下限。
    assert pairing_deadline_s(0.05, 0.2) > 0.05


def test_long_exposure_slow_frame_is_not_killed() -> None:
    """设备曝光 200 ms 时，350 ms 的慢帧仍在预算内，超时不得误杀。"""
    warnings: list[str] = []
    pairs: list[tuple[CameraFrame, CameraFrame | None]] = []
    worker = AcquisitionWorker(
        on_warning=warnings.append,
        on_pair_ready=lambda a, b: pairs.append((a, b)),
        timeout_s=0.05,
        cameras=[],
    )
    # 预算来自**设备**曝光（打开时沿用），故在构造处给出 200 ms。
    fast = SimulatedCamera(0, width=16, height=16, exposure_time_ms=200.0)
    slow = _DelayCamera(1, width=16, height=16, delay_s=0.35, exposure_time_ms=200.0)
    worker.open_cameras(
        AcquisitionSettings(width=16, height=16, exposure_us=200_000.0),
        cameras=[fast, slow],
    )

    # ``open_cameras`` 已同步触发并等待完第 1 组；慢帧 350 ms 仍在预算内。
    assert worker.running, warnings
    assert not any(SYNC_TIMEOUT_MESSAGE in w for w in warnings), warnings
    assert len(pairs) == 1
    worker.close_cameras()


def test_dead_wait_still_times_out_and_closes_once() -> None:
    """超出曝光预算的真死等仍会超时；慢帧返回后不得再次 close。"""
    warnings: list[str] = []
    worker = AcquisitionWorker(on_warning=warnings.append, timeout_s=0.05, cameras=[])
    # 设备侧短曝光（11 µs）→ 串行之和预算远小于 0.6 s 的死等，超时必须有界。
    fast = _DelayCamera(0, width=16, height=16, delay_s=0.0, exposure_time_ms=0.011)
    slow = _DelayCamera(1, width=16, height=16, delay_s=0.6, exposure_time_ms=0.011)
    started = time.monotonic()
    worker.open_cameras(
        # 1 µs 曝光 → 预算约 0.25 s，远小于 B 的 0.6 s 慢帧：真死等必须有界。
        AcquisitionSettings(width=16, height=16, exposure_us=1.0),
        cameras=[fast, slow],
    )
    elapsed = time.monotonic() - started

    assert warnings == [SYNC_TIMEOUT_MESSAGE], warnings
    assert not worker.running
    assert elapsed < 2.0

    # 设备 IO 互斥：close 要等正在进行的取帧结束，先等关闭真正落地再取基线。
    deadline = time.monotonic() + 2.0
    while (fast.opened or slow.opened) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not fast.opened and not slow.opened, "超时后相机应已关闭"
    # 打开时内部复位 1 次 + 超时关闭 1 次。
    closes = (fast.close_calls, slow.close_calls)
    assert closes == (2, 2), closes
    # 慢帧返回造成的丢弃不得额外 close（close 次数在超时后保持不变）。
    time.sleep(0.7)
    assert (fast.close_calls, slow.close_calls) == closes


# ---------------------------------------------------------------------------
# (c) A/B 曝光与自动曝光分别下发
# ---------------------------------------------------------------------------
def test_rig_applies_per_camera_exposure_and_auto() -> None:
    """``Camera.open`` 的 B 覆盖只作用于 B；runtime 设置可按索引指定。"""
    a = SimulatedCamera(0, width=16, height=16)
    b = SimulatedCamera(1, width=16, height=16)
    rig = Camera(0, [a, b])
    ok, error = rig.open(
        None,
        16,
        16,
        0,
        0,
        exposure_us=1000.0,
        gain=1.0,
        auto_exposure=False,
        exposure_us_b=5000.0,
        auto_exposure_b=False,
    )
    assert ok, error
    assert a.exposure_time_ms == pytest.approx(1.0)
    assert b.exposure_time_ms == pytest.approx(5.0)
    assert a.get_auto_exposure_state()["enabled"] is False
    assert b.get_auto_exposure_state()["enabled"] is False

    # 运行期按索引设置：只改 B。
    assert rig.set_exposure(2000.0, 1)
    assert a.exposure_time_ms == pytest.approx(1.0)
    assert b.exposure_time_ms == pytest.approx(2.0)

    assert rig.set_auto_exposure(True, 0)
    assert a.get_auto_exposure_state()["enabled"] is True
    assert b.get_auto_exposure_state()["enabled"] is False

    # 重开时 B 的自动曝光覆盖只作用于 B（并且不覆盖 A）。
    ok, error = rig.open(
        None,
        16,
        16,
        0,
        0,
        exposure_us=1000.0,
        gain=1.0,
        auto_exposure=False,
        auto_exposure_b=True,
    )
    assert ok, error
    assert a.get_auto_exposure_state()["enabled"] is False
    assert b.get_auto_exposure_state()["enabled"] is True

    assert rig.set_auto_exposure(False, 1)
    assert b.get_auto_exposure_state()["enabled"] is False
    assert rig.set_exposure(3000.0)
    assert rig.get_exposure_ms(0) == pytest.approx(3.0)
    assert rig.get_exposure_ms_all() == pytest.approx([3.0, 3.0])
    rig.close()


def test_worker_settings_reach_each_camera() -> None:
    """打开沿用设备值；只有显式设置才按相机下发。"""
    a = SimulatedCamera(0, width=16, height=16, exposure_time_ms=1.0)
    b = SimulatedCamera(1, width=16, height=16, exposure_time_ms=7.0)
    worker = AcquisitionWorker(cameras=[a, b])
    worker.open_cameras(
        AcquisitionSettings(
            width=16,
            height=16,
            exposure_us=1000.0,
            auto_exposure=False,
            exposure_us_b=25_000.0,
            auto_exposure_b=False,
        ),
        cameras=[a, b],
    )
    assert worker.rig is not None
    # 打开只沿用设备：界面请求的 B=25 ms 没有落设备，B 仍是设备侧 7 ms。
    assert a.exposure_time_ms == pytest.approx(1.0)
    assert b.exposure_time_ms == pytest.approx(7.0)
    assert a.get_auto_exposure_state()["enabled"] is False
    assert b.get_auto_exposure_state()["enabled"] is False
    assert worker.get_exposure_ms_all() == pytest.approx([1.0, 7.0])

    # 显式写入才下发，并且只命中目标相机。
    worker.set_exposure(25_000.0, camera=1)
    assert b.exposure_time_ms == pytest.approx(25.0)
    assert a.exposure_time_ms == pytest.approx(1.0)
    assert worker.get_exposure_ms_all() == pytest.approx([1.0, 25.0])

    # 重开仍不写设备：A/B 的自动曝光保持设备现状。
    worker.open_cameras(
        AcquisitionSettings(
            width=16,
            height=16,
            exposure_us=1000.0,
            auto_exposure=False,
            auto_exposure_b=True,
        ),
        cameras=[a, b],
    )
    assert a.get_auto_exposure_state()["enabled"] is False
    assert b.get_auto_exposure_state()["enabled"] is False

    # 运行期按索引设置：只改对应相机。
    worker.set_auto_exposure(True, 1000.0, camera=0)
    assert a.get_auto_exposure_state()["enabled"] is True
    worker.set_auto_exposure(False, 4000.0, camera=1)
    assert b.get_auto_exposure_state()["enabled"] is False
    assert worker.get_exposure_ms_all() == pytest.approx([1.0, 4.0])
    worker.close_cameras()


# ---------------------------------------------------------------------------
# (d) A/B 相机类型与 cam_id
# ---------------------------------------------------------------------------
def test_worker_creates_typed_cameras_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A/B 类型分别交给 ``create_camera``，``cam_id`` 各不相同。"""
    recorded: list[tuple[str, object]] = []

    def fake_create(camera_type: str, cam_id: object = 0, **kwargs: Any) -> SimulatedCamera:
        recorded.append((camera_type, cam_id))
        return SimulatedCamera(int(cam_id), width=8, height=8)

    monkeypatch.setattr(ccd_common, "create_camera", fake_create)
    worker = AcquisitionWorker(
        camera_type="daheng",
        camera_type_b="ffmpeg",
        cam_id_a=3,
        cam_id_b=7,
    )
    worker.open_cameras(AcquisitionSettings(width=8, height=8))
    assert recorded == [("daheng", 3), ("ffmpeg", 7)]
    assert worker.rig is not None
    assert worker.rig.camera_count == 2
    worker.close_cameras()


def test_worker_rejects_duplicate_cam_ids_before_opening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式重复 ``cam_id`` 且为两台时 fail-fast，且不构造任何设备。"""
    recorded: list[tuple[str, object]] = []

    def fake_create(camera_type: str, cam_id: object = 0, **kwargs: Any) -> SimulatedCamera:
        recorded.append((camera_type, cam_id))
        return SimulatedCamera(int(cam_id), width=8, height=8)

    monkeypatch.setattr(ccd_common, "create_camera", fake_create)
    warnings: list[str] = []
    worker = AcquisitionWorker(
        on_warning=warnings.append,
        camera_type="daheng",
        cam_id_a=2,
        cam_id_b=2,
    )
    worker.open_cameras(AcquisitionSettings(width=8, height=8))

    assert recorded == []
    assert worker.rig is None
    assert not worker.running
    assert any("重复" in message for message in warnings), warnings


def test_worker_allows_same_cam_id_across_different_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``cam_id`` 是后端局部索引：异后端各自的 0 是两台设备，不得判重。"""
    recorded: list[tuple[str, object]] = []

    def fake_create(camera_type: str, cam_id: object = 0, **kwargs: Any) -> SimulatedCamera:
        recorded.append((camera_type, cam_id))
        return SimulatedCamera(int(cam_id), width=8, height=8)

    monkeypatch.setattr(ccd_common, "create_camera", fake_create)
    warnings: list[str] = []
    worker = AcquisitionWorker(
        on_warning=warnings.append,
        camera_type="daheng",
        camera_type_b="miicam",
        cam_id_a=0,
        cam_id_b=0,
    )
    worker.open_cameras(AcquisitionSettings(width=8, height=8))

    assert recorded == [("daheng", 0), ("miicam", 0)]
    assert worker.rig is not None
    assert worker.rig.camera_count == 2
    assert not any("重复" in message for message in warnings), warnings
    worker.close_cameras()


def test_worker_rejects_same_backend_same_cam_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同后端同 ``cam_id`` 是同一台设备，仍须 fail-fast 且不构造设备。"""
    recorded: list[tuple[str, object]] = []

    def fake_create(camera_type: str, cam_id: object = 0, **kwargs: Any) -> SimulatedCamera:
        recorded.append((camera_type, cam_id))
        return SimulatedCamera(int(cam_id), width=8, height=8)

    monkeypatch.setattr(ccd_common, "create_camera", fake_create)
    warnings: list[str] = []
    worker = AcquisitionWorker(
        on_warning=warnings.append,
        camera_type="daheng",
        cam_id_a=0,
        cam_id_b=0,
    )
    worker.open_cameras(AcquisitionSettings(width=8, height=8))

    assert recorded == []
    assert worker.rig is None
    assert not worker.running
    assert any("重复" in message for message in warnings), warnings


# ---------------------------------------------------------------------------
# (e) 单相机与旧配置兼容
# ---------------------------------------------------------------------------
def test_worker_single_camera_type_creates_only_a(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``camera_count=1`` 时只构造 A 相机。"""
    recorded: list[tuple[str, object]] = []

    def fake_create(camera_type: str, cam_id: object = 0, **kwargs: Any) -> SimulatedCamera:
        recorded.append((camera_type, cam_id))
        return SimulatedCamera(int(cam_id), width=8, height=8)

    monkeypatch.setattr(ccd_common, "create_camera", fake_create)
    worker = AcquisitionWorker(camera_type="daheng", camera_count=1)
    worker.open_cameras(AcquisitionSettings(width=8, height=8))
    assert recorded == [("daheng", 0)]
    assert worker.camera_count == 1
    worker.close_cameras()


def test_acquisition_settings_positional_fields_unchanged() -> None:
    """新增字段追加在末尾，旧的位置参数含义不变。"""
    settings = AcquisitionSettings(24, 32, 1, 2, 5000.0, 1.5, 2.5, True, False)
    assert (settings.width, settings.height) == (24, 32)
    assert (settings.offset_x, settings.offset_y) == (1, 2)
    assert settings.exposure_us == pytest.approx(5000.0)
    assert settings.gain_a == pytest.approx(1.5)
    assert settings.gain_b == pytest.approx(2.5)
    assert settings.auto_exposure is True
    assert settings.simulate is False
    assert settings.exposure_us_b is None
    assert settings.auto_exposure_b is None
    assert settings.exposure_us_for(0) == pytest.approx(5000.0)
    assert settings.exposure_us_for(1) == pytest.approx(5000.0)
    assert settings.auto_exposure_for(1) is True

    extended = AcquisitionSettings(
        400, 400, 0, 0, 1000.0, 1.0, 1.0, False, False, 9000.0, False
    )
    assert extended.exposure_us_for(1) == pytest.approx(9000.0)
    assert extended.auto_exposure_for(1) is False


def test_worker_legacy_positional_construction() -> None:
    """旧的三位置参数构造与单相机采集链路保持不变。"""
    pairs: list[tuple[CameraFrame, CameraFrame | None]] = []
    worker = AcquisitionWorker(
        None,
        lambda a, b: pairs.append((a, b)),
        None,
    )
    camera = SimulatedCamera(0, width=16, height=16)
    worker.open_cameras(AcquisitionSettings(width=16, height=16), cameras=[camera])
    assert worker.camera_count == 1
    # ``open_cameras`` 已触发第 1 组；单相机只产生 (a, None) 一次配对。
    assert len(pairs) == 1
    assert pairs[0][1] is None
    worker.close_cameras()
