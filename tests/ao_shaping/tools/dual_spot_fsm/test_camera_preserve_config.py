"""离线回归：打开相机沿用设备现有配置，A/B 开窗与曝光以设备真值为准。

覆盖（全部使用仿真相机 / 记录写操作的 spy，不访问 SDK、硬件或 Qt）：

* ``AcquisitionWorker.open_cameras`` 走 ``open_existing_configuration``，打开
  时不写曝光 / 开窗 / 自动曝光 / 增益，界面设置值不覆盖设备现有配置；
* 模拟相机默认 1 ms 曝光、构造全幅开窗，``get_window`` 返回真当前值，重开
  不复位；
* ``get_window_all`` 逐台回读、不可回读的相机返回 ``None``；``set_window``
  支持单台写入，``camera=None`` 保留旧的广播语义；
* 显式曝光写入只命中指定相机，自动曝光的相机被跳过（AE 只回读不写）；
* 配对预算按 A、B **串行**曝光之和计算，且每次触发前重新回读设备曝光；
* 设备 IO 锁使 ``close`` 等待进行中的曝光回读，回读释放在有界时间内完成。
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from ao_shaping.tools.dual_spot_fsm.acquisition import (
    AcquisitionWorker,
    pairing_deadline_s,
)
from ao_shaping.tools.dual_spot_fsm.camera import Camera, CameraError, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.types import AcquisitionSettings


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
class _SpyCamera(SimulatedCamera):
    """预置设备配置并记录参数写操作（曝光 / 开窗 / 自动曝光 / 增益）。"""

    def __init__(
        self,
        cam_id: int = 0,
        *,
        exposure_time_ms: float = 1.0,
        window: tuple[tuple[int, int], tuple[int, int]] | None = None,
        auto_enabled: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(cam_id, exposure_time_ms=exposure_time_ms, **kwargs)
        self.writes: list[str] = []
        self.open_calls = 0
        self.open_existing_calls = 0
        self.close_calls = 0
        self._in_preserve_open = False
        self.device_window = window or (
            (self.cam_width, self.cam_height),
            (self.cam_width // 2, self.cam_height // 2),
        )
        if auto_enabled:
            super().enable_auto_exposure(True)

    def open(self) -> None:
        # 保留打开内部也会打开设备，但那是后端实现细节，不计入「显式 open」。
        if not self._in_preserve_open:
            self.open_calls += 1
        super().open()

    def open_existing_configuration(self) -> None:
        self.open_existing_calls += 1
        self._in_preserve_open = True
        try:
            super().open_existing_configuration()
        finally:
            self._in_preserve_open = False

    def close(self) -> None:
        self.close_calls += 1
        super().close()

    def reset_exposure_time(self, time_ms: float) -> float:
        self.writes.append("exposure")
        return super().reset_exposure_time(time_ms)

    def reset_window(
        self,
        center: tuple[int, int],
        size: tuple[int, int],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        self.writes.append("window")
        effective = super().reset_window(center, size)
        self.device_window = effective
        return effective

    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        self.writes.append("auto_exposure")
        return super().enable_auto_exposure(enable, mode)

    def set_gain(self, gain: float) -> bool:
        self.writes.append("gain")
        return super().set_gain(gain)

    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return self.device_window


class _NoWindowCamera(SimulatedCamera):
    """开窗不可回读的设备：``get_window`` 抛 ``CameraError``。"""

    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        raise CameraError("此设备不支持开窗回读")


class _BlockingReadCamera(_SpyCamera):
    """曝光回读阻塞在事件上，用于证明 close 与回读被 IO 锁串行。"""

    def __init__(self, cam_id: int = 0, **kwargs: Any) -> None:
        super().__init__(cam_id, **kwargs)
        self.read_entered = threading.Event()
        self.release = threading.Event()

    def get_exposure_time_ms(self) -> float:
        self.read_entered.set()
        if not self.release.wait(5.0):
            raise CameraError("测试未释放被阻塞的曝光回读")
        return super().get_exposure_time_ms()


class _UnsupportedPreserveCamera(_SpyCamera):
    """后端未实现保留打开：与驱动基类默认行为一致，抛 ``CameraError``。"""

    def open_existing_configuration(self) -> None:
        self.open_existing_calls += 1
        raise CameraError("此后端不支持保留现有配置打开")


class _OrderCamera(_SpyCamera):
    """把设备操作按发生顺序记进共享列表；取帧可阻塞在事件上。"""

    def __init__(self, cam_id: int = 0, *, log: list[str], **kwargs: Any) -> None:
        super().__init__(cam_id, **kwargs)
        self._log = log
        self.grab_entered = threading.Event()
        self.grab_release = threading.Event()

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True):
        self._log.append("trigger")
        self.grab_entered.set()
        if not self.grab_release.wait(5.0):
            raise CameraError("测试未释放被阻塞的取帧")
        return super().get_numpy_image(n_sample=n_sample, skip_first=skip_first)

    def reset_exposure_time(self, time_ms: float) -> float:
        self._log.append("write")
        return super().reset_exposure_time(time_ms)

    def get_exposure_time_ms(self) -> float:
        self._log.append("read")
        return super().get_exposure_time_ms()

    def close(self) -> None:
        self._log.append("close")
        super().close()


# ---------------------------------------------------------------------------
# (a) 打开沿用设备现有配置
# ---------------------------------------------------------------------------
def test_worker_open_preserves_existing_device_configuration() -> None:
    """打开必须走保留配置路径，界面曝光 / 开窗不覆盖设备现有值。"""
    a = _SpyCamera(
        0,
        width=400,
        height=400,
        exposure_time_ms=3.0,
        window=((320, 240), (200, 160)),
    )
    b = _SpyCamera(
        1,
        width=400,
        height=400,
        exposure_time_ms=7.0,
        window=((160, 120), (80, 60)),
    )
    worker = AcquisitionWorker(cameras=[a, b], timeout_s=1.0)
    settings = AcquisitionSettings(
        width=400,
        height=400,
        offset_x=100,
        offset_y=50,
        exposure_us=1000.0,
        exposure_us_b=2500.0,
        auto_exposure=False,
        auto_exposure_b=False,
    )
    try:
        worker.open_cameras(settings)
        assert a.open_existing_calls == 1, "打开必须走 open_existing_configuration"
        assert a.open_calls == 0
        assert a.writes == [], a.writes
        assert b.writes == [], b.writes
        # 设备真值原样保留，界面请求值（400×400 @ 300,250）没有落设备。
        assert worker.get_exposure_ms_all() == pytest.approx([3.0, 7.0])
        assert worker.get_window_all() == [
            ((320, 240), (200, 160)),
            ((160, 120), (80, 60)),
        ]
        assert settings.window_for(0) == ((400, 400), (300, 250))
        assert settings.window_for(1) == ((400, 400), (300, 250))
    finally:
        worker.close_cameras()


def test_simulated_camera_keeps_configuration_across_open() -> None:
    """模拟相机默认 1 ms / 全幅；保留打开与重开都不复位设备值。"""
    sim = SimulatedCamera(0, width=64, height=48)
    sim.open()
    assert sim.exposure_time_ms == pytest.approx(1.0)
    assert sim.get_window() == ((64, 48), (32, 24))

    sim.reset_window((20, 15), (32, 24))
    sim.reset_exposure_time(5.0)
    assert sim.get_window() == ((32, 24), (20, 15))

    # 显式走后端的保留打开接口：不得复位曝光 / 开窗。
    sim.close()
    sim.open_existing_configuration()
    assert sim.opened is True
    assert sim.exposure_time_ms == pytest.approx(5.0)
    assert sim.get_window() == ((32, 24), (20, 15))

    # 普通 open 同样不复位（重开沿用设备值）。
    sim.open()
    assert sim.exposure_time_ms == pytest.approx(5.0)
    assert sim.get_window() == ((32, 24), (20, 15))


def test_preserve_open_fails_when_backend_does_not_support_it() -> None:
    """后端不支持保留打开时明确失败：不偷偷退回 ``open()`` 重写配置。"""
    unsupported = _UnsupportedPreserveCamera(0, width=32, height=32)
    warnings: list[str] = []
    worker = AcquisitionWorker(
        cameras=[unsupported], timeout_s=1.0, on_warning=warnings.append
    )
    try:
        worker.open_cameras(AcquisitionSettings(width=32, height=32))
        assert worker.running is False
        assert unsupported.open_calls == 0, "不得回退到 open() 重写设备配置"
        assert unsupported.open_existing_calls == 1
        assert unsupported.writes == []
        assert warnings, "打开失败必须上报"
        assert "保留现有配置打开" in warnings[0], warnings
        assert "A" in warnings[0], warnings
        assert worker.rig is None
    finally:
        worker.close_cameras()
        worker.shutdown()


# ---------------------------------------------------------------------------
# (b) 开窗：单台写入 / 失败 None / 旧广播语义
# ---------------------------------------------------------------------------
def test_set_window_writes_only_requested_camera() -> None:
    """``camera=1`` 只写 B；``camera=None`` 保留旧的广播行为。"""
    a = _SpyCamera(0, width=64, height=64)
    b = _SpyCamera(1, width=64, height=64)
    worker = AcquisitionWorker(cameras=[a, b], timeout_s=1.0)
    try:
        worker.open_cameras(AcquisitionSettings(width=64, height=64))
        assert a.writes == [] and b.writes == [], (a.writes, b.writes)

        worker.set_window(((40, 30), (20, 15)), camera=1)
        assert b.writes == ["window"]
        assert a.writes == []
        assert worker.get_window_all() == [
            ((64, 64), (32, 32)),
            ((40, 30), (20, 15)),
        ]

        worker.set_window(((48, 32), (24, 16)))
        assert a.writes == ["window"]
        assert b.writes == ["window", "window"]
        assert worker.get_window_all() == [
            ((48, 32), (24, 16)),
            ((48, 32), (24, 16)),
        ]
    finally:
        worker.close_cameras()


def test_get_window_all_reports_unreadable_as_none() -> None:
    """不可回读的设备返回 ``None``，不伪造界面值。"""
    a = _SpyCamera(0, width=32, height=32, window=((24, 16), (12, 8)))
    b = _NoWindowCamera(1, width=32, height=32)
    worker = AcquisitionWorker(cameras=[a, b], timeout_s=1.0)
    try:
        worker.open_cameras(AcquisitionSettings(width=32, height=32))
        windows = worker.get_window_all()
        assert windows[0] == ((24, 16), (12, 8))
        assert windows[1] is None
    finally:
        worker.close_cameras()


# ---------------------------------------------------------------------------
# (c) 曝光：单台显式写、AE 只回读、预算按串行之和
# ---------------------------------------------------------------------------
def test_explicit_exposure_write_hits_only_one_camera() -> None:
    """``set_exposure(..., camera=1)`` 只改 B，A 的设备曝光保持不变。"""
    a = _SpyCamera(0, width=32, height=32, exposure_time_ms=4.0)
    b = _SpyCamera(1, width=32, height=32, exposure_time_ms=6.0)
    worker = AcquisitionWorker(cameras=[a, b], timeout_s=1.0)
    try:
        worker.open_cameras(AcquisitionSettings(width=32, height=32))
        assert a.writes == [] and b.writes == [], (a.writes, b.writes)

        worker.set_exposure(2000.0, camera=1)
        assert b.writes == ["exposure"]
        assert a.writes == []
        assert worker.get_exposure_ms_all() == pytest.approx([4.0, 2.0])
    finally:
        worker.close_cameras()


def test_open_reads_auto_exposure_without_writing() -> None:
    """打开只回读 AE 状态；设备端 AE 的相机被显式曝光跳过。"""
    a = _SpyCamera(0, width=8, height=8)
    b = _SpyCamera(1, width=8, height=8, auto_enabled=True)
    worker = AcquisitionWorker(cameras=[a, b], timeout_s=1.0)
    try:
        worker.open_cameras(
            AcquisitionSettings(width=8, height=8, auto_exposure_b=False)
        )
        assert a.writes == [] and b.writes == [], (a.writes, b.writes)
        assert b.get_auto_exposure_state()["enabled"] is True

        # B 的设备端 AE 处于开启：显式曝光必须被跳过（AE 回读生效）。
        worker.set_exposure(2000.0, camera=1)
        assert b.writes == []
        assert b.exposure_time_ms == pytest.approx(1.0)

        # A 不在 AE：显式写只命中 A。
        worker.set_exposure(3000.0, camera=0)
        assert a.writes == ["exposure"]
        assert b.writes == []
    finally:
        worker.close_cameras()


def test_exposure_budget_sums_serial_devices_and_refreshes_before_trigger() -> None:
    """预算 = A+B 串行曝光之和；每次触发前重新回读设备曝光。"""
    a = _SpyCamera(0, width=8, height=8, exposure_time_ms=300.0)
    b = _SpyCamera(1, width=8, height=8, exposure_time_ms=500.0)
    worker = AcquisitionWorker(cameras=[a, b], timeout_s=0.1)
    try:
        worker.open_cameras(AcquisitionSettings(width=8, height=8, exposure_us=1000.0))
        rig = worker.rig
        assert rig is not None
        assert rig.exposure_budget_s == pytest.approx(0.8)
        assert worker._pairing_deadline_s() == pytest.approx(
            pairing_deadline_s(0.1, 0.8)
        )

        # 设备端在两次触发之间被改曝光：下一次触发前必须重新回读。
        b.reset_exposure_time(20.0)
        worker.issue_trigger()
        assert rig.exposure_budget_s == pytest.approx(0.32)
    finally:
        worker.close_cameras()


# ---------------------------------------------------------------------------
# (d) 设备 IO 锁：读 / 写 / 触发 / 关闭硬串行（有界释放）
# ---------------------------------------------------------------------------
def test_device_io_is_hard_serialized_across_trigger_write_read() -> None:
    """取帧进行中不得插入曝光写 / 读；释放后写读才依次落到设备。"""
    log: list[str] = []
    cam = _OrderCamera(0, log=log, width=8, height=8, exposure_time_ms=2.0)
    rig = Camera(0, [cam])
    ok, error = rig.open(
        None, 8, 8, 0, 0, 1000.0, 1.0, False, preserve_configuration=True
    )
    assert ok, error
    ok, error = rig.start()
    assert ok, error
    log.clear()

    trigger = threading.Thread(target=rig.trigger, args=(1,), daemon=True)
    trigger.start()
    assert cam.grab_entered.wait(2.0), "触发未进入设备取帧"

    writer = threading.Thread(target=rig.set_exposure, args=(2000.0, 0), daemon=True)
    reader = threading.Thread(target=rig.get_exposure_ms_all, daemon=True)
    writer.start()
    reader.start()
    time.sleep(0.1)
    assert log == ["trigger"], f"取帧未完成时不得插入其它设备操作: {log}"
    assert writer.is_alive() and reader.is_alive(), "写 / 读应被 IO 锁挡住"

    cam.grab_release.set()
    for thread in (trigger, writer, reader):
        thread.join(5.0)
        assert not thread.is_alive(), "设备操作未被有界释放"
    # 触发最先完成，写 / 读只能排在其后（二者相对顺序不保证）。
    assert log[0] == "trigger", log
    assert sorted(log[1:]) == ["read", "write"], log
    assert rig.get_exposure_ms(0) == pytest.approx(2.0)


def test_close_waits_for_inflight_trigger() -> None:
    """取帧进行中时 close 必须等待，并在取帧结束后才关闭设备。"""
    log: list[str] = []
    cam = _OrderCamera(0, log=log, width=8, height=8, exposure_time_ms=2.0)
    rig = Camera(0, [cam])
    ok, error = rig.open(
        None, 8, 8, 0, 0, 1000.0, 1.0, False, preserve_configuration=True
    )
    assert ok, error
    ok, error = rig.start()
    assert ok, error
    log.clear()

    trigger = threading.Thread(target=rig.trigger, args=(1,), daemon=True)
    trigger.start()
    assert cam.grab_entered.wait(2.0), "触发未进入设备取帧"

    closer = threading.Thread(target=rig.close, daemon=True)
    closer.start()
    time.sleep(0.1)
    assert closer.is_alive(), "取帧未结束时 close 不应完成"
    assert log == ["trigger"], f"close 不得与取帧并发: {log}"

    cam.grab_release.set()
    trigger.join(5.0)
    closer.join(5.0)
    assert not trigger.is_alive() and not closer.is_alive(), "设备操作未被有界释放"
    assert log == ["trigger", "close"], log


def test_close_waits_for_inflight_device_read() -> None:
    """曝光回读进行中时 close 必须等待；释放后两者都在有界时间内完成。"""
    cam = _BlockingReadCamera(0, width=8, height=8, exposure_time_ms=2.0)
    rig = Camera(0, [cam])
    ok, error = rig.open(
        None,
        8,
        8,
        0,
        0,
        1000.0,
        1.0,
        False,
        preserve_configuration=True,
    )
    assert ok, error
    cam.close_calls = 0

    reader = threading.Thread(target=rig.refresh_exposure, daemon=True)
    reader.start()
    assert cam.read_entered.wait(2.0), "曝光回读未进入设备"

    closer = threading.Thread(target=rig.close, daemon=True)
    closer.start()
    time.sleep(0.05)
    assert closer.is_alive(), "设备回读未结束时 close 不应完成"
    assert cam.close_calls == 0, "IO 锁必须阻止 close 与回读并发"

    cam.release.set()
    reader.join(5.0)
    closer.join(5.0)
    assert not reader.is_alive(), "回读未被有界释放"
    assert not closer.is_alive(), "close 未被有界释放"
    assert cam.close_calls == 1