"""离线回归：关闭竞态下相机不再被取帧、也不抛 ``CameraError``。

覆盖三类运行期问题：

* 模拟相机 ``open → start → trigger`` 正常配对取帧，不出现「模拟相机未打开」；
* 采集中并发 :meth:`AcquisitionWorker.close_cameras` / :meth:`open_cameras`，
  触发线程不抛异常、不产生 error 级日志（关闭竞态只在 warning 里留痕）；
* :meth:`Camera.close` / :meth:`Camera.stop` 之后的触发是安全空操作，
  组号与帧数都不再变化。

全离线：只用 :class:`SimulatedCamera`，不访问真实硬件或 SDK。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from loguru import logger

from ao_shaping.tools.dual_spot_fsm.acquisition import AcquisitionWorker
from ao_shaping.tools.dual_spot_fsm.camera import Camera, CameraError, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.types import AcquisitionSettings, CameraFrame


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def _messages(records: list[dict[str, Any]], level: str | None = None) -> list[str]:
    """按级别筛选日志消息文本；``level=None`` 时返回全部。"""
    return [
        str(record["message"])
        for record in records
        if level is None or record["level"].name == level
    ]


def _assert_no_camera_error(records: list[dict[str, Any]]) -> None:
    """断言没有「模拟相机未打开」或「软件触发失败」的 error 级日志。"""
    errors = _messages(records, "ERROR")
    assert not [m for m in errors if "模拟相机未打开" in m], errors
    assert not [m for m in errors if "软件触发失败" in m], errors


class _SlowSimulatedCamera(SimulatedCamera):
    """取帧前先睡 ``delay_s``，放大关闭竞态的命中窗口。"""

    def __init__(self, *args: Any, delay_s: float = 0.002, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._delay_s = float(delay_s)

    def get_numpy_image(
        self, n_sample: int = 1, skip_first: bool = True
    ) -> np.ndarray:
        time.sleep(self._delay_s)
        return super().get_numpy_image(n_sample=n_sample, skip_first=skip_first)


def _sim_pair(width: int, height: int) -> list[SimulatedCamera]:
    return [
        SimulatedCamera(0, width=width, height=height),
        SimulatedCamera(1, width=width, height=height),
    ]


@pytest.fixture
def log_records() -> Iterator[list[dict[str, Any]]]:
    """临时挂一个 loguru sink，按记录收集消息（收尾必定移除）。"""
    records: list[dict[str, Any]] = []

    def _sink(message: Any) -> None:
        records.append(message.record)

    handler_id = logger.add(_sink, level="DEBUG", format="{message}")
    try:
        yield records
    finally:
        logger.remove(handler_id)


# ---------------------------------------------------------------------------
# (a) 模拟相机正常链路：open → start → trigger → 取帧
# ---------------------------------------------------------------------------
def test_simulated_camera_trigger_delivers_frames_without_camera_error(
    log_records: list[dict[str, Any]],
) -> None:
    """模拟相机软件触发一次，两台各来一帧且无 ``CameraError``。"""
    frames: list[CameraFrame] = []
    rig = Camera(0, _sim_pair(64, 64), on_frame=frames.append)
    try:
        ok, error = rig.open(None, 64, 64, 0, 0, 1000.0, 1.0, False)
        assert ok, error
        ok, error = rig.start()
        assert ok, error
        ok, error = rig.trigger()
        assert ok, error
        assert len(frames) == 2
        assert [frame.camera for frame in frames] == [0, 1]
        assert all(frame.image.shape == (64, 64) for frame in frames)
    finally:
        rig.close()
    _assert_no_camera_error(log_records)


# ---------------------------------------------------------------------------
# (b) 运行中并发 close / 重复 open：不抛 CameraError、不打 error 级日志
# ---------------------------------------------------------------------------
def test_concurrent_close_and_reopen_has_no_camera_error(
    log_records: list[dict[str, Any]],
) -> None:
    """采集中反复关闭 / 重开，后台触发线程不抛异常且无 error 级日志。"""
    width, height = 48, 48
    settings = AcquisitionSettings(width=width, height=height, simulate=True)
    cameras = [
        _SlowSimulatedCamera(0, width=width, height=height, delay_s=0.002),
        _SlowSimulatedCamera(1, width=width, height=height, delay_s=0.002),
    ]
    worker = AcquisitionWorker(timeout_s=0.5, cameras=cameras)
    stop = threading.Event()
    thread_errors: list[BaseException] = []

    def _trigger_loop() -> None:
        try:
            while not stop.is_set():
                worker.issue_trigger()
        except BaseException as exc:  # 收集线程异常供断言
            thread_errors.append(exc)

    worker.open_cameras(settings)
    trigger_thread = threading.Thread(
        target=_trigger_loop, name="dsfsm-trigger-race", daemon=True
    )
    trigger_thread.start()
    try:
        for _ in range(20):
            worker.close_cameras()
            worker.open_cameras(settings)
    finally:
        stop.set()
        trigger_thread.join(timeout=5.0)
        worker.shutdown()

    assert not trigger_thread.is_alive()
    assert thread_errors == []
    _assert_no_camera_error(log_records)


# ---------------------------------------------------------------------------
# (c) 关闭 / 停止后的触发是安全空操作
# ---------------------------------------------------------------------------
def test_trigger_after_close_is_noop(log_records: list[dict[str, Any]]) -> None:
    """close 之后的 trigger 不取帧、不抛错、不改组号与帧数。"""
    frames: list[CameraFrame] = []
    rig = Camera(0, _sim_pair(32, 32), on_frame=frames.append)
    try:
        ok, error = rig.open(None, 32, 32, 0, 0, 1000.0, 1.0, False)
        assert ok, error
        ok, error = rig.start()
        assert ok, error
        ok, error = rig.trigger()
        assert ok, error
        delivered = len(frames)
        group_before = rig.group
        assert delivered == 2

        rig.close()
        assert rig.running is False

        ok, error = rig.trigger()
        assert ok is False, error
        ok, error = rig.trigger(group=99)
        assert ok is False, error
        assert len(frames) == delivered
        assert rig.group == group_before
    finally:
        rig.close()

    warnings = _messages(log_records, "WARNING")
    assert any("跳过触发" in message for message in warnings), warnings
    _assert_no_camera_error(log_records)


def test_trigger_after_stop_is_noop(log_records: list[dict[str, Any]]) -> None:
    """stop 之后的 trigger 同样不取帧，且 pending 组号已清空。"""
    frames: list[CameraFrame] = []
    rig = Camera(0, _sim_pair(32, 32), on_frame=frames.append)
    try:
        ok, _ = rig.open(None, 32, 32, 0, 0, 1000.0, 1.0, False)
        assert ok
        ok, _ = rig.start()
        assert ok
        ok, _ = rig.trigger()
        assert ok
        delivered = len(frames)

        rig.stop()
        assert rig.running is False
        ok, _ = rig.trigger()
        assert ok is False
        assert len(frames) == delivered

        # 重新 start 后组号接着递增，说明 stop 已清空 pending 且未残留触发。
        ok, _ = rig.start()
        assert ok
        before = rig.group
        ok, _ = rig.trigger()
        assert ok
        assert rig.group == before + 1
    finally:
        rig.close()
    _assert_no_camera_error(log_records)


# ---------------------------------------------------------------------------
# (d) 从未打开的相机 close 安全：不抛异常、原始 open 错误不被掩盖
# ---------------------------------------------------------------------------
def test_close_never_opened_camera_is_safe() -> None:
    """未打开过驱动后端的相机，``Camera.close()`` 必须静默安全。

    回归 lead 复现的链路：open 失败后 ``rig.close()`` 会对从未打开的相机
    调 ``_disable_software_trigger`` / ``camera.close()``；驱动层的未初始化
    访问会抛 ``CameraError``。这些异常必须被吞掉（warning 留痕），绝不能
    从 :meth:`Camera.close` 逃逸并掩盖真正的 open 错误。
    """
    class _NeverOpened(SimulatedCamera):
        """模拟「构造存在但从未成功打开」的后端相机。"""

        def set_trigger_mode(self, enabled: bool) -> None:
            raise CameraError("camera not initialized")

        def close(self) -> None:
            raise CameraError("camera not initialized")

    # 只构造 rig（相机存在于 _cameras），从不调用 open/start。
    rig = Camera(0, [_NeverOpened(0, width=16, height=16)])
    rig.close()  # 必须不抛异常
    assert rig.running is False

    ok, error = rig.trigger()
    assert ok is False
    assert "相机未在采集" in error, error


def test_open_failure_close_chain_does_not_mask_original_error(
    log_records: list[dict[str, Any]],
) -> None:
    """open 失败后 close 链上的异常不得掩盖原始 open 错误。

    ``AcquisitionWorker.open_cameras`` 失败路径会对 rig 补一次 close；若
    close 链再抛异常（模拟相机 close 失败），界面收到的 warning 必须仍是
    原始 open 错误，而不是 close 链的异常。
    """
    class _OpenThenCloseFails(SimulatedCamera):
        def open(self) -> None:
            raise CameraError("模拟 open 失败根因")

        def close(self) -> None:
            raise CameraError("close 链异常")

    warnings: list[str] = []
    worker = AcquisitionWorker(
        timeout_s=0.5,
        cameras=[_OpenThenCloseFails(0, width=16, height=16)],
        on_warning=warnings.append,
    )
    settings = AcquisitionSettings(width=16, height=16, simulate=True)
    worker.open_cameras(settings)  # 不得再抛（guard 吞掉 close 链异常）
    worker.shutdown()

    assert worker.running is False
    assert any("无法保留现有配置打开" in message for message in warnings), warnings
    assert any("模拟 open 失败根因" in message for message in warnings), warnings


# ---------------------------------------------------------------------------
# 界面侧相机类型设置入口
# ---------------------------------------------------------------------------
def test_set_camera_type_refused_while_running(
    log_records: list[dict[str, Any]],
) -> None:
    """采集中拒绝改相机类型；空闲时可改。

    用注入的模拟相机让 open 真正成功（running 置真），使「运行期拒绝修改」
    分支被实际走到；不构造任何真实 Daheng 实例。
    """
    width, height = 16, 16
    settings = AcquisitionSettings(width=width, height=height, simulate=True)
    worker = AcquisitionWorker(timeout_s=0.5, cameras=_sim_pair(width, height))
    worker.set_camera_type("daheng")
    assert worker._camera_type == "daheng"

    worker.open_cameras(settings)
    assert worker.running is True
    try:
        worker.set_camera_type("miicam")
        assert worker._camera_type == "daheng"
    finally:
        worker.shutdown()
    assert worker.running is False
    worker.set_camera_type(None)
    assert worker._camera_type is None
    worker.set_camera_type("miicam")
    assert worker._camera_type == "miicam"

    warnings = _messages(log_records, "WARNING")
    assert any("拒绝修改相机类型" in message for message in warnings), warnings
    _assert_no_camera_error(log_records)
