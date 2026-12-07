"""离线测试: 大恒相机触发接口 (BaseCamera 契约 + 假 SDK 行为)。

手册 V1.0.28 确认的事实: Line0 为光耦隔离输入 (逻辑 1 需 5-24 V);
TriggerSource 可选 Line0 / Line2 / Line3 / Software; TriggerSelector 仅
FrameStart / FrameBurstStart (**没有 EXPOSURE_START**); 切换触发模式无需
AcquisitionStop。这里用假 SDK 锁住这些写入值, 并覆盖两个关键行为:

* 触发模式与连续模式下 ``__take_one_shot`` 都必须**有界等待**, 超时抛 ``CameraError``;
* 连续模式坏帧跳过、改曝光丢 3 帧的既有不变量不变。

不打开任何设备。
"""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest

from ao_shaping.drivers.ccd.base import BaseCamera, CameraError
from ao_shaping.drivers.ccd.daheng import constants


class _PlainCamera(BaseCamera):
    """无触发能力的假后端: 基类默认方法必须报 CameraError。"""

    def __init__(self) -> None:
        super().__init__(cam_id=0, exposure_time_ms=1.0)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        pass

    def initialize(self) -> None:
        pass

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def reset_exposure_time(self, time_ms: float) -> float:
        return time_ms

    def reset_window(self, center, size):
        return (0, 0), (0, 0)

    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> None:
        pass

    def get_auto_exposure_state(self) -> dict:
        return {}

    def set_auto_exposure_range(self, **kwargs) -> None:
        pass

    @staticmethod
    def get_cam_list() -> list:
        return []

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        return np.zeros((2, 2), dtype=np.uint8)


class _FakeEnumFeature:
    """gxipy ``EnumFeature`` 的最小替身: ``get()`` 返回 ``(值, 符号)``。"""

    def __init__(self, value: int, *, refuse_value: int | None = None) -> None:
        self.value = int(value)
        self.refuse_value = refuse_value
        self.set_calls: list[int] = []

    def set(self, value: int) -> None:
        value = int(value)
        self.set_calls.append(value)
        if self.refuse_value is not None and value == int(self.refuse_value):
            # gxipy 对不支持的枚举值只 print 噪声, 不抛异常、保留旧值。
            return
        self.value = value

    def get(self) -> tuple[int, str]:
        return (self.value, f"value-{self.value}")


class _FakeCommandFeature:
    def __init__(self) -> None:
        self.calls = 0

    def send_command(self) -> None:
        self.calls += 1


class _FakeFrame:
    def __init__(self, status: Any, payload: int = 7) -> None:
        self._status = status
        self._payload = payload

    def get_status(self) -> Any:
        return self._status

    def get_numpy_array(self) -> np.ndarray:
        return np.full((2, 2), self._payload, dtype=np.uint8)


class _FakeStream:
    def __init__(self, cam: "_FakeCam") -> None:
        self._cam = cam

    def get_image(self, timeout: int | None = None) -> _FakeFrame | None:
        self._cam.timeout_args.append(timeout)
        return self._cam.pop_frame()


class _FakeCam:
    def __init__(self, success_token: Any, *, refuse_mode_value: int | None = None) -> None:
        self.TriggerSelector = _FakeEnumFeature(
            constants.GxTriggerSelectorEntry.FRAME_BURST_START.value
        )
        self.TriggerMode = _FakeEnumFeature(0, refuse_value=refuse_mode_value)
        self.TriggerSource = _FakeEnumFeature(constants.GxTriggerSourceEntry.LINE0.value)
        self.TriggerActivation = _FakeEnumFeature(
            constants.GxTriggerActivationEntry.FALLING_EDGE.value
        )
        self.TriggerSoftware = _FakeCommandFeature()
        self.frames: list[_FakeFrame] = []
        self.no_frames = False  # True = 假 SDK 永远等不到一帧 (模拟无触发)
        self.timeout_args: list[int | None] = []
        self.data_stream = [_FakeStream(self)]
        self._success = success_token
        self.stream_calls: list[str] = []
        self.exposure_us = 20_000
        self.stale_frames = 0
        self.pending: list[_FakeFrame] = []
        self.ExposureTime = self  # reset_exposure_time 只读写 .set/.get

    def set(self, us: int) -> None:
        if int(us) != self.exposure_us:
            for _ in range(self.stale_frames):
                self.pending.append(_FakeFrame(self._success, 20))
            self.exposure_us = int(us)

    def get(self) -> int:
        return self.exposure_us

    def push_frame(self) -> None:
        self.frames.append(_FakeFrame(self._success))

    def stream_off(self) -> None:
        self.stream_calls.append("off")

    def stream_on(self) -> None:
        self.stream_calls.append("on")

    def pop_frame(self) -> _FakeFrame | None:
        if self.no_frames:
            return None
        if self.pending:
            return self.pending.pop(0)
        if self.frames:
            return self.frames.pop(0)
        # 假 SDK 总有帧可取 (实验系统取流中 get_image 会阻塞到下一帧); 不返回 None,
        # 否则连续模式的 while True 会在这个测试里死等。
        return _FakeFrame(self._success, 20)


def _make_cam(monkeypatch, *, refuse_mode_value: int | None = None, exposure_ms: float = 20.0):
    """构造接上假相机的 DahengCamera (不碰真实 SDK)。"""
    from ao_shaping.drivers.ccd.daheng import driver as daheng_driver

    fake_gx = types.SimpleNamespace(
        GxFrameStatusList=types.SimpleNamespace(SUCCESS="fake-success")
    )
    monkeypatch.setattr(daheng_driver, "gx", fake_gx)
    cam = daheng_driver.DahengCamera(cam_id=0, exposure_time_ms=exposure_ms)
    mock = _FakeCam(fake_gx.GxFrameStatusList.SUCCESS, refuse_mode_value=refuse_mode_value)
    cam.cam = mock
    cam._acquisition_on = True
    cam.trigger_frame_timeout_s = 0.05
    return cam, mock


def test_base_trigger_methods_reject_unsupported_backend():
    """基类默认抛 CameraError, 不静默 no-op。"""
    cam = _PlainCamera()
    with pytest.raises(CameraError, match="trigger mode"):
        cam.set_trigger_mode(True)
    with pytest.raises(CameraError, match="trigger source"):
        cam.set_trigger_source("line0")
    with pytest.raises(CameraError, match="trigger activation"):
        cam.set_trigger_activation(True)
    with pytest.raises(CameraError, match="software trigger"):
        cam.trigger_software()


class TestTriggerMode:
    def test_switching_mode_sets_frame_start_selector_and_reads_back(self, monkeypatch):
        """切模式只写 TriggerSelector=FrameStart 与 TriggerMode=On/Off, 不停流。"""
        cam, mock = _make_cam(monkeypatch)

        cam.set_trigger_mode(True)
        assert mock.TriggerSelector.set_calls == [
            constants.GxTriggerSelectorEntry.FRAME_START.value
        ]
        assert mock.TriggerMode.set_calls == [constants.GxTriggerModeEntry.ON.value]
        assert cam._trigger_enabled is True

        cam.set_trigger_mode(False)
        assert mock.TriggerMode.set_calls == [
            constants.GxTriggerModeEntry.ON.value,
            constants.GxTriggerModeEntry.OFF.value,
        ]
        assert cam._trigger_enabled is False
        # 不调用 stream_off/stream_on (手册: 无需 AcquisitionStop)。
        assert mock.stream_calls == []

    def test_mode_readback_mismatch_raises(self, monkeypatch):
        """SDK 静默保留旧值时必须报错, 且不能把驱动标记置成已触发。"""
        cam, mock = _make_cam(
            monkeypatch, refuse_mode_value=constants.GxTriggerModeEntry.ON.value
        )

        with pytest.raises(CameraError, match="TriggerMode 回读不符"):
            cam.set_trigger_mode(True)
        assert cam._trigger_enabled is False

    def test_source_and_activation_mapping(self, monkeypatch):
        cam, mock = _make_cam(monkeypatch)

        cam.set_trigger_source("Line0")
        cam.set_trigger_source("software")
        assert mock.TriggerSource.set_calls == [
            constants.GxTriggerSourceEntry.LINE0.value,
            constants.GxTriggerSourceEntry.SOFTWARE.value,
        ]
        with pytest.raises(ValueError, match="未知的触发源"):
            cam.set_trigger_source("exposure_start")  # 手册无该触发源

        cam.set_trigger_activation(rising=True)
        cam.set_trigger_activation(rising=False)
        assert mock.TriggerActivation.set_calls == [
            constants.GxTriggerActivationEntry.RISING_EDGE.value,
            constants.GxTriggerActivationEntry.FALLING_EDGE.value,
        ]

    def test_software_trigger_requires_mode(self, monkeypatch):
        cam, mock = _make_cam(monkeypatch)

        with pytest.raises(CameraError, match="set_trigger_mode"):
            cam.trigger_software()
        assert mock.TriggerSoftware.calls == 0

        cam.set_trigger_mode(True)
        cam.trigger_software()
        assert mock.TriggerSoftware.calls == 1


class TestTriggerWait:
    def test_trigger_mode_timeout_raises_clear_error(self, monkeypatch):
        """无触发时不能无限等, 必须限时并抛 CameraError。"""
        cam, mock = _make_cam(monkeypatch)
        cam.set_trigger_mode(True)
        mock.no_frames = True
        # 假 SDK 永远不给帧。

        with pytest.raises(CameraError, match="触发模式下等待一帧超时"):
            cam.get_numpy_image(n_sample=1, skip_first=False)
        assert mock.timeout_args, "触发取帧必须给 get_image 传有限超时"
        assert all(0 < t <= 1000 for t in mock.timeout_args)

    def test_trigger_mode_returns_frame_after_software_trigger(self, monkeypatch):
        cam, mock = _make_cam(monkeypatch)
        cam.set_trigger_mode(True)
        mock.push_frame()
        cam.trigger_software()

        frame = cam.get_numpy_image(n_sample=1, skip_first=False)
        assert int(frame[0, 0]) == 7

    def test_continuous_mode_passes_bounded_timeout(self, monkeypatch):
        """默认未触发: get_image() 也走有界超时, 不再裸等。"""
        cam, mock = _make_cam(monkeypatch)
        mock.frames = [_FakeFrame("fake-success", payload=3)]

        frame = cam.get_numpy_image(n_sample=1, skip_first=False)
        assert int(frame[0, 0]) == 3
        assert cam._trigger_enabled is False
        assert mock.timeout_args, "连续取帧必须给 get_image 传有限超时"
        assert all(0 < t <= 1000 for t in mock.timeout_args)

    def test_continuous_mode_timeout_raises_clear_error(self, monkeypatch):
        """连续模式无帧时必须在超时后抛 CameraError, 不得无声死循环。"""
        cam, mock = _make_cam(monkeypatch)
        cam.continuous_frame_timeout_s = 0.05
        mock.no_frames = True  # 假 SDK 永远不给帧 (模拟相机掉线/SDK 静默)

        with pytest.raises(CameraError, match="连续模式下等待一帧超时.*连续模式无帧"):
            cam.get_numpy_image(n_sample=1, skip_first=False)
        assert mock.timeout_args, "连续取帧每次 get_image 都必须带有限超时"
        assert all(0 < t <= 1000 for t in mock.timeout_args)

    def test_continuous_mode_skips_bad_frames_before_returning(self, monkeypatch):
        """坏帧 (非 SUCCESS) 跳过, 好帧到达后正常返回。"""
        cam, mock = _make_cam(monkeypatch)
        cam.continuous_frame_timeout_s = 0.5
        mock.frames = [
            _FakeFrame("fake-bad", payload=99),
            _FakeFrame("fake-success", payload=5),
        ]

        frame = cam.get_numpy_image(n_sample=1, skip_first=False)
        assert int(frame[0, 0]) == 5, "坏帧应被跳过, 返回第一帧 SUCCESS 的图像"
        assert len(mock.timeout_args) == 2

    def test_exposure_change_discard_invariant_survives_mode_switch(self, monkeypatch):
        """切过触发模式再回到连续模式, 改曝光仍消费 3 帧。"""
        from ao_shaping.drivers.ccd.daheng.driver import DahengCamera

        cam, mock = _make_cam(monkeypatch)
        mock.stale_frames = 2
        cam.set_trigger_mode(True)
        cam.set_trigger_mode(False)
        # 假 SDK 在 ExposureTime.set 时把 2 帧旧曝光放进流水线, 驱动应消费掉。
        cam.reset_exposure_time(2.0)
        assert len(mock.pending) == 0
        assert mock.exposure_us == 2000
        assert DahengCamera.EXPOSURE_CHANGE_DISCARD_FRAMES == 3
