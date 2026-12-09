"""离线锁定 ``UvcCamera``: 曝光回读/钳制/脏帧、开窗、不支持能力与 cv2 缺失。

不碰硬件: 用假 ``cv2`` 模块顶替 OpenCV, 其行为按 2026-12-08 实测的
``USB2.0 PC CAMERA`` 复刻 ——

- ``CAP_PROP_EXPOSURE`` 是 log2(秒), 设备把请求**截断到整数档**并钳到 ``[-8, 0]``;
- 改曝光后前 2 帧仍是旧曝光的画面 (流水线里已有旧帧);
- ``CAP_PROP_AUTO_EXPOSURE`` 恒回读 -1.0, 无法确认档位;
- 开小窗被静默改成 640×360, 只有全帧 640×480 可靠。

覆盖点见 ``drivers/ccd/AGENTS.md`` §曝光兼容助手 / §已知坑 / §BaseCamera 接口。
"""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import numpy as np
import pytest

from ao_shaping.drivers.ccd.base import AveragedFrame, CameraError
from ao_shaping.drivers.ccd.common import CAMERA_TYPES, create_camera, list_camera_types
from ao_shaping.drivers.ccd.uvc import UvcCamera, UvcCameraError

_FRAME_SHAPE = (480, 640)


def _log2_to_ms(value: float) -> float:
    return 1000.0 * 2.0**value


class _FakeCapture:
    """DirectShow 语义的假采集句柄 (见模块 docstring 的实测口径)。"""

    STALE_READS_AFTER_WRITE = 2

    def __init__(self, index: int, opened: bool = True) -> None:
        self.index = index
        self._opened = opened
        self.exposure_log2 = 0.0  # 出厂默认: 0 ⇒ 1000 ms (实测回读 0.0)
        self.ignore_exposure_writes = False
        self.set_calls: list[tuple[int, float]] = []
        self.read_calls = 0
        self.released = False
        self._stale_left = 0
        self._stale_brightness = 0
        self._brightness = self._brightness_for(self.exposure_log2)

    # --- 设备属性 -------------------------------------------------------
    @staticmethod
    def _brightness_for(value: float) -> int:
        return 10 + int(round((value + 8.0) * 20.0))

    def get(self, prop: int) -> float:
        if prop == _FakeCv2.CAP_PROP_EXPOSURE:
            return self.exposure_log2
        if prop == _FakeCv2.CAP_PROP_AUTO_EXPOSURE:
            return -1.0
        return float(self.index)

    def set(self, prop: int, value: float) -> bool:
        self.set_calls.append((prop, float(value)))
        if prop != _FakeCv2.CAP_PROP_EXPOSURE or self.ignore_exposure_writes:
            return True
        # 设备行为: 先钳到观测量程, 再向零截断到整数档。
        clamped = max(-8.0, min(0.0, float(value)))
        new = float(int(clamped))
        if new != self.exposure_log2:
            # 旧曝光的帧已在流水线里: 接下来 2 帧仍显示旧亮度。
            self._stale_left = self.STALE_READS_AFTER_WRITE
            self._stale_brightness = self._brightness
            self.exposure_log2 = new
            self._brightness = self._brightness_for(new)
        return True

    # --- 取流 -----------------------------------------------------------
    def read(self) -> tuple[bool, np.ndarray]:
        if not self._opened or self.released:
            return False, np.zeros((0, 0), dtype=np.uint8)
        self.read_calls += 1
        value = self._brightness
        if self._stale_left > 0:
            # 旧曝光画面残留在流水线里 —— 亮度仍取上一档。
            value = self._stale_brightness
            self._stale_left -= 1
        bgr = np.full((*_FRAME_SHAPE, 3), value, dtype=np.uint8)
        return True, bgr

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def release(self) -> None:
        self.released = True


class _FakeCv2(types.ModuleType):
    """最小可用的假 ``cv2`` 模块。"""

    CAP_DSHOW = 700
    CAP_PROP_EXPOSURE = 15
    CAP_PROP_AUTO_EXPOSURE = 16
    COLOR_BGR2GRAY = 6

    def __init__(self, open_indexes: tuple[int, ...] = (0,)) -> None:
        super().__init__("cv2")
        self._open_indexes = open_indexes
        self.captures: list[_FakeCapture] = []
        self.CAP_DSHOW = _FakeCv2.CAP_DSHOW
        self.CAP_PROP_EXPOSURE = _FakeCv2.CAP_PROP_EXPOSURE
        self.CAP_PROP_AUTO_EXPOSURE = _FakeCv2.CAP_PROP_AUTO_EXPOSURE
        self.COLOR_BGR2GRAY = _FakeCv2.COLOR_BGR2GRAY

    def VideoCapture(self, index: int = 0, backend: int | None = None) -> _FakeCapture:
        cap = _FakeCapture(int(index), opened=int(index) in self._open_indexes)
        self.captures.append(cap)
        return cap

    def cvtColor(self, frame: np.ndarray, code: int) -> np.ndarray:
        assert code == _FakeCv2.COLOR_BGR2GRAY
        return frame[:, :, 0]

    def last_capture(self) -> _FakeCapture:
        return self.captures[-1]


@pytest.fixture
def fake_cv2(monkeypatch: pytest.MonkeyPatch) -> _FakeCv2:
    fake = _FakeCv2(open_indexes=(0,))
    monkeypatch.setitem(sys.modules, "cv2", fake)
    return fake


@pytest.fixture
def cam(fake_cv2: _FakeCv2) -> UvcCamera:
    camera = UvcCamera(cam_id=0, exposure_time_ms=31.25)
    camera.initialize()
    yield camera
    camera.close()


class TestRegistry:
    def test_uvc_registered_and_constructible_without_opening(self) -> None:
        assert "uvc" in CAMERA_TYPES
        assert "uvc" in list_camera_types()
        camera = create_camera("uvc", cam_id=0)
        assert isinstance(camera, UvcCamera)
        # 构造不得打开设备 (与 create_camera 的「未 open 实例」契约一致)。
        assert camera._cap is None


class TestExposure:
    def test_requested_log2_is_reported_as_device_readback(
        self, cam: UvcCamera, fake_cv2: _FakeCv2
    ) -> None:
        # 31.25 ms ⇒ log2 = -5 (整数档, 设备不截断); 回读就是 31.25 ms。
        assert cam.get_exposure_time_ms() == pytest.approx(31.25)
        # 请求 20 ms ⇒ log2 ≈ -5.64, 设备向零截断到 -5 ⇒ 31.25 ms —— 驱动必须
        # 返回设备真值, 而不是请求值。
        assert cam.reset_exposure_time(20.0) == pytest.approx(31.25)
        assert cam.exposure_time_ms == pytest.approx(31.25)
        assert fake_cv2.last_capture().exposure_log2 == -5.0
        assert cam.get_exposure_time_ms() == pytest.approx(31.25)

    def test_out_of_range_request_is_clamped_to_device_limits(
        self, cam: UvcCamera, fake_cv2: _FakeCv2
    ) -> None:
        lo, hi = cam.get_exposure_range()
        assert lo == pytest.approx(_log2_to_ms(-8.0))
        assert hi == pytest.approx(1000.0)
        assert cam.reset_exposure_time(0.5) == pytest.approx(lo)
        assert cam.reset_exposure_time(5000.0) == pytest.approx(hi)

    def test_non_positive_exposure_rejected(self, cam: UvcCamera) -> None:
        with pytest.raises(ValueError, match="must be > 0"):
            cam.reset_exposure_time(0.0)

    def test_exposure_write_that_does_not_stick_raises(
        self, fake_cv2: _FakeCv2
    ) -> None:
        fake_cv2._open_indexes = (0,)
        cap = fake_cv2.VideoCapture(0, fake_cv2.CAP_DSHOW)
        cap.ignore_exposure_writes = True
        camera = UvcCamera(cam_id=0, exposure_time_ms=31.25)
        camera._cap = cap
        camera.cam = cap
        camera.bit_depth = 8
        with pytest.raises(UvcCameraError, match="曝光写入未生效"):
            camera.reset_exposure_time(31.25)


class TestFrames:
    def test_first_frame_after_exposure_change_is_new_exposure(
        self, cam: UvcCamera, fake_cv2: _FakeCv2
    ) -> None:
        """改曝光后必须排空旧帧: 驱动层不变量 = 第一帧就是新曝光。"""
        cap = fake_cv2.last_capture()
        cam.reset_exposure_time(15.625)  # log2 = -6
        expected = cap._brightness_for(-6.0)
        img = cam.get_numpy_image(n_sample=1, skip_first=False)
        assert img.dtype == np.uint8
        assert img.shape == _FRAME_SHAPE
        assert int(img.mean()) == expected

    def test_single_frame_keeps_integer_dtype_and_multi_frame_is_averaged(
        self, cam: UvcCamera
    ) -> None:
        single = cam.get_numpy_image(n_sample=1, skip_first=False)
        assert isinstance(single, np.ndarray)
        assert not isinstance(single, AveragedFrame)
        assert single.dtype == np.uint8

        average = cam.get_numpy_image(n_sample=3, skip_first=False)
        assert isinstance(average, AveragedFrame)
        assert average.dtype == np.float32
        assert average.full_scale == pytest.approx(255.0)
        # source_dtype 保持整数: 满量程标注来自生效位深, 不来自帧容器猜想。
        assert cam.bit_depth == 8
        assert cam._full_scale(single.dtype) == pytest.approx(255.0)

    def test_n_sample_must_be_positive(self, cam: UvcCamera) -> None:
        with pytest.raises(ValueError, match="Sample count"):
            cam.get_numpy_image(n_sample=0)

    def test_unopened_camera_raises_camera_error(self) -> None:
        camera = UvcCamera(cam_id=0)
        with pytest.raises(CameraError, match="camera not initialized"):
            camera.get_numpy_image()
        with pytest.raises(CameraError):
            camera.get_exposure_time_ms()

    def test_close_resets_geometry_and_bit_depth(self, cam: UvcCamera) -> None:
        cam.close()
        assert cam.cam_width == 0
        assert cam.cam_height == 0
        assert cam.bit_depth is None
        assert not cam._device_open()


class TestWindow:
    def test_full_frame_request_returns_readback(self, cam: UvcCamera) -> None:
        expected = ((640, 480), (320, 240))
        assert cam.reset_window((320, 240), (0, 0)) == expected
        assert cam.reset_window((320, 240), (640, 480)) == expected
        assert cam.get_window() == expected

    @pytest.mark.parametrize("size", [(352, 288), (320, 240), (1920, 1080)])
    def test_non_full_window_raises_instead_of_faking(
        self, cam: UvcCamera, size: tuple[int, int]
    ) -> None:
        with pytest.raises(CameraError, match="只支持全帧开窗"):
            cam.reset_window((size[0] // 2, size[1] // 2), size)

    def test_off_center_request_raises(self, cam: UvcCamera) -> None:
        with pytest.raises(CameraError, match="中心"):
            cam.reset_window((100, 100), (0, 0))


class TestUnsupportedCapabilities:
    def test_auto_exposure_control_raises(self, cam: UvcCamera) -> None:
        with pytest.raises(CameraError, match="自动曝光"):
            cam.enable_auto_exposure(True)
        with pytest.raises(CameraError, match="自动曝光"):
            cam.get_auto_exposure_state()

    def test_auto_exposure_range_raises(self, cam: UvcCamera) -> None:
        with pytest.raises(CameraError, match="自动曝光范围"):
            cam.set_auto_exposure_range()

    def test_auto_exposure_target_is_not_implemented(self, cam: UvcCamera) -> None:
        with pytest.raises(NotImplementedError, match="目标亮度"):
            cam.set_auto_exposure_target(40)

    def test_bit_depth_switch_is_not_supported(self, cam: UvcCamera) -> None:
        assert cam.bit_depth == 8
        with pytest.raises(CameraError, match="bit depth"):
            cam.set_bit_depth(12)

    def test_trigger_mode_is_not_supported(self, cam: UvcCamera) -> None:
        with pytest.raises(CameraError, match="trigger"):
            cam.set_trigger_mode(True)


class TestEnumeration:
    def test_get_cam_list_probes_every_index(self, fake_cv2: _FakeCv2) -> None:
        fake_cv2._open_indexes = (0, 2)
        fake_cv2.captures.clear()
        devices = UvcCamera.get_cam_list()
        assert devices == [0, 2]
        assert len(fake_cv2.captures) == UvcCamera.CAM_INDEX_PROBE_LIMIT
        assert all(cap.released for cap in fake_cv2.captures)

    def test_index_without_device_raises_on_initialize(
        self, fake_cv2: _FakeCv2
    ) -> None:
        fake_cv2._open_indexes = (0,)
        camera = UvcCamera(cam_id=3)
        with pytest.raises(UvcCameraError, match="打不开"):
            camera.initialize()


class TestOptionalDependency:
    def test_missing_opencv_raises_import_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "cv2", None)
        camera = UvcCamera(cam_id=0)
        with pytest.raises(ImportError, match="OpenCV"):
            camera.initialize()
        with pytest.raises(ImportError, match="OpenCV"):
            UvcCamera.get_cam_list()


def test_log2_helper_matches_directshow_units() -> None:
    """守门: 单位换算 (log2 秒 → ms) 与驱动常量一致。"""
    assert _log2_to_ms(-8.0) == pytest.approx(3.90625)
    assert math.log2(20.0 / 1000.0) == pytest.approx(-5.643856189774724)
