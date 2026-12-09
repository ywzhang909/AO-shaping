"""相机来源包装离线锁定：open 回退、位深折算、曝光真值契约、spec 分支。

全部使用假相机并 mock ``create_camera``，不打开任何物理设备。
"""

from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.sources import (
    CAMERA_KIND_LABELS,
    CameraSourceSpec,
    RealCameraSource,
    SIM_BASE_EXPOSURE_MS,
    SimVideoSource,
    open_source,
)


def test_source_labels_include_sim() -> None:
    assert set(CAMERA_KIND_LABELS) == {"daheng", "usb", "rtsp", "miicam", "sim"}


def test_open_prefers_existing_configuration() -> None:
    calls: list[str] = []

    class Cam:
        def open_existing_configuration(self) -> None:
            calls.append("existing")

        def open(self) -> None:
            calls.append("open")

        def get_exposure_time_ms(self) -> float:
            return 10.0

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(CameraSourceSpec("daheng", "0"))
        source.open()
    assert calls == ["existing"]


def test_open_falls_back_to_open_when_existing_configuration_raises() -> None:
    calls: list[str] = []

    class Cam:
        def open_existing_configuration(self) -> None:
            raise RuntimeError("unsupported")

        def open(self) -> None:
            calls.append("open")

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(CameraSourceSpec("daheng", "0"))
        source.open()
    assert calls == ["open"]


def test_open_plain_open_when_no_existing_method() -> None:
    calls: list[str] = []

    class Cam:
        def open(self) -> None:
            calls.append("open")

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(CameraSourceSpec("usb", "0"))
        source.open()
    assert calls == ["open"]


def test_read_scales_uint16_by_full_scale() -> None:
    class Cam:
        def open(self) -> None: ...

        def close(self) -> None: ...

        def get_exposure_time_ms(self) -> float:
            return 10.0

        def effective_full_scale(self, frame: object) -> float:
            return 4095.0

        def get_numpy_image(self, count: int, skip_first: bool = False) -> np.ndarray:
            return np.array([[0, 4095], [2048, 4095]], dtype=np.uint16)

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(CameraSourceSpec("miicam", "0"))
        source.open()
        frame = source.read()
    assert frame is not None
    assert frame.dtype == np.uint8
    assert frame.shape == (2, 2)
    assert frame.max() == 255
    assert frame[0, 0] == 0
    assert abs(int(frame[1, 0]) - 128) <= 1  # 2048/4095*255 ≈ 127.5


def test_exposure_uses_getter_value_when_present() -> None:
    class Cam:
        exposure_time_ms = 99.0

        def get_exposure_time_ms(self) -> float:
            return 7.5

    source = RealCameraSource(CameraSourceSpec("miicam", "0"))
    source._camera = Cam()
    source._opened = True
    assert source.exposure_ms() == 7.5


def test_exposure_getter_raise_returns_none_without_attr_fallback() -> None:
    class Cam:
        exposure_time_ms = 5.0  # 只是“请求值”属性，不是真值

        def get_exposure_time_ms(self) -> float:
            raise RuntimeError("CameraError: 回读失败")

    source = RealCameraSource(CameraSourceSpec("miicam", "0"))
    source._camera = Cam()
    source._opened = True
    # 契约：getter 存在但抛错 → 无法确认真实曝光，返回 None，绝不回退请求值属性。
    assert source.exposure_ms() is None


def test_exposure_falls_back_to_attr_only_when_getter_absent() -> None:
    class Cam:
        exposure_time_ms = 12.0

    source = RealCameraSource(CameraSourceSpec("miicam", "0"))
    source._camera = Cam()
    source._opened = True
    assert source.exposure_ms() == 12.0


def test_rtsp_empty_address_raises() -> None:
    source = RealCameraSource(CameraSourceSpec("rtsp", "   "))
    with pytest.raises(ValueError, match="rtsp"):
        source._cam_id()


def test_illegal_kind_raises() -> None:
    source = RealCameraSource(CameraSourceSpec("webcam", "0"))
    with pytest.raises(ValueError, match="未知相机类型"):
        source._cam_id()


def test_non_integer_index_raises() -> None:
    source = RealCameraSource(CameraSourceSpec("usb", "abc"))
    with pytest.raises(ValueError, match="整数"):
        source._cam_id()


# ------------------------------------------------------------------ 仿真 CCD
def _write_distinct_video(path, frames=5, width=64, height=48) -> list[np.ndarray]:
    """写一段灰度视频：每帧用递增灰阶，便于逐帧推进与增益核对。

    ``VideoWriter`` 只接受 3 通道帧，故写 BGR（灰度复制到三通道）；读取时由
    ``SimVideoSource._to_gray_uint8`` 转回单通道灰度。
    """
    originals: list[np.ndarray] = []
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (width, height)
    )
    for index in range(frames):
        value = (index + 1) * 30
        gray = np.full((height, width), min(value, 255), dtype=np.uint8)
        originals.append(gray)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        writer.write(bgr)
    writer.release()
    return originals


def test_sim_video_loops_through_frames(tmp_path) -> None:
    video = tmp_path / "loop.avi"
    _write_distinct_video(video, frames=5)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    try:
        read_values: list[int] = []
        for _ in range(12):
            frame = source.read()
            assert frame is not None
            read_values.append(int(frame[0, 0]))
        # 0,1,2,3,4,0,1,2,3,4,0,1 — 逐帧推进且末尾回绕（MJPG 有损，±1）
        expected = [30, 60, 90, 120, 150, 30, 60, 90, 120, 150, 30, 60]
        assert all(abs(a - b) <= 1 for a, b in zip(read_values, expected, strict=True))
    finally:
        source.close()


def _sim_capture_gray(source: SimVideoSource) -> np.ndarray:
    """取一帧灰度（用于核对增益与过曝）。"""
    frame = source.read()
    assert frame is not None
    return frame


def _decoded_first_gray(source: SimVideoSource) -> np.ndarray:
    """以 gain=1.0 读出的解码帧为基准（剥离 MJPG 有损噪声，再核对增益）。"""
    source.set_gain(1.0)
    return _sim_capture_gray(source)


def test_sim_gain_overexposes_clips_to_255(tmp_path) -> None:
    video = tmp_path / "over.avi"
    _write_value_video(video, 200)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    try:
        original = _decoded_first_gray(source)
        assert int(original[0, 0]) == pytest.approx(200, abs=1)
        source.set_gain(2.0)
        frame = _sim_capture_gray(source)
        # 200*2=400 剪到 255：高亮像素饱和，dtype 仍是 uint8
        assert frame.dtype == np.uint8
        assert np.all(frame == 255)
        assert source.exposure_ms() == pytest.approx(SIM_BASE_EXPOSURE_MS * 2.0)
    finally:
        source.close()


def test_sim_gain_doubles_low_values_within_noise(tmp_path) -> None:
    video = tmp_path / "double.avi"
    _write_value_video(video, 30)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    try:
        original = _decoded_first_gray(source)
        source.set_gain(2.0)
        frame = _sim_capture_gray(source)
        # 解码帧约 2 倍（29→58），不与写入值比，只与自身基准比
        assert int(frame[0, 0]) == pytest.approx(int(original[0, 0]) * 2.0, abs=1)
    finally:
        source.close()


def test_sim_gain_half_darkens(tmp_path) -> None:
    video = tmp_path / "half.avi"
    _write_value_video(video, 120)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    try:
        original = _decoded_first_gray(source)
        source.set_gain(0.5)
        frame = _sim_capture_gray(source)
        # 解码帧约一半（120→60），不与写入值比，只与自身基准比
        assert int(frame[0, 0]) == pytest.approx(int(original[0, 0]) * 0.5, abs=1)
    finally:
        source.close()


def test_sim_gain_one_matches_original(tmp_path) -> None:
    video = tmp_path / "one.avi"
    _write_value_video(video, 120)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    try:
        original = _decoded_first_gray(source)
        frame = _sim_capture_gray(source)
        # 1.0 与解码原样逐像素一致
        assert np.array_equal(frame, original)
    finally:
        source.close()


def _write_value_video(path, value=30, width=32, height=32) -> list[np.ndarray]:
    """写单帧单值灰度视频：核对增益倍率与过曝饱和（值可给到 200 以上）。"""
    gray = np.full((height, width), int(value), dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (width, height))
    writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    writer.release()
    return [gray]


def test_sim_single_frame_video_keeps_looping(tmp_path) -> None:
    """单帧视频 seek 回绕失效，必须仍能循环取帧（同一帧反复）。"""
    video = tmp_path / "single.avi"
    _write_value_video(video, 120)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    try:
        values: list[int] = []
        for _ in range(6):
            frame = source.read()
            assert frame is not None
            values.append(int(frame[0, 0]))
        assert len(set(values)) == 1
    finally:
        source.close()


def test_sim_exposure_ms_matches_gain(tmp_path) -> None:
    video = tmp_path / "exp.avi"
    _write_distinct_video(video, frames=1)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    try:
        assert source.exposure_ms() == pytest.approx(SIM_BASE_EXPOSURE_MS)
        source.set_exposure_ms(SIM_BASE_EXPOSURE_MS * 3.0)
        assert source.exposure_ms() == pytest.approx(SIM_BASE_EXPOSURE_MS * 3.0)
    finally:
        source.close()


def test_sim_open_missing_file_raises(tmp_path) -> None:
    missing = tmp_path / "nope.avi"
    source = SimVideoSource(CameraSourceSpec("sim", str(missing)))
    with pytest.raises(FileNotFoundError, match="视频文件不存在"):
        source.open()


def test_sim_open_empty_target_raises(tmp_path) -> None:
    source = SimVideoSource(CameraSourceSpec("sim", ""))
    with pytest.raises(ValueError, match="视频文件路径"):
        source.open()


def test_sim_close_is_idempotent_and_read_returns_none(tmp_path) -> None:
    video = tmp_path / "idem.avi"
    _write_distinct_video(video, frames=2)
    source = SimVideoSource(CameraSourceSpec("sim", str(video)))
    source.open()
    source.read()
    source.close()
    # 重复关闭不抛
    source.close()
    # 关闭后 read 返回 None（不再取帧）
    assert source.read() is None
    assert source.exposure_ms() is None


def test_open_source_dispatches_sim(tmp_path) -> None:
    video = tmp_path / "dispatch.avi"
    _write_distinct_video(video, frames=1)
    source = open_source(CameraSourceSpec("sim", str(video)))
    assert isinstance(source, SimVideoSource)
