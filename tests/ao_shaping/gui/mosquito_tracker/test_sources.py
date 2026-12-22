"""相机来源包装离线锁定：open 回退、位深折算、曝光真值契约、spec 分支。

全部使用假相机并 mock ``create_camera``，不打开任何物理设备。
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.channels import ChannelWeightConfig
from ao_shaping.gui.mosquito_tracker.sources import (
    CAMERA_KIND_LABELS,
    CameraSourceSpec,
    MIICAM_DEFAULT_EXPOSURE_MS,
    RealCameraSource,
    SIM_BASE_EXPOSURE_MS,
    SimVideoSource,
    _daheng_uid,
    _miicam_uid,
    enumerate_cameras,
    normalize_daheng_target,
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


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, MIICAM_DEFAULT_EXPOSURE_MS),
        (30.0, 30.0),  # 旧默认值仍可显式指定
    ],
)
def test_miicam_exposure_default_and_explicit_30ms_readback(
    requested: float | None, expected: float
) -> None:
    calls: list[object] = []

    class Cam:
        def open_existing_configuration(self) -> None:
            calls.append(("existing", None))

        def open(self) -> None:
            calls.append(("open", None))

        def set_exposure_ms(self, value: float) -> float:
            calls.append(("set_exposure", value))
            return value

        def get_exposure_time_ms(self) -> float:
            return expected

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(
            CameraSourceSpec("miicam", "0"), exposure_time_ms=requested
        )
        assert source._exposure_time_ms == expected
        source.open()
        exposure = source.exposure_ms()
    assert calls == [("existing", None), ("set_exposure", expected)]
    assert exposure == expected


def test_daheng_keeps_existing_exposure_request_without_setter() -> None:
    calls: list[str] = []

    class Cam:
        def open_existing_configuration(self) -> None:
            calls.append("existing")

        def set_exposure_ms(self, value: float) -> float:
            calls.append(f"set_exposure:{value}")
            return value

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(CameraSourceSpec("daheng", "0"))
        assert source._exposure_time_ms == 20.0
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


def test_open_failure_closes_and_releases_camera() -> None:
    """打开失败时不留占住设备的句柄：立即关闭并置空，异常照常抛出。

    ``open()`` 是唯一会向上抛出的打开路径；``open_existing_configuration`` 抛错
    属于「后端不支持保留打开」的正常回退，曝光回读 / 切分辨率失败也只降级或
    告警，都不应触发关闭（另见 test_open_succeeds_even_when_exposure_readback_fails）。
    """
    closed: list[str] = []

    class Cam:
        def open(self) -> None:
            raise RuntimeError("打开失败")

        def get_exposure_time_ms(self) -> float:
            return 10.0

        def close(self) -> None:
            closed.append("close")

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(CameraSourceSpec("usb", "0"))
        with pytest.raises(RuntimeError):
            source.open()
    assert closed == ["close"]
    assert source._camera is None
    assert source._opened is False
    # 失败后再 close 不会重复关闭。
    source.close()
    assert closed == ["close"]

def test_open_succeeds_even_when_exposure_readback_fails() -> None:
    """曝光回读失败只降级为 None：相机已打开，句柄保留，不误关设备。"""
    closed: list[str] = []

    class Cam:
        def open(self) -> None:
            return None

        def get_exposure_time_ms(self) -> float:
            raise RuntimeError("配置读取失败")

        def close(self) -> None:
            closed.append("close")

    with patch("ao_shaping.drivers.ccd.common.create_camera", return_value=Cam()):
        source = RealCameraSource(CameraSourceSpec("usb", "0"))
        source.open()
        source.close()
    assert source._camera is None
    assert closed == ["close"]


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


# ------------------------------------------------------------- 大恒索引口径
def test_daheng_uid_uses_zero_based_list_index_for_target() -> None:
    """SDK 的 ``index`` 是 1 基展示号，驱动 ``cam_id`` 必须是 0 基列表位次。"""
    info = {"index": 1, "sn": "SN001", "ip": "169.254.1.1"}
    uid, target = _daheng_uid(info, 0)
    assert uid == "SN001"
    assert target == "0"
    # 无 SN/IP 时 uid 才用 SDK 展示号，但 target 仍为 0 基。
    assert _daheng_uid({"index": 7}, 6)[1] == "6"


def test_enumerate_daheng_targets_start_at_zero() -> None:
    """单台大恒相机枚举出的 target 必须为 ``daheng:0``，不是 ``daheng:1``。"""
    with (
        patch(
            "ao_shaping.drivers.ccd.uvc.driver.UvcCamera.get_cam_list",
            return_value=[],
        ),
        patch(
            "ao_shaping.drivers.ccd.daheng.driver.DahengCamera.get_cam_list",
            return_value=[{"index": 1, "sn": "SN001"}],
        ),
    ):
        entries = enumerate_cameras()
    daheng = [entry for entry in entries if entry.kind == "daheng"]
    assert len(daheng) == 1
    assert daheng[0].uid == "SN001"
    assert daheng[0].target == "0"


def test_miicam_uid_uses_display_name_and_short_pnp_id() -> None:
    info = SimpleNamespace(
        id=r"\\?\usb#vid_0547&pid_13f6#5&10359e47&0&20",
        displayname="IUA4100KPA",
    )
    assert _miicam_uid(info, 0) == "IUA4100KPA · VID_0547&PID_13F6 #5&10359e47&0&20"
    assert _miicam_uid({"displayname": ""}, 2) == "MiiCam · #3"


def test_enumerate_miicam_targets_start_at_zero() -> None:
    """MiiCam 的 target 必须是 0 基列表位次，SDK PnP 路径只进展示 uid。"""
    info = SimpleNamespace(
        id=r"\\?\usb#vid_0547&pid_13f6#5&10359e47&0&20",
        displayname="IUA4100KPA",
    )
    with (
        patch(
            "ao_shaping.drivers.ccd.uvc.driver.UvcCamera.get_cam_list",
            return_value=[],
        ),
        patch(
            "ao_shaping.drivers.ccd.daheng.driver.DahengCamera.get_cam_list",
            return_value=[],
        ),
        patch(
            "ao_shaping.drivers.ccd.miicam.driver.MIICamera.get_cam_list",
            return_value=[info],
        ),
    ):
        entries = enumerate_cameras()
    miicam = [entry for entry in entries if entry.kind == "miicam"]
    assert len(miicam) == 1
    assert "IUA4100KPA" in miicam[0].uid
    assert "VID_0547&PID_13F6" in miicam[0].uid
    assert miicam[0].target == "0"
    assert miicam[0].spec().kind == "miicam"


def test_enumerate_cameras_survives_miicam_sdk_failure() -> None:
    """MiiCam SDK 缺失 / 枚举失败不能拖掉其它来源。"""
    with (
        patch(
            "ao_shaping.drivers.ccd.uvc.driver.UvcCamera.get_cam_list",
            return_value=[],
        ),
        patch(
            "ao_shaping.drivers.ccd.daheng.driver.DahengCamera.get_cam_list",
            return_value=[{"index": 1, "sn": "SN001"}],
        ),
        patch(
            "ao_shaping.drivers.ccd.miicam.driver.MIICamera.get_cam_list",
            side_effect=RuntimeError("SDK missing"),
        ),
    ):
        entries = enumerate_cameras()
    assert [entry.kind for entry in entries] == ["daheng"]


def test_normalize_daheng_target_valid_and_legacy() -> None:
    assert normalize_daheng_target("0", [0]) == "0"
    assert normalize_daheng_target("1", [0, 1]) == "1"
    # 历史 SDK 1 基编号：单相机保存的 daheng:1 归一化为 0。
    assert normalize_daheng_target("1", [0]) == "0"
    # 无法校验（SDK 不可用 / 枚举为空）时原样返回，交给驱动报错。
    assert normalize_daheng_target("3", []) == "3"


def test_normalize_daheng_target_rejects_invalid_with_available_list() -> None:
    with pytest.raises(ValueError, match=r"可用索引：\[0, 1\]"):
        normalize_daheng_target("5", [0, 1])
    with pytest.raises(ValueError, match="整数"):
        normalize_daheng_target("abc", [0])


# ------------------------------------------------------------------ 通道加权
def _bgr_frame() -> np.ndarray:
    """3 通道 BGR 帧：B=20、G=100、R=200，便于核对逐通道合成。"""
    bgr = np.zeros((4, 5, 3), dtype=np.uint8)
    bgr[..., 0] = 20
    bgr[..., 1] = 100
    bgr[..., 2] = 200
    return bgr


class _ColorCam:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    def open(self) -> None: ...

    def close(self) -> None: ...

    def get_exposure_time_ms(self) -> float:
        return 10.0

    def get_numpy_image(self, count: int, skip_first: bool = False) -> np.ndarray:
        return self._frame


def test_real_camera_gray_mode_matches_bgr2gray_byte_for_byte() -> None:
    bgr = _bgr_frame()
    expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    with patch(
        "ao_shaping.drivers.ccd.common.create_camera", return_value=_ColorCam(bgr)
    ):
        source = RealCameraSource(CameraSourceSpec("usb", "0"))
        source.open()
        assert np.array_equal(source.read(), expected)
        assert source.channel_status()["label"] == "原始灰度"
        source.close()


def test_real_camera_manual_weights_compose_bgr() -> None:
    bgr = _bgr_frame()
    config = ChannelWeightConfig(mode="manual", weights=(0.0, 0.0, 1.0))
    with patch(
        "ao_shaping.drivers.ccd.common.create_camera", return_value=_ColorCam(bgr)
    ):
        source = RealCameraSource(
            CameraSourceSpec("usb", "0"), channel_config=config
        )
        source.open()
        assert np.array_equal(source.read(), bgr[..., 2])
        assert "R1.00" in source.channel_status()["label"]
        source.close()


def test_real_camera_invalid_weights_fall_back_to_gray() -> None:
    bgr = _bgr_frame()
    expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    config = ChannelWeightConfig(mode="manual", weights=(0.0, 0.0, 0.0))
    with patch(
        "ao_shaping.drivers.ccd.common.create_camera", return_value=_ColorCam(bgr)
    ):
        source = RealCameraSource(
            CameraSourceSpec("usb", "0"), channel_config=config
        )
        source.open()
        assert np.array_equal(source.read(), expected)
        assert source.channel_status()["fallback_reason"] == "invalid_weights"
        source.close()


def test_real_camera_auto_mode_resolves_once_then_stops_sampling() -> None:
    bgr = _bgr_frame()
    with patch(
        "ao_shaping.drivers.ccd.common.create_camera", return_value=_ColorCam(bgr)
    ):
        source = RealCameraSource(CameraSourceSpec("usb", "0"))
        source.open()
        source.set_channel_config(ChannelWeightConfig(mode="auto"))
        assert source.channel_revision == 1
        for _ in range(4):
            source.read()
        status = source.channel_status()
        # 纯色帧无运动目标：自动选择保留原灰度，采样停止且不再累积。
        assert status["auto_pending"] is False
        assert status["weights_bgr"] is None
        assert source.channel_revision == 2
        before = len(source._channels._auto_samples)
        source.read()
        assert len(source._channels._auto_samples) == before
        source.close()


def test_to_gray_uint8_two_channel_frame_still_raises() -> None:
    """3D 两通道帧原本就报错，加权不得改变该行为（回退口径不变）。"""
    from ao_shaping.gui.mosquito_tracker.sources import _to_gray_uint8

    with pytest.raises(ValueError, match="无法转为灰度"):
        _to_gray_uint8(np.full((3, 3, 2), 100, dtype=np.uint8), None)
