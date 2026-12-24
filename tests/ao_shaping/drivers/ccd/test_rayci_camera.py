"""CINOGY RayCi XML-RPC 相机后端离线测试 (假 XML-RPC 传输, 不接真硬件)。"""

from __future__ import annotations

import xmlrpc.client
from typing import Any

import numpy as np
import pytest

from ao_shaping.drivers.ccd.base import AveragedFrame, CameraError
from ao_shaping.drivers.ccd.common import create_camera, list_camera_types
from ao_shaping.drivers.ccd.rayci import (
    DEFAULT_RAYCI_URL,
    RayCiCamera,
    RayCiCameraError,
)


class _FakeChain:
    """把 ``proxy.RayCi.LiveMode.open(...)`` 转成 ``(dotted_path, args)``。"""

    def __init__(self, server: _FakeRayCiServer, path: str = "") -> None:
        self._server = server
        self._path = path

    def __getattr__(self, name: str) -> _FakeChain:
        return _FakeChain(self._server, f"{self._path}.{name}" if self._path else name)

    def __call__(self, *args: Any) -> Any:
        return self._server.dispatch(self._path, args)


class _FakeRayCiServer:
    """硬件无关的 RayCi XML-RPC 服务替身, 记录全部调用以便断言。"""

    def __init__(self) -> None:
        self.cameras: list[dict[str, Any]] = [
            {"nIdCamHigh": 1, "nIdCamLow": 2, "sName": "CinCam CMOS-1201"},
            {"nIdCamHigh": 3, "nIdCamLow": 4, "sName": "CinCam CCD-1202"},
        ]
        self.live_modes: list[dict[str, Any]] = []
        self.current_cam: dict[int, dict[str, Any]] = {}
        self.next_doc: int = 0
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fault_on: dict[str, Exception] = {}
        self.exposure_ms: float = 20.0
        self.min_ms: float = 0.2
        self.max_ms: float = 200.0
        self.automatic: bool = False
        self.exposure_available: bool = True
        self.write_readback_scale: float = 1.0
        self.width: int = 4
        self.height: int = 3
        self.frames: list[bytes] = []

    def frame(self, value: int) -> bytes:
        return bytes([value] * (self.width * self.height))

    def dispatch(self, path: str, args: tuple[Any, ...]) -> Any:
        self.calls.append((path, args))
        if path in self.fault_on:
            raise self.fault_on[path]
        prefix = "RayCi.LiveMode.Camera.ExposureTime."
        if path.startswith(prefix):
            return self._exposure(path.removeprefix(prefix), args)
        if path == "RayCi.LiveMode.list":
            return list(self.live_modes)
        if path == "RayCi.LiveMode.open":
            doc_id = self.next_doc
            self.next_doc += 1
            high, low = args
            cam = next(
                (
                    c
                    for c in self.cameras
                    if c["nIdCamHigh"] == high and c["nIdCamLow"] == low
                ),
                None,
            )
            self.live_modes.append(
                {"nIdDoc": doc_id, "sName": cam["sName"] if cam else "not connected"}
            )
            self.current_cam[doc_id] = cam or {}
            return doc_id
        if path == "RayCi.LiveMode.close":
            doc_id = args[0]
            self.live_modes = [m for m in self.live_modes if m["nIdDoc"] != doc_id]
            self.current_cam.pop(doc_id, None)
            return None
        if path == "RayCi.LiveMode.Camera.getIdCamListSize":
            return len(self.cameras)
        if path == "RayCi.LiveMode.Camera.getIdCamListItem":
            return self.cameras[args[1]]
        if path == "RayCi.LiveMode.Camera.getIdCurrentCam":
            return self.current_cam[args[0]]
        if path == "RayCi.LiveMode.Data.getSizeX":
            return self.width
        if path == "RayCi.LiveMode.Data.getSizeY":
            return self.height
        if path == "RayCi.LiveMode.Data.getPreview":
            return xmlrpc.client.Binary(self._next_frame())
        if path == "RayCi.LiveMode.Data.getPreviewRect":
            _, x, y, w, h = args
            w = self.width - x if w == -1 else w
            h = self.height - y if h == -1 else h
            raw = self._next_frame()
            full = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width))
            return xmlrpc.client.Binary(full[y : y + h, x : x + w].tobytes())
        raise AssertionError(f"未预期的 XML-RPC 方法: {path} {args!r}")

    def _next_frame(self) -> bytes:
        if not self.frames:
            return self.frame(7)
        return self.frames.pop(0)

    def _exposure(self, method: str, args: tuple[Any, ...]) -> Any:
        if method == "isAvailable":
            return self.exposure_available
        if method == "getMinimum":
            return self.min_ms
        if method == "getMaximum":
            return self.max_ms
        if method == "getExposureTime":
            return self.exposure_ms
        if method == "isAutomatic":
            return self.automatic
        if method == "setAutomatic":
            self.automatic = bool(args[1])
            return None
        if method == "setExposureTime":
            self.exposure_ms = float(args[1]) * self.write_readback_scale
            return None
        raise AssertionError(f"未预期的曝光方法: {method} {args!r}")


@pytest.fixture
def fake_server(monkeypatch: pytest.MonkeyPatch) -> _FakeRayCiServer:
    server = _FakeRayCiServer()
    monkeypatch.setattr(
        "ao_shaping.drivers.ccd.rayci.driver.xmlrpc.client.ServerProxy",
        lambda *args, **kwargs: _FakeChain(server),
    )
    return server


def test_registration_and_lazy_export() -> None:
    assert "rayci" in list_camera_types()
    from ao_shaping.drivers import RayCiCamera as ExportedCamera

    assert ExportedCamera is RayCiCamera
    cam = create_camera(
        "rayci", cam_id=1, exposure_time_ms=5.0, url="http://127.0.0.1:9090/"
    )
    assert isinstance(cam, RayCiCamera)
    assert cam.cam_id == 1
    assert cam.exposure_time_ms == 5.0
    assert cam.url == "http://127.0.0.1:9090/"
    assert cam._proxy is None


def test_get_cam_list_uses_default_url_and_returns_ids(
    fake_server: _FakeRayCiServer,
) -> None:
    cameras = RayCiCamera.get_cam_list()
    assert [c["index"] for c in cameras] == [0, 1]
    assert cameras[0]["sName"] == "CinCam CMOS-1201"
    assert ("RayCi.LiveMode.Camera.getIdCamListSize", (-1,)) in fake_server.calls
    assert ("RayCi.LiveMode.Camera.getIdCamListItem", (-1, 0)) in fake_server.calls
    assert DEFAULT_RAYCI_URL == "http://localhost:8080/"


def test_open_close_owns_live_mode(fake_server: _FakeRayCiServer) -> None:
    cam = RayCiCamera(cam_id=1, exposure_time_ms=12.0)
    with cam as opened:
        assert opened is cam
        assert cam._doc_id == 0
        assert cam.cam_width == 4 and cam.cam_height == 3
        assert cam.get_exposure_time_ms() == 12.0
        assert ("RayCi.LiveMode.open", (3, 4)) in fake_server.calls
    assert ("RayCi.LiveMode.close", (0, True)) in fake_server.calls
    assert cam._doc_id is None and cam.cam is None
    with pytest.raises(CameraError, match="未初始化"):
        cam.get_exposure_time_ms()


def test_reuses_existing_live_mode_and_does_not_close_it(
    fake_server: _FakeRayCiServer,
) -> None:
    fake_server.live_modes = [{"nIdDoc": 7, "sName": "CinCam CCD-1202"}]
    fake_server.current_cam[7] = fake_server.cameras[1]
    cam = RayCiCamera(cam_id=1)
    cam.initialize()
    assert cam._doc_id == 7
    assert cam._owns_live_mode is False
    assert not any(path == "RayCi.LiveMode.open" for path, _ in fake_server.calls)
    cam.close()
    assert not any(path == "RayCi.LiveMode.close" for path, _ in fake_server.calls)


def test_skips_unconnected_live_mode(fake_server: _FakeRayCiServer) -> None:
    fake_server.live_modes = [{"nIdDoc": 0, "sName": "not connected"}]
    fake_server.current_cam[0] = {}
    fake_server.next_doc = 1
    cam = RayCiCamera(cam_id=0)
    cam.initialize()
    assert cam._doc_id == 1
    assert cam._owns_live_mode is True


def test_open_existing_configuration_does_not_write_exposure(
    fake_server: _FakeRayCiServer,
) -> None:
    fake_server.exposure_ms = 33.0
    cam = RayCiCamera(cam_id=0, exposure_time_ms=5.0)
    cam.open_existing_configuration()
    try:
        assert cam.get_exposure_time_ms() == 33.0
        assert not any(
            path == "RayCi.LiveMode.Camera.ExposureTime.setExposureTime"
            for path, _ in fake_server.calls
        )
        assert cam._preserve_device_config is False
    finally:
        cam.close()


def test_exposure_range_clamp_readback_and_auto_exposure(
    fake_server: _FakeRayCiServer,
) -> None:
    cam = RayCiCamera(cam_id=0, exposure_time_ms=10.0)
    cam.initialize()
    assert cam.get_exposure_range() == (0.2, 200.0)
    assert cam.reset_exposure_time(500.0) == 200.0
    assert cam.exposure_time_ms == 200.0
    assert (
        "RayCi.LiveMode.Camera.ExposureTime.setExposureTime",
        (0, 200.0),
    ) in fake_server.calls
    assert cam.enable_auto_exposure(True) is True
    assert cam.get_auto_exposure_state() == {"enabled": True, "mode": 1, "target": 0}
    assert cam.set_auto_exposure_range() is False
    cam.close()


def test_exposure_write_mismatch_raises(fake_server: _FakeRayCiServer) -> None:
    fake_server.write_readback_scale = 0.5
    cam = RayCiCamera(cam_id=0)
    cam.open_existing_configuration()
    with pytest.raises(RayCiCameraError, match="曝光写入未生效"):
        cam.reset_exposure_time(10.0)
    cam.close()


def test_exposure_unavailable_reports_false_and_errors(
    fake_server: _FakeRayCiServer,
) -> None:
    fake_server.exposure_available = False
    cam = RayCiCamera(cam_id=0)
    cam.initialize()
    assert cam.enable_auto_exposure(True) is False
    with pytest.raises(RayCiCameraError, match="不支持曝光控制"):
        cam.reset_exposure_time(10.0)
    cam.close()


def test_frames_skip_first_averaging_and_roi(fake_server: _FakeRayCiServer) -> None:
    fake_server.frames = [
        fake_server.frame(1),
        fake_server.frame(10),
        fake_server.frame(20),
    ]
    cam = RayCiCamera(cam_id=0)
    cam.initialize()
    assert cam.reset_window((2, 1), (2, 2)) == ((2, 2), (2, 1))
    assert cam.get_window() == ((2, 2), (2, 1))
    frame = cam.get_numpy_image(n_sample=2, skip_first=True)
    assert isinstance(frame, AveragedFrame)
    assert frame.shape == (2, 2)
    assert np.allclose(frame, 15.0)
    assert frame.full_scale == 255.0
    assert "RayCi.LiveMode.Data.getPreviewRect" in [
        path for path, _ in fake_server.calls
    ]
    assert cam.reset_window((0, 0), (0, 0)) == ((4, 3), (2, 1))
    assert cam.get_numpy_image(n_sample=1, skip_first=False).shape == (3, 4)
    cam.close()


def test_frame_byte_count_mismatch_raises(fake_server: _FakeRayCiServer) -> None:
    fake_server.frames = [b"\x01\x02"]
    cam = RayCiCamera(cam_id=0)
    cam.initialize()
    with pytest.raises(RayCiCameraError, match="图像字节数不符"):
        cam.get_numpy_image(n_sample=1, skip_first=False)
    cam.close()


def test_invalid_cam_id_and_roi_and_n_sample(fake_server: _FakeRayCiServer) -> None:
    with pytest.raises(ConnectionAbortedError, match="未找到索引 9"):
        RayCiCamera(cam_id=9).initialize()
    cam = RayCiCamera(cam_id=0)
    cam.initialize()
    with pytest.raises(ValueError, match="ROI 尺寸"):
        cam.reset_window((1, 1), (0, 3))
    with pytest.raises(ValueError, match="n_sample"):
        cam.get_numpy_image(n_sample=0, skip_first=False)
    cam.close()


def test_xmlrpc_fault_and_transport_error_are_normalized(
    fake_server: _FakeRayCiServer,
) -> None:
    cam = RayCiCamera(cam_id=0)
    fake_server.fault_on["RayCi.LiveMode.Camera.getIdCamListSize"] = (
        xmlrpc.client.Fault(1001, "camera offline")
    )
    with pytest.raises(RayCiCameraError, match="fault 1001"):
        cam.initialize()
    del fake_server.fault_on["RayCi.LiveMode.Camera.getIdCamListSize"]
    fake_server.fault_on["RayCi.LiveMode.open"] = OSError("connection refused")
    with pytest.raises(RayCiCameraError, match="请确认 RayCi 已运行"):
        cam.initialize()
