from __future__ import annotations

import os

import numpy as np
import pytest

from scripts.slm import target_phase_exposure_probe_20261211 as probe
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy

SHAPE = (1944, 2592)


def _row(peak: float, median: float, saturated: int, exposure: float) -> dict:
    return {
        "peak": int(peak),
        "median": float(median),
        "saturated_px": int(saturated),
        "exposure_ms_readback": float(exposure),
    }


# --------------------------------------------------------------------------- #
# classify_ladder 纯判据
# --------------------------------------------------------------------------- #
def test_classify_constant_about_40_is_stop() -> None:
    rows = [_row(40, 5, 0, 0.2), _row(41, 5, 0, 2.0), _row(40, 5, 0, 20.0)]

    verdict = probe.classify_ladder(rows, 4095.0)

    assert verdict["verdict"] == "constant"
    assert verdict["pass"] is False


def test_classify_linear_is_pass() -> None:
    rows = [_row(200, 10, 0, 0.2), _row(1500, 10, 0, 2.0),
            _row(3500, 10, 0, 20.0)]

    verdict = probe.classify_ladder(rows, 4095.0)

    assert verdict["verdict"] == "approx_linear"
    assert verdict["pass"] is True
    assert verdict["alpha"] is not None


def test_classify_weak_mean_rise_is_not_pass() -> None:
    rows = [_row(40, 5, 0, 0.2), _row(42, 5, 0, 2.0), _row(45, 5, 0, 20.0)]

    verdict = probe.classify_ladder(rows, 4095.0)

    assert verdict["pass"] is False
    assert verdict["verdict"] in {"constant", "inconclusive"}


def test_classify_lowest_saturated_is_strong_pass() -> None:
    rows = [_row(4095, 5, 5000, 0.2), _row(4095, 5, 8000, 0.05)]

    verdict = probe.classify_ladder(rows, 4095.0)

    assert verdict["verdict"] == "strong_saturated"
    assert verdict["pass"] is True


def test_classify_one_nonsat_plus_saturation_is_pass() -> None:
    rows = [_row(3000, 10, 0, 0.2), _row(4095, 10, 100, 2.0)]

    verdict = probe.classify_ladder(rows, 4095.0)

    assert verdict["verdict"] == "strong_saturated"
    assert verdict["pass"] is True


# --------------------------------------------------------------------------- #
# _capture_ladder：整帧落盘 + 改曝光后取帧
# --------------------------------------------------------------------------- #
class _LadderCamera:
    def __init__(self, events: list, *, scale: float = 150.0,
                 full_scale: int = 4095) -> None:
        self.events = events
        self.scale = float(scale)
        self.full_scale = int(full_scale)
        self._exp = 0.2

    def reset_exposure_time(self, ms: float) -> float:
        self.events.append(("set", float(ms)))
        self._exp = float(ms)
        return float(ms)

    def get_exposure_time_ms(self) -> float:
        return float(self._exp)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        self.events.append(("grab", float(self._exp)))
        value = int(min(self.full_scale, round(self._exp * self.scale)))
        frame = np.full(SHAPE, 5, dtype=np.uint16)
        frame[100:110, 100:110] = value
        return frame

    def effective_full_scale(self, img: np.ndarray) -> float:
        return float(self.full_scale)


class _LadderSLM:
    def __init__(self, events: list) -> None:
        self.events = events

    def display_data(self, gray: np.ndarray, wait_time_s: float | None = None) -> None:
        self.events.append(("display", int(np.asarray(gray).max())))


def test_capture_ladder_saves_full_frames_and_gray(tmp_path) -> None:
    events: list = []
    cam = _LadderCamera(events)
    slm = _LadderSLM(events)
    manifest: dict = {}
    rec = legacy.Recorder(tmp_path, manifest)

    rows, full_scale, strong_light, high_stopped = probe._capture_ladder(
        cam, slm, rec,
        exposures=[0.2, 2.0, 20.0], strong_low_ms=0.05, settle_s=0.0,
        bit_depth=12, warmup_frames=1, sleep=lambda _s: None)

    assert len(rows) == 3
    assert full_scale == pytest.approx(4095.0)
    assert strong_light is False and high_stopped is False
    # 每档整帧原生 uint16 全幅落盘。
    for row in rows:
        frame = np.load(tmp_path / row["path"])
        assert frame.shape == SHAPE and frame.dtype == np.uint16
        assert row["saturated_px"] == 0
        assert row["requested_ms"] == pytest.approx(row["exposure_ms_readback"])
        assert row["gray_sha256"]
    assert (tmp_path / "phases/gray0_flat.npy").is_file()
    # 曝光真正改变发生在取帧之前（复用驱动 reset_exposure_time 排空旧帧）。
    assert [e[0] for e in events] == [
        "grab",  # warmup
        "set", "display", "grab",  # 0.2 ms
        "set", "display", "grab",  # 2 ms
        "set", "display", "grab",  # 20 ms
    ]
    assert [e[1] for e in events if e[0] == "set"] == [0.2, 2.0, 20.0]


def test_capture_ladder_strong_light_switches_to_low_and_stops(tmp_path) -> None:
    events: list = []
    cam = _LadderCamera(events, scale=30000.0)  # 0.2 ms 即饱和
    slm = _LadderSLM(events)
    rec = legacy.Recorder(tmp_path, {})

    rows, full_scale, strong_light, high_stopped = probe._capture_ladder(
        cam, slm, rec,
        exposures=[0.2, 2.0, 20.0], strong_low_ms=0.05, settle_s=0.0,
        bit_depth=12, warmup_frames=1, sleep=lambda _s: None)

    assert strong_light is True and high_stopped is True
    assert len(rows) == 2
    assert rows[0]["saturated_px"] > 0
    assert rows[1]["requested_ms"] == pytest.approx(0.05)
    assert rows[1]["saturated_px"] == 0


# --------------------------------------------------------------------------- #
# _run_live 全流程（fake）：gray0 -> SLM close -> cam close -> lock release
# --------------------------------------------------------------------------- #
_EVENTS: list = []
_SEEN: dict = {}


class _FakeManager:
    def __init__(self, infos: list) -> None:
        self._infos = infos

    def get_device_info(self) -> list:
        return self._infos

    def update_device_list(self, *_a, **_k):
        raise AssertionError("身份核对不得重新枚举设备")


class _Status:
    ok = True
    drive_board_id = probe.EXPECTED_SLM_DRIVE_BOARD
    option_board_id = None
    source = "driveboard"
    detail = "test"


class _IntegrationCamera:
    def __init__(self) -> None:
        self._exp = 0.2
        self.serial_number = "SN-TEST"
        self.model_name = "test-model"
        self.bit_depth = probe.EXPECTED_CAM_BIT_DEPTH
        self._device_manager = _FakeManager(
            [{"sn": "SN-TEST", "ip": probe.EXPECTED_CAM_IP}])

    def open(self) -> None:
        _EVENTS.append(("cam.open",))

    def close(self) -> None:
        _EVENTS.append(("cam.close",))

    def get_exposure_range(self) -> tuple[float, float]:
        return (0.02, 1000.0)

    def reset_exposure_time(self, ms: float) -> float:
        _EVENTS.append(("cam.set_exposure", float(ms)))
        self._exp = float(ms)
        return float(ms)

    def get_exposure_time_ms(self) -> float:
        return float(self._exp)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        _EVENTS.append(("cam.grab", float(self._exp)))
        value = int(min(4095, round(self._exp * 150.0)))
        frame = np.full(SHAPE, 5, dtype=np.uint16)
        frame[100:110, 100:110] = value
        return frame

    def get_window(self):
        return ((SHAPE[1], SHAPE[0]), (SHAPE[1] / 2.0, SHAPE[0] / 2.0))

    def effective_full_scale(self, img: np.ndarray) -> float:
        return 4095.0


class _IntegrationSLM:
    def open(self) -> None:
        _EVENTS.append(("slm.open",))

    def close(self) -> None:
        _EVENTS.append(("slm.close",))

    def require_drive_board(self) -> str:
        return probe.EXPECTED_SLM_DRIVE_BOARD

    def get_wavelength_info(self) -> tuple[int, int]:
        return (1064, 993)

    def drive_board_status(self) -> _Status:
        return _Status()

    def display_data(self, gray: np.ndarray, wait_time_s: float | None = None) -> None:
        _EVENTS.append(("slm.display_data", int(np.asarray(gray).max())))


class _FakeLock:
    token = "fake-token"

    def release(self) -> bool:
        _EVENTS.append(("lock.release",))
        return True


class _FakeLockClass:
    @classmethod
    def acquire(cls, path, *, wait_s, poll_s=5.0, note=""):
        _EVENTS.append(("lock.acquire",))
        return _FakeLock()


def test_run_live_order_env_and_manifest(tmp_path, monkeypatch) -> None:
    _EVENTS.clear()
    _SEEN.clear()

    monkeypatch.setenv(probe.EXPOSURE_LIMIT_ENV, "111")
    monkeypatch.setattr(probe.tool, "_wait_for_camera_idle",
                        lambda deadline, poll_s=5.0: [])
    monkeypatch.setattr(probe.tool, "_camera_occupiers", lambda: [])
    monkeypatch.setattr(probe.tool, "RepoBenchLock", _FakeLockClass)
    monkeypatch.setattr(probe.legacy, "_git_head", lambda: "test-head")
    monkeypatch.setattr(probe.time, "sleep", lambda _s: None)

    cam = _IntegrationCamera()
    slm = _IntegrationSLM()

    def fake_make_camera(ns, exposure_ms):
        _SEEN["env_at_construct"] = os.environ.get(probe.EXPOSURE_LIMIT_ENV)
        return cam

    monkeypatch.setattr(probe, "_create_camera", fake_make_camera)
    monkeypatch.setattr(probe, "_create_slm", lambda ns: slm)

    ns = probe.build_parser().parse_args([
        "--out-dir", str(tmp_path / "probe_out"),
        "--post-acquire-delay-s", "0",
    ])

    code = probe._run_live(ns)

    assert code == 0
    # 曝光安全上限在构造相机前已显式设置，结束后恢复原值。
    assert _SEEN["env_at_construct"] == probe.EXPOSURE_LIMIT_ENV_VALUE
    assert os.environ.get(probe.EXPOSURE_LIMIT_ENV) == "111"

    # 收尾顺序：gray0 复位 -> SLM close -> 相机 close -> 锁释放。
    names = [e[0] for e in _EVENTS]
    assert names.index("slm.display_data") < names.index("slm.close")
    assert names.index("slm.close") < names.index("cam.close")
    assert names.index("cam.close") < names.index("lock.release")
    assert _EVENTS[names.index("slm.display_data")][1] == 0  # gray0 全零

    out = tmp_path / "probe_out"
    manifest = __import__("json").loads(
        (out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["capture_complete"] is True
    assert manifest["verdict"]["verdict"] == "approx_linear"
    assert len(manifest["captures"]) == 3
    for row in manifest["captures"]:
        assert row["dtype"] == "uint16"
        assert list(row["shape"]) == list(SHAPE)
        assert row["requested_ms"] == pytest.approx(row["exposure_ms_readback"])
        assert "gray_sha256" in row
    assert manifest["device"]["exposure_range_ms"] == [0.02, 1000.0]
    assert (out / "device_release.json").is_file()
    release = __import__("json").loads(
        (out / "device_release.json").read_text(encoding="utf-8"))
    assert release["lock_released"] is True
    assert release["devices"]["slm"]["closed"] is True
    assert release["devices"]["camera"]["closed"] is True
