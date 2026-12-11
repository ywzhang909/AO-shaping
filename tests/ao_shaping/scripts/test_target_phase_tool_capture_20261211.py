from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm import target_phase_tool_capture_20261211 as capture


class _DisplaySLM:
    def __init__(self) -> None:
        self.last: np.ndarray | None = None

    def display_data(self, gray: np.ndarray, wait_time_s: float | None = None) -> None:
        self.last = np.asarray(gray).copy()


class _ConstCamera:
    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        return np.zeros((1944, 2592), dtype=np.uint16)


class _ExposureCamera:
    """第一次欠曝、第二次落入 2000–3600 窗口的确定性假相机。"""

    def __init__(self) -> None:
        self.exposure = 0.0
        self.calls = 0

    def reset_exposure_time(self, ms: float) -> None:
        self.exposure = float(ms)

    def get_exposure_time_ms(self) -> float:
        return self.exposure

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        self.calls += 1
        peak = 1000.0 if self.calls == 1 else 3000.0
        frame = np.zeros((1944, 2592), dtype=np.uint16)
        frame[10, 10] = int(peak)
        return frame


def test_repo_lock_releases_only_own_token(tmp_path: Path) -> None:
    path = tmp_path / "bench.lock"
    lock = capture.RepoBenchLock.acquire(path, wait_s=0.0)
    assert lock is not None and path.is_file()

    assert capture.RepoBenchLock.acquire(path, wait_s=0.0) is None
    path.write_text(json.dumps({"token": "someone-else"}), encoding="utf-8")
    assert lock.release() is False
    assert path.is_file()

    path.write_text(json.dumps({"token": lock.token}), encoding="utf-8")
    assert lock.release() is True
    assert not path.exists()


def test_gray993_is_displayed_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    phase = np.array([[-2 * np.pi, -np.pi, 0.0], [np.pi, 2 * np.pi, 5.0]])
    gray = capture._gray993(phase)
    key = legacy._sha256_array(np.asarray(phase, dtype=np.float64))
    monkeypatch.setattr(capture, "_GRAY_BY_PHASE_SHA", {key: gray})
    slm, cam = _DisplaySLM(), _ConstCamera()

    frame, shown = capture._display_and_grab(cam, slm, phase, 0.0)

    assert frame.shape == (1944, 2592) and frame.dtype == np.uint16
    assert shown.dtype == np.uint16 and int(shown.max()) <= 993
    np.testing.assert_array_equal(shown, gray)
    np.testing.assert_array_equal(slm.last, gray)
    assert gray[0, 1] == 496  # π -> rint(993/2)，而不是 1023/2


def test_exposure_stage_saves_every_attempt(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    args = SimpleNamespace(panel_h=1200, panel_w=1920, bit_depth=12,
                           settle_s=0.0, exposure_a=0.2)
    rec = legacy.Recorder(tmp_path, {"frames": []})
    monkeypatch.setattr(legacy, "_display_and_grab", capture._display_and_grab)

    exposure, flat, diag, final_gray = capture._run_exposure_stage(
        _ExposureCamera(), _DisplaySLM(), rec, args)

    assert [a["peak"] for a in diag["attempts"]] == [1000.0, 3000.0]
    assert diag["converged_attempt"] == 1
    assert exposure == pytest.approx(0.28)
    attempt_frames = [row for row in rec.frames if row["role"] == "zero"
                      and row["label"].startswith("exposure_attempt_")]
    attempt_gray = [row for row in rec.frames if row["role"] == "phase_command"
                    and row["label"].startswith("exposure_attempt_")]
    assert len(attempt_frames) == len(attempt_gray) == 2
    for row in attempt_frames:
        frame = np.load(tmp_path / row["path"])
        assert frame.shape == (1944, 2592) and frame.dtype == np.uint16
        assert row["attempt"] in (1, 2)
        assert row["exposure_ms"] == pytest.approx(exposure if row["attempt"] == 2 else 0.2)
    for row in attempt_gray:
        gray = np.load(tmp_path / row["path"])
        assert gray.dtype == np.uint16 and int(gray.max()) <= 993
    assert flat.max() == 3000
    assert int(final_gray.max()) <= 993
    assert (tmp_path / "capture_manifest.json").is_file()
    assert legacy._display_and_grab is capture._display_and_grab


class _AbsentDevice:
    def __init__(self) -> None:
        self.calls = 0

    def open(self) -> None:
        self.calls += 1
        raise RuntimeError("错误码: -10002 未找到USB设备")


def test_minus_10002_stops_without_retry() -> None:
    device = _AbsentDevice()
    with pytest.raises(capture.DeviceAbsentHardStop):
        capture._open_once(device, "SLM")
    assert device.calls == 1


class _CachedInfoManager:
    """只提供缓存列表；任何重新枚举都必须失败。"""

    def __init__(self, infos):
        self._infos = infos

    def get_device_info(self):
        return self._infos

    def update_device_list(self, *_args, **_kwargs):
        raise AssertionError("身份核对不得重新枚举设备")


class _IdentityCamera:
    def __init__(self, *, sn="SN-A", ip="169.254.220.100", bit_depth=12,
                 window=((2592, 1944), (1296.0, 972.0)), manager=...):
        self.serial_number = sn
        self.model_name = "test-model"
        self.bit_depth = bit_depth
        self._window = window
        if manager is ...:
            manager = _CachedInfoManager([{"sn": sn, "ip": ip}] if ip else [{"sn": sn, "ip": ""}])
        self._device_manager = manager

    def get_window(self):
        if self._window is None:
            raise RuntimeError("device ROI readback unavailable")
        return self._window


class _IdentityStatus:
    def __init__(self, drive_board_id=capture.EXPECTED_SLM_DRIVE_BOARD):
        self.ok = drive_board_id is not None
        self.drive_board_id = drive_board_id
        self.option_board_id = None
        self.source = "driveboard" if drive_board_id else None
        self.detail = "test"


class _IdentitySLM:
    def __init__(self, status=...):
        self._status = _IdentityStatus() if status is ... else status

    def drive_board_status(self):
        return self._status

    def get_serial_number(self, timeout=0.0):
        raise AssertionError("身份核对不得再做一次板 ID 读取")


_NS = capture.argparse.Namespace(cam_type="daheng", cam_id=0,
                                 slm_number=1, slm_wavelength=1064)


def test_identity_checks_constraints_on_open_handle() -> None:
    result = capture._verify_device_identity(
        _IdentityCamera(), _IdentitySLM(), _NS, wavelength_info=(1064, 993))

    assert result["pass"] is True
    assert result["checked_on_open_handle"] is True
    assert result["extra_probe_open"] is False
    assert all(ok is True for ok in result["checks"].values())
    assert result["mismatches"] == []
    assert result["unavailable"] == {}
    assert result["actual"]["camera"]["ip"] == "169.254.220.100"
    assert (result["actual"]["slm"]["drive_board_id"]
            == capture.EXPECTED_SLM_DRIVE_BOARD)


def test_identity_mismatch_is_reported() -> None:
    cam = _IdentityCamera(ip="169.254.220.101", bit_depth=8,
                          window=((1280, 1024), (640.0, 512.0)))
    slm = _IdentitySLM(_IdentityStatus(drive_board_id="WRONG-BOARD"))

    result = capture._verify_device_identity(cam, slm, _NS)

    assert result["pass"] is False
    assert result["checks"]["camera.ip"] is False
    assert result["checks"]["camera.bit_depth"] is False
    assert result["checks"]["camera.full_shape"] is False
    assert result["checks"]["slm.drive_board_id"] is False
    assert set(result["mismatches"]) == {
        "camera.ip", "camera.bit_depth", "camera.full_shape", "slm.drive_board_id"}


def test_identity_missing_metadata_is_null_with_reason() -> None:
    cam = _IdentityCamera(ip=None, bit_depth=None, window=None, manager=None)
    result = capture._verify_device_identity(cam, _IdentitySLM(None), _NS)

    # 缺少 metadata 只记 null + 原因，不伪造成 True，也不因此判失败。
    for key in ("camera.ip", "camera.bit_depth", "camera.full_shape",
                "slm.drive_board_id"):
        assert result["checks"][key] is None
    assert result["pass"] is True
    assert "camera.ip" in result["unavailable"]
    assert "camera.bit_depth" in result["unavailable"]
    assert "camera.window" in result["unavailable"]
    assert "slm.drive_board_id" in result["unavailable"]
    assert result["actual"]["camera"]["ip"] is None
    assert result["actual"]["slm"]["drive_board_id"] is None


def test_identity_uses_cached_device_list_only() -> None:
    class _NoCacheManager(_CachedInfoManager):
        def get_device_info(self):
            return None

    cam = _IdentityCamera(manager=_NoCacheManager([]))
    result = capture._verify_device_identity(cam, _IdentitySLM(), _NS)

    assert result["actual"]["camera"]["ip"] is None
    assert "缓存列表为空" in result["unavailable"]["camera.ip"]
    assert result["pass"] is True

class _ShutdownSLM:
    def __init__(self, events, *, fail_display=False, fail_close=False):
        self.events = events
        self.fail_display = fail_display
        self.fail_close = fail_close

    def display_data(self, gray, wait_time_s=None):
        self.events.append(("slm.display_data", tuple(gray.shape), str(gray.dtype),
                            int(gray.max())))
        if self.fail_display:
            raise RuntimeError("display_data failed")

    def close(self):
        self.events.append(("slm.close",))
        if self.fail_close:
            raise RuntimeError("slm close failed")


class _ShutdownCamera:
    def __init__(self, events):
        self.events = events

    def close(self):
        self.events.append(("camera.close",))


class _ShutdownLock:
    def __init__(self, events):
        self.events = events

    def release(self):
        self.events.append(("lock.release",))
        return True


def test_shutdown_order_gray0_then_closes_then_lock() -> None:
    events = []
    shutdown = capture._shutdown_sequence(
        _ShutdownCamera(events), _ShutdownSLM(events),
        cam_opened=True, slm_opened=True, slm_reset_enabled=True,
        panel_shape=(1200, 1920), lock=_ShutdownLock(events),
        close_errors=[])

    assert shutdown["sequence"] == [
        "slm_flat_gray0", "slm_close", "camera_close", "lock_release"]
    assert [event[0] for event in events] == [
        "slm.display_data", "slm.close", "camera.close", "lock.release"]
    assert events[0][1:] == ((1200, 1920), "uint16", 0)
    flat = shutdown["slm_flat_gray0"]
    assert flat["attempted"] is True and flat["ok"] is True
    assert flat["started_at_utc"] and flat["finished_at_utc"]
    assert shutdown["devices"]["slm"]["closed"] is True
    assert shutdown["devices"]["camera"]["closed"] is True
    assert shutdown["lock_release"]["released"] is True
    assert shutdown["lock_release"]["at_utc"]
    assert shutdown["closed_normally"] is True


def test_shutdown_skips_gray0_when_slm_never_opened() -> None:
    events = []
    close_errors = []
    shutdown = capture._shutdown_sequence(
        _ShutdownCamera(events), _ShutdownSLM(events),
        cam_opened=True, slm_opened=False, slm_reset_enabled=False,
        panel_shape=(1200, 1920), lock=_ShutdownLock(events),
        close_errors=close_errors)

    assert [event[0] for event in events] == ["camera.close", "lock.release"]
    flat = shutdown["slm_flat_gray0"]
    assert flat["attempted"] is False and flat["ok"] is None
    assert "gray0" in flat["skipped_reason"]
    assert shutdown["devices"]["slm"]["closed"] is False
    assert shutdown["devices"]["slm"]["skipped_reason"]
    assert shutdown["devices"]["camera"]["closed"] is True
    assert close_errors == []


def test_shutdown_records_gray0_failure_without_swallowing_closes() -> None:
    events = []
    close_errors = []
    shutdown = capture._shutdown_sequence(
        _ShutdownCamera(events), _ShutdownSLM(events, fail_display=True),
        cam_opened=True, slm_opened=True, slm_reset_enabled=True,
        panel_shape=(1200, 1920), lock=_ShutdownLock(events),
        close_errors=close_errors)

    assert [event[0] for event in events] == [
        "slm.display_data", "slm.close", "camera.close", "lock.release"]
    flat = shutdown["slm_flat_gray0"]
    assert flat["ok"] is False and "display_data failed" in flat["error"]
    assert any(err.startswith("SLM gray0:") for err in close_errors)
    assert shutdown["devices"]["slm"]["closed"] is True
    assert shutdown["lock_release"]["released"] is True
    assert shutdown["closed_normally"] is False


def test_shutdown_uses_real_opened_flags() -> None:
    events = []
    shutdown = capture._shutdown_sequence(
        None, _ShutdownSLM(events), cam_opened=False, slm_opened=True,
        slm_reset_enabled=True, panel_shape=(1200, 1920),
        lock=_ShutdownLock(events), close_errors=[])

    assert [event[0] for event in events] == [
        "slm.display_data", "slm.close", "lock.release"]
    camera = shutdown["devices"]["camera"]
    assert camera["constructed"] is False and camera["opened"] is False
    assert camera["attempted"] is False and camera["closed"] is False
    assert camera["at_utc"] is None and camera["error"] is None
    assert camera["skipped_reason"]
    assert shutdown["devices"]["slm"]["opened"] is True
