"""Offline tests. All SDK and mutex objects are local fakes."""

from __future__ import annotations
import datetime as dt
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from scripts.slm.issue272_bench import Bench, EXPECTED_CAMERA_SN, EXPECTED_SLM_SN
from scripts.slm.issue272_capture_v2 import capture
from scripts.slm.issue272_patterns import render

LAST = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)


def fake(out: Path, bad: str = "") -> NS:
    def feature(v: object) -> NS:
        return NS(get=lambda: v)

    node = NS(
        DeviceSerialNumber=feature("wrong" if bad == "camera" else EXPECTED_CAMERA_SN),
        DeviceModelName=feature("MER2-507-23GM NIR"),
        Gain=feature(0.0),
        ExposureAuto=feature((0, "Off")),
        GainAuto=feature((0, "Off")),
        PixelFormat=feature((0, "Mono8")),
        ExposureTime=NS(get=lambda: 50.0, get_range=lambda: {"min": 50, "max": 10000}),
    )
    if bad == "missing":
        del node.DeviceSerialNumber
    if bad == "gain":
        del node.Gain
    if bad == "exposure":
        node.ExposureTime.get = lambda: 90.0
    lock = Mock(
        path=out / "fake",
        acquire=Mock(return_value=bad != "busy"),
        release=Mock(return_value=None),
    )
    slm = Mock(MAX_GRAYSCALE_VALUE=1023)
    slm.require_drive_board.return_value = "wrong" if bad == "slm" else EXPECTED_SLM_SN
    slm.get_serial_number.return_value = EXPECTED_SLM_SN
    slm.serial_source.return_value = (
        "optionboard_fallback" if bad == "source" else "driveboard"
    )
    slm.get_wavelength_info.return_value = (
        532 if bad == "wl" else 1064,
        992 if bad == "gray" else 993,
    )
    slm.set_grayscale.return_value = None
    sdk = Mock()
    sdk.SLM_Ctrl_Open.return_value = int(bad == "open")
    sdk.SLM_Ctrl_Close.return_value = int(bad == "close")
    cam = Mock(cam=node, close=Mock(return_value=None))
    if bad == "partial":
        cam.open_existing_configuration.side_effect = RuntimeError("partial")
    if bad == "reset":
        slm.set_grayscale.side_effect = RuntimeError("reset")
    if bad == "release":
        lock.release.side_effect = RuntimeError("release")
    if bad == "read":
        node.Gain.get = Mock(side_effect=[0.0, 2.0])
    if bad == "display":
        slm.display_data.side_effect = RuntimeError("display")

    def image(n: int, skip: bool) -> np.ndarray:
        if not skip:
            return np.zeros(1)
        state = json.loads((out / "manifest.json").read_text())
        assert len(state["frames"]) == slm.display_data.call_count
        raw = np.zeros((1944, 2592), np.uint8)
        idx = slm.display_data.call_count
        raw[200, 500 if idx == 2 and bad != "static" else 200] = (
            255 if bad == "sat" else 130
        )
        return raw

    cam.get_numpy_image.side_effect = image
    manager = NS(update_device_list=lambda: (1, [dict(sn=EXPECTED_CAMERA_SN)]))
    deps = dict(
        slm_cls=lambda **kwargs: slm,
        sdk=sdk,
        slm_ok=0,
        create_camera=lambda *a, **kw: cam,
        gxipy=NS(DeviceManager=lambda: manager),
    )
    bench = Bench(factory=lambda: deps, mutex=lambda: lock)
    return NS(bench=bench, slm=slm, cam=cam, lock=lock, sdk=sdk)


def run(out: Path, bad: str = "") -> tuple[NS, dict]:
    f = fake(out, bad)
    row = dict(group="diff", period=64, low=0, high=125)
    row["sha256"] = (
        "bad" if bad == "hash" else hashlib.sha256(render(row, 993)).hexdigest()
    )
    cfg = dict(
        two_pi_gray=993,
        frames=[row],
        probe=dict(group="probe", period=32, low=0, high=496),
    )
    code = capture(out, cfg, LAST, f.bench)
    m = json.loads((out / "manifest.json").read_text())
    assert code == m["exit_code"] == (3 if bad else 0), m
    return f, m


def test_actual_send_and_live_manifest(tmp_path: Path) -> None:
    f, m = run(tmp_path)
    assert len(m["frames"]) == 3
    for rec, call in zip(m["frames"], f.slm.display_data.call_args_list, strict=True):
        assert np.array_equal(call.args[0], np.load(tmp_path / rec["gray_file"]))
        assert hashlib.sha256(call.args[0]).hexdigest() == rec["command_sha256"]
        assert rec["gain"] == 0 and rec["exposure_ms"] == 0.05
    f.cam.open_existing_configuration.assert_called_once()
    f.lock.release.assert_called_once()
    f.slm.set_grayscale.assert_called_once_with(0)
    f.sdk.SLM_Ctrl_Close.assert_called_once()
    f.cam.close.assert_called_once()


@pytest.mark.parametrize(
    "bad",
    [
        "busy",
        "open",
        "slm",
        "source",
        "wl",
        "gray",
        "camera",
        "missing",
        "gain",
        "partial",
        "exposure",
        "read",
        "static",
        "sat",
        "display",
        "hash",
        "reset",
        "close",
        "release",
    ],
)
def test_failure(tmp_path: Path, bad: str) -> None:
    f, m = run(tmp_path, bad)
    if bad == "busy":
        f.lock.release.assert_not_called()
        f.sdk.SLM_Ctrl_Open.assert_not_called()
        return
    f.lock.release.assert_called_once()
    if bad != "open":
        f.sdk.SLM_Ctrl_Close.assert_called_once()
    if bad in (
        "slm",
        "source",
        "wl",
        "gray",
        "open",
        "partial",
        "camera",
        "missing",
        "gain",
    ):
        f.slm.display_data.assert_not_called()
        f.slm.set_grayscale.assert_not_called()
        assert "error" in m
    if bad not in ("slm", "source", "wl", "gray", "open"):
        f.cam.close.assert_called_once()
    if bad in ("reset", "release", "close"):
        assert m["cleanup"]["errors"]
    if bad in ("hash", "static"):
        assert f.slm.display_data.call_count == 2
    if bad == "sat":
        assert m["frames"][0]["saturated_pixels"] == 1
