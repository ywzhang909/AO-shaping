"""Offline-testable hardware adapter for the issue #272 second-window capture.

No SDK, camera or lock module is imported at module import time. Every device
call is confined to :meth:`Bench.acquire`, :meth:`Bench.open`, :meth:`Bench.show`,
:meth:`Bench.grab`, :meth:`Bench.expose` and :meth:`Bench.close`, so unit tests
can inject a fake factory and exercise all failure paths without hardware.
"""

from __future__ import annotations

import datetime as dt
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SLM_SN = "22030108"
EXPECTED_CAMERA_SN = "FJB24112232"
EXPECTED_WAVELENGTH_NM = 1064
EXPOSURE_CAP_MS = 0.10
PEAK_FRACTION_TARGET = 0.70
SLM_CLOSE_GAP_S = 210.0
DISCARD_FRAMES_AFTER_EXPOSURE = 3


class BenchIdentityError(RuntimeError):
    """Raised when device identity or wavelength disagrees with the registry."""


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decode_feature(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii", errors="replace").strip("\x00 ")
    return str(value).strip("\x00 ")


def _hardware() -> dict[str, Any]:
    from ao_shaping.tools.slm.transfer.hardware import prepare_camera_sdk

    prepare_camera_sdk("daheng")
    import gxipy
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import _slm_win
    from ao_shaping.drivers.slm.santec.driver import Santec, SLM_OK

    return dict(
        sdk=_slm_win,
        slm_cls=Santec,
        slm_ok=SLM_OK,
        create_camera=create_camera,
        gxipy=gxipy,
    )


def _mutex() -> Any:
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, LOCK_PATH_ENV

    if os.environ.get(LOCK_PATH_ENV):
        raise RuntimeError("lock override prohibited")
    return DeviceLock.default("bench")


class Bench:
    def __init__(self, factory: Callable = _hardware, mutex: Callable = _mutex) -> None:
        self.factory, self.mutex = factory, mutex
        self.lock = self.cam = self.slm = self.sdk = None
        self.opened = self.ready = False
        self.cleanup = {}

    def acquire(self, last_close: dt.datetime) -> dict:
        gap = (dt.datetime.now(dt.timezone.utc) - last_close).total_seconds()
        if self.lock is not None or gap < 0:
            raise RuntimeError("invalid lock state or last close")
        lock = self.mutex()
        if not lock.acquire(timeout=0.0):
            raise RuntimeError("bench busy")
        self.lock = lock
        if gap < SLM_CLOSE_GAP_S:
            time.sleep(SLM_CLOSE_GAP_S - gap)
        return dict(
            path=str(lock.path),
            holder=repr(lock.holder()),
            utc=_utc(),
            last_close=last_close.isoformat(),
        )

    def open(self, g: int) -> dict:
        if self.lock is None or self.opened:
            raise RuntimeError("invalid open state")
        deps = self.factory()
        self.sdk = deps["sdk"]
        self.ok = deps["slm_ok"]
        if self.sdk.SLM_Ctrl_Open(1) != self.ok:
            raise RuntimeError("SLM_Ctrl_Open failed")
        self.opened = True
        self.slm = deps["slm_cls"](slm_number=1, wavelength=1064, video_mode=0)
        self.slm.is_open = True
        sn = self.slm.require_drive_board()
        if sn != EXPECTED_SLM_SN or self.slm.get_serial_number() != sn:
            raise BenchIdentityError("SLM-200 drive board mismatch")
        source = self.slm.serial_source()
        wl, actual = self.slm.get_wavelength_info()
        if (
            source not in ("driveboard", "driveboard_readsd")
            or wl != EXPECTED_WAVELENGTH_NM
            or actual != g
            or not 900 <= g <= 1023
        ):
            raise BenchIdentityError(
                f"wrong source, wavelength or 2π gray: {source}, {wl}, {actual}"
            )
        count, devices = deps["gxipy"].DeviceManager().update_device_list()
        if count != 1 or len(devices) != 1 or devices[0]["sn"] != EXPECTED_CAMERA_SN:
            raise BenchIdentityError("camera enumeration mismatch")
        self.cam = deps["create_camera"]("daheng", 0, exposure_time_ms=0.05)
        self.cam.open_existing_configuration()
        node = self.cam.cam
        serial = _decode_feature(node.DeviceSerialNumber.get())
        model = _decode_feature(node.DeviceModelName.get())
        if serial != EXPECTED_CAMERA_SN or model != "MER2-507-23GM NIR":
            raise BenchIdentityError("post-open camera mismatch")
        if (
            any(feature.get()[0] != 0 for feature in (node.ExposureAuto, node.GainAuto))
            or node.PixelFormat.get()[1] != "Mono8"
        ):
            raise BenchIdentityError("require manual exposure/gain and Mono8")
        bounds = node.ExposureTime.get_range()
        self.lo, self.hi = float(bounds["min"]) / 1000, float(bounds["max"]) / 1000
        self.gain = float(node.Gain.get())
        initial = float(node.ExposureTime.get()) / 1000
        if not (
            0 < self.lo <= min(self.hi, EXPOSURE_CAP_MS)
            and math.isfinite(self.gain)
            and self.lo <= initial <= self.hi
        ):
            raise BenchIdentityError("invalid exposure or gain")
        self.ready = True
        return dict(
            slm_model="SLM-200",
            slm_sn=sn,
            source=source,
            wavelength_nm=wl,
            two_pi_gray=actual,
            camera_sn=serial,
            camera_model=model,
            gain=self.gain,
            initial_ms=initial,
            exposure_range_ms=[self.lo, self.hi],
        )

    def expose(self, ms: float) -> None:
        if not self.ready or not self.lo <= ms <= min(self.hi, EXPOSURE_CAP_MS):
            raise ValueError("unsafe exposure")
        self.cam.reset_exposure_time(ms)
        for _ in range(DISCARD_FRAMES_AFTER_EXPOSURE):
            self.cam.get_numpy_image(1, False)
        self.target = ms

    def show(self, gray: np.ndarray) -> None:
        if (
            not self.ready
            or gray.dtype != np.uint16
            or gray.shape != (1200, 1920)
            or gray.max() > min(1023, self.slm.MAX_GRAYSCALE_VALUE)
        ):
            raise ValueError("invalid state or panel data")
        self.slm.display_data(gray, wait_time_s=None)

    def grab(self) -> tuple[np.ndarray, float, float]:
        raw = self.cam.get_numpy_image(1, True)
        exp = float(self.cam.cam.ExposureTime.get()) / 1000
        gain = float(self.cam.cam.Gain.get())
        if raw.shape != (1944, 2592) or raw.dtype != np.uint8:
            raise RuntimeError("require full Mono8 frame")
        if not (
            self.lo <= exp <= EXPOSURE_CAP_MS
            and abs(exp - self.target) < 0.00051
            and gain == self.gain
        ):
            raise RuntimeError(f"exposure/gain mismatch {exp}, {gain}")
        return raw, exp, gain

    def close(self) -> dict:
        errors = []
        self.cleanup = dict(errors=errors, lock_released=False)

        def attempt(name: str, fn: Callable) -> None:
            try:
                self.cleanup[name] = fn()
            except BaseException as exc:
                errors.append(f"{name}: {exc!r}")

        if self.ready:
            attempt("gray_zero", lambda: self.slm.set_grayscale(0))
        self.ready = False
        if self.opened:
            attempt("slm_close", lambda: int(self.sdk.SLM_Ctrl_Close(1)))
            if self.cleanup.get("slm_close") != self.ok:
                errors.append("SLM close failed")
            if self.slm is not None:
                self.slm.is_open = False
            self.opened = False
        if self.cam is not None:
            attempt("camera_close", self.cam.close)
            self.cam = None
        if self.lock is not None:
            attempt("release", self.lock.release)
            self.cleanup["lock_released"] = "release" in self.cleanup
            attempt("exists_after", self.lock.path.exists)
            self.lock = None
        self.cleanup["utc"] = _utc()
        if errors:
            raise RuntimeError(f"cleanup incomplete: {errors}")
        return self.cleanup
