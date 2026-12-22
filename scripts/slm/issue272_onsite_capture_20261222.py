"""Single-window issue #272 on-site capture on the 1064 nm Santec SLM-200 bench (2026-12-22).

Continuous authoritative bench lock, single SLM open, single camera open.
Full-frame raw CCD frames and exact 10-bit SLM gray arrays are saved read-only.
No dark-frame subtraction is performed: the laser has no software shutter and
physical beam blocking is unavailable. Short-exposure median-background
diagnostics are explicitly labelled as such (see report for the cited rule).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.ndimage import gaussian_filter

PANEL_W, PANEL_H = 1920, 1200
TWO_PI_GRAY = 993  # device readback from identity probe, @1064 nm
TWO_PI = 2.0 * np.pi


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _readonly(path: Path) -> None:
    os.chmod(path, 0o444)


def _run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def _phase_to_gray(phase: np.ndarray) -> np.ndarray:
    return np.clip(np.round((np.mod(phase, TWO_PI) / TWO_PI) * TWO_PI_GRAY), 0, 1023).astype(np.uint16)


def _ramp(period_px: float, ky: float = 0.0, offset_gray: float = 0.0) -> np.ndarray:
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    phase = TWO_PI * (xx / period_px + ky * yy) + TWO_PI * offset_gray / TWO_PI_GRAY
    return _phase_to_gray(phase)


def _grating(period_px: int, gray_high: int) -> np.ndarray:
    xx = np.arange(PANEL_W)[None, :]
    return np.broadcast_to(((xx % period_px) < (period_px // 2)).astype(np.uint16) * int(gray_high), (PANEL_H, PANEL_W)).copy()


def _split_carrier(period_px: int, gray_step: int, tilt_ky: float = 0.0015) -> np.ndarray:
    left = _ramp(period_px, ky=+tilt_ky)
    right = _ramp(period_px, ky=-tilt_ky, offset_gray=float(gray_step))
    out = left.copy()
    out[:, PANEL_W // 2:] = right[:, PANEL_W // 2:]
    return out


def _zernike_phase(coeffs: dict[tuple[int, int], float]) -> np.ndarray:
    """Real Zernike polynomials on the panel's inscribed disc, in radians."""
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    r = min(PANEL_W, PANEL_H) / 2.0
    x = (xx - (PANEL_W - 1) / 2.0) / r
    y = (yy - (PANEL_H - 1) / 2.0) / r
    rho2 = x * x + y * y
    theta = np.arctan2(y, x)
    out = np.zeros((PANEL_H, PANEL_W), dtype=np.float64)
    outside = rho2 > 1.0
    for (n, m), amp in coeffs.items():
        if (n - abs(m)) % 2 != 0:
            raise ValueError(f"invalid Zernike (n,m)={(n, m)}")
        radial = np.zeros_like(rho2)
        for k in range((n - abs(m)) // 2 + 1):
            num = (-1) ** k * math.factorial(n - k)
            den = (
                math.factorial(k)
                * math.factorial((n + abs(m)) // 2 - k)
                * math.factorial((n - abs(m)) // 2 - k)
            )
            radial += (num / den) * rho2 ** (n // 2 - k)
        angular = np.cos(abs(m) * theta) if m >= 0 else np.sin(abs(m) * theta)
        out += amp * radial * angular
    out[outside] = 0.0
    return out


def _build_patterns(two_pi_gray: int) -> list[dict]:
    global TWO_PI_GRAY
    TWO_PI_GRAY = two_pi_gray
    patterns: list[dict] = []

    def add(group: str, name: str, gray: np.ndarray, **meta) -> None:
        gray = np.asarray(gray, dtype=np.uint16)
        assert gray.shape == (PANEL_H, PANEL_W), (name, gray.shape)
        assert gray.min() >= 0 and gray.max() <= 1023
        patterns.append({"group": group, "name": name, "gray": gray, **meta})

    flat = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    add("baseline", "flat_000_pre", flat, commanded_gray=0)
    add("baseline", "flat_000_post", flat, commanded_gray=0)

    # Item 5: binary phase grating (0 vs g), period 32 panel px -> +/-1 at ~+/-236 CCD px.
    for g in list(range(0, 993, 32)) + [993, 1023]:
        add("item5_lut", f"lut_g{g:04d}", _grating(32, g), period_px=32, gray_high=g)

    # Item 5: split-carrier fringe for signed phase modulo 2*pi over full 0..2*pi.
    for g in (0, 128, 256, 384, 512, 640, 768, 896, 993):
        add("item5_signed", f"fringe_g{g:04d}", _split_carrier(24, g), period_px=24, gray_step=g)

    # Item 4: gray-domain vs phase-domain blur of a binary stripe pattern.
    base = _grating(128, 496)  # ~pi depth at 993 gray/2*pi
    for sigma in (0.0, 2.0, 6.0):
        for domain in ("gray", "phase"):
            if sigma == 0.0 and domain == "phase":
                continue
            if sigma == 0.0:
                blurred = base
            elif domain == "gray":
                blurred = np.clip(np.round(gaussian_filter(base.astype(float), sigma, mode="wrap")), 0, 1023).astype(np.uint16)
            else:
                phase = base.astype(float) / two_pi_gray * TWO_PI
                blurred = _phase_to_gray(gaussian_filter(phase, sigma, mode="wrap"))
            for rep in (1, 2):
                add("item4_crosstalk", f"blur_{domain}_s{sigma:g}_r{rep}", blurred, domain=domain, sigma_px=sigma, repeat=rep)

    # Item 3: SLM defocus phase scan on a blazed carrier (no physical z stage).
    blaze32 = _ramp(32.0)
    z44 = _zernike_phase({(4, 0): 1.0})  # 2*rho^2 - 1
    for amp in (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0):
        phase = TWO_PI * blaze32 / two_pi_gray + amp * z44
        add("item3_defocus", f"defocus_a{amp:+g}", _phase_to_gray(phase), defocus_rad=amp, blaze_period_px=32)

    # Independent holdout frames for stages 1-3/5: fixed seed, Noll 5..11.
    rng = np.random.default_rng(27220261222)
    modes = [(5, 1), (5, -1), (6, 0), (6, 2), (6, -2), (7, 1), (7, -1), (8, 0)]
    for idx in range(14):
        coeffs = {m: float(v) for m, v in zip(modes, rng.uniform(-1.5, 1.5, size=len(modes)))}
        zphase = _zernike_phase(coeffs)
        with_blaze = idx >= 10
        phase = zphase + (TWO_PI * _ramp(64.0) / two_pi_gray if with_blaze else 0.0)
        add("holdout", f"holdout_{idx:02d}", _phase_to_gray(phase),
            zernike_coeffs={f"{n},{m}": v for (n, m), v in coeffs.items()},
            blaze_period_px=64 if with_blaze else None)
        if idx == 0:
            add("holdout", "holdout_00_repeat", _phase_to_gray(phase),
                zernike_coeffs={f"{n},{m}": v for (n, m), v in coeffs.items()},
                blaze_period_px=None, repeat_of="holdout_00")

    return patterns


def _window_sum(bs: np.ndarray, cy: float, cx: float, half: int) -> float:
    y0, y1 = max(0, int(round(cy)) - half), min(bs.shape[0], int(round(cy)) + half + 1)
    x0, x1 = max(0, int(round(cx)) - half), min(bs.shape[1], int(round(cx)) + half + 1)
    return float(bs[y0:y1, x0:x1].sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--identity", type=Path, default=ROOT / "data/debug/sim2f_issue272_onsite_20261222/identity/identity.json")
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--exposure-ms", type=float, default=0.10)
    ap.add_argument("--min-slm-close-gap-s", type=float, default=210.0)
    ap.add_argument("--lock-timeout-s", type=float, default=30.0)
    args = ap.parse_args()

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "frames").mkdir()
    (out / "gray").mkdir()

    from ao_shaping.drivers.ccd.common import (
        create_camera, full_scale, get_camera_exposure_ms, is_saturated, set_camera_exposure_ms,
    )
    from ao_shaping.drivers.slm.santec import _slm_win as sdk
    from ao_shaping.drivers.slm.santec.driver import SLM_OK, Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer.hardware import prepare_camera_sdk

    identity = json.loads(args.identity.read_text("utf-8"))
    if not identity.get("identity_accepted") or identity.get("serial_number") != "22030108":
        print("ERROR: SLM identity not accepted; refusing capture", file=sys.stderr)
        return 3
    two_pi_gray = int(identity["wavelength_nm_and_two_pi_gray"][1])

    lock = DeviceLock.default("bench")
    legacy = ROOT / "data/debug/.device.lock"
    sentinel = ROOT / "data/debug/bench.lock"
    legacy_before = legacy.read_bytes().hex() if legacy.exists() else None
    sentinel_before = sentinel.exists()

    manifest: dict = {
        "purpose": "issue272-minimal-feasible-onsite-capture",
        "created_utc": _utc(),
        "git_head": _run(["git", "rev-parse", "HEAD"]),
        "script": str(Path(__file__).relative_to(ROOT)),
        "script_sha256": _sha256_file(Path(__file__)),
        "command": [sys.executable, *sys.argv],
        "identity_source": str(args.identity),
        "devices": {
            "slm": {"model": "Santec SLM-200", "slm_number": args.slm_number,
                    "serial_number": identity["serial_number"], "serial_source": identity["serial_source"],
                    "wavelength_nm": identity["wavelength_nm_and_two_pi_gray"][0],
                    "two_pi_grayscale": two_pi_gray, "panel": [PANEL_W, PANEL_H], "bit_depth": 10},
            "ccd": {"model": "Daheng MER2-507-23GM NIR", "cam_id": args.cam_id,
                    "sn": "FJB24112232", "ip": "169.254.220.100",
                    "gain": "driver exposes no gain control; device default unchanged"},
            "laser": {"wavelength_nm": 1064, "shutter": "none; no user darkening performed"},
        },
        "lock": {"path": str(lock.path), "sentinel_before": sentinel_before,
                 "legacy_dot_device_lock_before": legacy_before},
        "dark_frames": "none (no software shutter and no physical beam blocking); median-background diagnostics only",
        "exposure_ms_requested": args.exposure_ms,
        "saturation_policy": "zero saturated pixels required; a saturated item is retried once then stopped",
        "frames": [],
        "errors": [],
    }

    slm = None
    cam = None
    opened = False
    exit_code = 0
    try:
        if not lock.acquire(timeout=args.lock_timeout_s):
            raise RuntimeError(f"authoritative bench lock busy: {lock.holder()}")
        manifest["lock"]["acquired"] = True
        manifest["lock"]["holder"] = repr(lock.holder())

        # Hardware discipline: >=210 s after the previous SLM close, waiting under lock.
        last_close = dt.datetime.fromisoformat(identity["timestamp_end"])
        gap = (dt.datetime.now(dt.timezone.utc) - last_close).total_seconds()
        if gap < args.min_slm_close_gap_s:
            wait_s = args.min_slm_close_gap_s - gap
            manifest["lock"]["post_acquire_wait_s"] = round(wait_s, 2)
            print(f"holding lock, waiting {wait_s:.1f} s for SLM open/close gap", flush=True)
            time.sleep(wait_s)
        manifest["lock"]["gap_since_previous_close_s"] = round(
            (dt.datetime.now(dt.timezone.utc) - last_close).total_seconds(), 2)

        ret = sdk.SLM_Ctrl_Open(args.slm_number)
        manifest["slm_open_return"] = int(ret)
        if ret != SLM_OK:
            raise RuntimeError(f"SLM_Ctrl_Open returned {ret}")
        opened = True
        time.sleep(0.5)
        slm = Santec(slm_number=args.slm_number, wavelength=1064, video_mode=0)
        slm.is_open = True
        status = slm.check_drive_board()
        if status.source not in ("driveboard", "driveboard_readsd") or status.drive_board_id != identity["serial_number"]:
            raise RuntimeError(f"drive board identity changed: {status}")
        manifest["slm_drive_board_status"] = {
            "ok": status.ok, "drive_board_id": status.drive_board_id, "source": status.source,
        }
        manifest["slm_wavelength_info"] = list(slm.get_wavelength_info())
        if int(manifest["slm_wavelength_info"][0]) != 1064 or int(manifest["slm_wavelength_info"][1]) != two_pi_gray:
            raise RuntimeError("wavelength/2pi-gray readback drifted from identity")
        slm.set_grayscale(0)

        prepare_camera_sdk("daheng")
        cam = create_camera("daheng", args.cam_id, exposure_time_ms=args.exposure_ms)
        cam.open()
        set_camera_exposure_ms(cam, args.exposure_ms)
        exposure_readback = get_camera_exposure_ms(cam)
        manifest["exposure_ms_readback"] = float(exposure_readback)
        print(f"SLM #{args.slm_number} and Daheng camera open; exposure={exposure_readback:.4f} ms", flush=True)

        patterns = _build_patterns(two_pi_gray)
        frozen_config = {
            "created_utc": _utc(),
            "two_pi_grayscale": two_pi_gray,
            "exposure_ms": exposure_readback,
            "frame_count": len(patterns),
            "pattern_order": [{"group": p["group"], "name": p["name"],
                               **{k: v for k, v in p.items() if k not in ("gray", "group", "name")}}
                              for p in patterns],
        }
        (out / "config.json").write_text(json.dumps(frozen_config, ensure_ascii=False, indent=2), encoding="utf-8")
        _readonly(out / "config.json")
        print(f"frozen {len(patterns)} frames in config.json", flush=True)

        # Pre-check exposure on flat_000_pre; at most one retry at half exposure.
        pre = patterns[0]
        for attempt in range(2):
            slm.display_data(pre["gray"], wait_time_s=0.20)
            raw = np.asarray(cam.get_numpy_image(1, True))
            if not is_saturated(raw, cam):
                break
            if attempt == 1:
                raise RuntimeError("saturated at reduced exposure; aborting capture")
            new_exp = exposure_readback / 2.0
            set_camera_exposure_ms(cam, new_exp)
            exposure_readback = get_camera_exposure_ms(cam)
            manifest["exposure_retry"] = {"from_ms": manifest["exposure_ms_readback"], "to_ms": exposure_readback}
            manifest["exposure_ms_readback"] = exposure_readback
            frozen_config["exposure_ms"] = exposure_readback
            (out / "config.json").write_text(json.dumps(frozen_config, ensure_ascii=False, indent=2), encoding="utf-8")
        full_scale_value = full_scale(raw, cam)
        manifest["frame_full_scale"] = float(full_scale_value)
        manifest["raw_dtype"] = str(raw.dtype)
        manifest["raw_shape"] = list(raw.shape)

        # Locate zero order from the first flat frame; shared across all items.
        bg = float(np.median(raw))
        bs = np.maximum(raw.astype(np.float64) - bg, 0.0)
        cy, cx = np.unravel_index(np.argmax(bs), bs.shape)
        manifest["zero_order_cy_cx"] = [int(cy), int(cx)]
        manifest["flat_pre_peak"] = float(raw.max())
        manifest["flat_pre_background_median"] = bg
        print(f"zero order at (cy,cx)=({cy},{cx}), flat peak={raw.max()}, bg={bg:.2f}, scale={full_scale_value}", flush=True)

        failed_groups: set[str] = set()
        for idx, p in enumerate(patterns):
            group = p["group"]
            if group in failed_groups:
                continue
            slm.display_data(p["gray"], wait_time_s=None)
            raw = np.asarray(cam.get_numpy_image(1, True))
            sat = bool(is_saturated(raw, cam))
            peak = float(raw.max())
            bg = float(np.median(raw))
            bs = np.maximum(raw.astype(np.float64) - bg, 0.0)
            frame_file = f"frames/{idx:03d}_{p['name']}.npy"
            gray_file = f"gray/{idx:03d}_{p['name']}.npy"
            np.save(out / frame_file, raw)
            np.save(out / gray_file, p["gray"])
            _readonly(out / frame_file)
            _readonly(out / gray_file)
            rec = {
                "index": idx, "group": group, "name": p["name"],
                "frame_file": frame_file, "gray_file": gray_file,
                "timestamp_utc": _utc(),
                "frame_sha256": _sha256_file(out / frame_file),
                "gray_sha256": _sha256_file(out / gray_file),
                "frame_max": peak, "background_median": bg,
                "saturated_pixels": int(np.sum(raw >= full_scale_value)),
                "saturated": sat,
                "zero_window_sum": round(_window_sum(bs, cy, cx, 20), 3),
                "minus1_window_sum": round(_window_sum(bs, cy, cx - 236, 20), 3),
                "plus1_window_sum": round(_window_sum(bs, cy, cx + 236, 20), 3),
                **{k: v for k, v in p.items() if k not in ("gray", "group", "name")},
            }
            manifest["frames"].append(rec)
            if sat:
                manifest["errors"].append({"index": idx, "name": p["name"], "error": "saturated"})
                if group not in failed_groups:
                    failed_groups.add(group)
            if idx % 15 == 0:
                print(f"  {idx+1}/{len(patterns)} {p['name']} peak={peak:.1f} sat={sat}", flush=True)
    except Exception as exc:
        exit_code = 3
        manifest["errors"].append({"error": f"{type(exc).__name__}: {exc}"})
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        try:
            if slm is not None:
                slm.set_grayscale(0)
                slm.is_open = False
            if opened:
                manifest["slm_close_return"] = int(sdk.SLM_Ctrl_Close(args.slm_number))
                time.sleep(0.5)
        except Exception as exc:
            manifest["errors"].append({"close_error": repr(exc)})
        try:
            if cam is not None:
                cam.close()
        except Exception as exc:
            manifest["errors"].append({"cam_close_error": repr(exc)})
        try:
            lock.release()
            manifest["lock"]["released"] = True
        except Exception as exc:
            manifest["lock"]["released"] = False
            manifest["errors"].append({"release_error": repr(exc)})
        manifest["lock"]["lock_exists_after"] = lock.path.exists()
        manifest["lock"]["sentinel_after"] = sentinel.exists()
        manifest["lock"]["legacy_dot_device_lock_after"] = legacy.read_bytes().hex() if legacy.exists() else None
        manifest["exit_code"] = exit_code
        manifest["finished_utc"] = _utc()
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = []
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS.txt":
                lines.append(f"{_sha256_file(p)}  {p.relative_to(out).as_posix()}")
        (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"manifest written: {len(manifest['frames'])} frames, exit_code={exit_code}, lock_released={manifest['lock']['released']}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(
        "Archived acquisition only. The recorded defocus command used R40, the blur "
        "controls coincide, and odd radial orders are nonstandard. Use the offline analysis."
    )
