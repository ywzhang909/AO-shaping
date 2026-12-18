"""One panel per process: write it, read the frame, record it, release the bench.

Why this script exists
----------------------
The 2026-12-18 night run of ``bench_closed_loop_20261218.py`` sent four panels
(``black → flat → blaze → design``) inside one device session and switched the
exposure between them. Its ``ref_blaze`` frame then failed the frozen peak rule
(both directions off by ~69-76 columns, limit 60), so the capture could not be
trusted as a stable geometry. Rather than guess whether the exposure switch or
the panel switch moved the spot, this script removes the question:

* **one panel per session** — every run opens the SLM once, writes one panel,
  takes ``--frames`` frames at one exposure, and closes the device in
  ``finally``; there is nothing inside a session to drift;
* **one exposure** — ``--exposure-ms`` is a single value, read back and refused
  if it differs by more than 1e-6 ms; no per-frame exposure switching;
* **one record per panel** — ``panel_atomic/1`` JSON next to the ``.npy`` frame,
  written after the frame so a crash cannot leave a record without its data.

Geometry stability is then a **cross-session** statement: the same panel
recaptured after another session should land on the same peak. That comparison
is the experiment, and it is measured, not assumed.

Device discipline
-----------------
* Default ``--dry-run`` prints the plan (panel SHA, exposure, frames, command)
  and never imports an SLM/CCD driver or takes the bench lock.
* A real run needs ``--device`` **and** ``--device-released``; either alone is
  exit code 2 and no output directory is created.
* Real sequence: ``DeviceLock.default("bench")`` → ``wait_until_idle`` → hold
  the lock ``--post-acquire-delay-s`` (default 210 s SLM cooldown) →
  ``require_drive_board_entry`` → open SLM once → open camera once → frames →
  ``finally``: SLM gray 0 → SLM close → camera close → lock release →
  ``device_release.json``.

Panels
------
``--panel black``     all-zero panel (SLM is a plain mirror; the 0-order is what
                      the camera sees). A square that a real design leaves in the
                      zero order lands **here**, which is why this panel is the
                      control.
``--panel zerosquare`` a GS phase that concentrates the light into the pupil
                      centre and so subtracts most of the zero order. If the
                      diffracted (first-order) light is really modulated, this
                      frame must have far fewer bright pixels *inside* the pupil
                      than ``black``.
``--panel design``     the frozen FourierGSNet surrogate phase on the frozen
                      PhaseGAN geometry (``ml.phase_retrieval``); the record
                      carries ``design_is_surrogate = true``.
``--panel file --panel-npy <path.npy>`` any ``uint16`` 1920x1200 panel; the
                      script refuses a panel with non-zero gray outside the
                      frozen pupil.

Usage
-----
::

    .venv\\Scripts\\python.exe scripts/phase_retrieval/panel_atomic_capture_20261218.py --panel zerosquare
    .venv\\Scripts\\python.exe scripts/phase_retrieval/panel_atomic_capture_20261218.py --panel black \\
        --device --device-released --operator "user:..."
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts" / "phase_retrieval", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _panel_atomic import (
    PANEL_H,
    PANEL_W,
    radial_profile,
    record_panel,
    sha256_array,
    sha256_file,
    utc_now_stamp,
    write_json,
)

ISSUE = 270
SELF_PATH = Path(__file__).resolve()
EVIDENCE_ROOT = ROOT / "data" / "debug" / "yan2026_phase_retrieval"
DEFAULT_OUT = EVIDENCE_ROOT / "panel_atomic"

#: Frozen PhaseGAN / bench geometry (see ``bench_closed_loop_20261218.py`` §Geometry).
PUPIL_CY, PUPIL_CX = 712.5, 1050.0
PUPIL_RADIUS = 262.0
TWO_PI_GRAY = 1023

#: 2026-12-18: 0.05 ms is the only exposure verified non-saturating on this bench
#: (0.06 ms still holds, 0.08 ms saturates the zero order).
DEFAULT_EXPOSURE_MS = 0.05
DEFAULT_FRAMES = 3
DEFAULT_SETTLE_S = 0.6
DEFAULT_POST_ACQUIRE_DELAY_S = 210.0
DEFAULT_WAIT_UNTIL_IDLE_S = 900.0
SLM_WAVELENGTH_NM = 1064
FULL_SCALE = 4095

PANEL_KINDS = ("black", "flat", "zerosquare", "design", "file", "gssquare")
DESIGN_NOTE = {
    "black": "all-zero panel: the SLM is a flat mirror, the camera sees the zero order.",
    "flat": "pupil-limited constant gray (pi): clear aperture, zero order only.",
    "zerosquare": "GS phase whose far field is an on-axis square superposed on the zero order.",
    "design": "frozen FourierGSNet surrogate phase (ml.phase_retrieval); NOT a fitted shaping design.",
    "file": "operator-supplied uint16 panel; see extra.npy_path.",
    "gssquare": (
        "GS square phase plus a π constant over the pupil: if the delay law is "
        "right the zero order moves S/2 = 3870 camera px, off the sensor, so a "
        "disappearing spot is the expected structure. Pupil geometry is the "
        "frozen (disputed) one; no uniformity claim."
    ),
}


def _relative_or_abs(path: Path) -> str:
    """Repo-relative POSIX text when the path is under the repo, else absolute."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


class CaptureHardStop(RuntimeError):
    """A condition that must stop the capture instead of recording bad data."""


def pupil_mask_full() -> np.ndarray:
    """1920x1200 boolean pupil mask on the frozen bench geometry."""
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    return np.hypot(xx - PUPIL_CX, yy - PUPIL_CY) <= PUPIL_RADIUS


def _model_panel() -> tuple[np.ndarray, dict[str, Any]]:
    from ml.gsnet.dataset import make_source_intensity, make_target
    from ml.phase_retrieval.registry import (
        build_effective_adapter,
        effective_algorithms,
        sim_verdict,
    )

    algo = "fourier_gsnet"
    if algo not in effective_algorithms():
        raise CaptureHardStop(
            f"{algo!r} is not in the frozen effective set; refusing to send it to the SLM"
        )
    target = make_target("square", size=80, grid=256).astype(np.float32)
    source = make_source_intensity(256, "gaussian").astype(np.float32)
    adapter, info = build_effective_adapter(algo, device="cpu", require_weights=True)
    result = adapter.design_phase(target, source_intensity=source)
    from ml.phase_retrieval.base import (
        SLMPanelConfig,
        phase_to_slm_grayscale,
        phase_to_slm_panel,
    )

    cfg = SLMPanelConfig(
        height=PANEL_H,
        width=PANEL_W,
        pupil_center_y=PUPIL_CY,
        pupil_center_x=PUPIL_CX,
        pupil_radius=PUPIL_RADIUS,
        two_pi_grayscale=TWO_PI_GRAY,
    )
    gray = phase_to_slm_grayscale(phase_to_slm_panel(result.phase, cfg), TWO_PI_GRAY)
    meta = {
        "algorithm": algo,
        "adapter_info": info,
        "gate": sim_verdict(algo).to_dict(),
        "design_is_surrogate": True,
        "phase_sha256": sha256_array(result.phase),
    }
    return np.asarray(gray, dtype=np.uint16), meta


def gs_zerosquare_panel(
    *, grid: int = 1024, side_px: float = 120.0, n_iters: int = 300, seed: int = 7
) -> tuple[np.ndarray, dict[str, Any]]:
    """GS phase: on-axis ``side_px`` square superposed on the zero order.

    The aperture is an inscribed square (side ``2r/√2``) of the frozen pupil so
    the resulting phase can be cut out of it and nothing is left unmodulated.
    """
    rng = np.random.default_rng(seed)
    r_max = PUPIL_RADIUS
    half_a = r_max / np.sqrt(2.0)
    y, x = np.mgrid[0:grid, 0:grid].astype(np.float64)
    cy = cx = (grid - 1) / 2.0
    pitch = (2.0 * half_a) / grid
    aperture = np.hypot(x - cx, y - cy) * pitch <= r_max + 0.5
    side_px = float(side_px)
    target = (
        (np.abs(x - cx) <= side_px / pitch / 2.0)
        & (np.abs(y - cy) <= side_px / pitch / 2.0)
    ).astype(np.float64)
    target *= aperture
    if target.sum() == 0:
        raise ValueError("empty target: side_px is smaller than one grid cell")
    # Superpose the square on the zero order: the target field is the square
    # plus a uniform in-phase term whose amplitude equals the square's.
    target = target * target.sum() + target.sum()
    amp_target = np.sqrt(target / target.max())
    amp_source = aperture.astype(np.float64)
    phase = rng.uniform(-np.pi, np.pi, (grid, grid))
    past = np.zeros_like(phase)
    for it in range(n_iters):
        field = amp_source * np.exp(1j * phase)
        ff = np.fft.fftshift(np.fft.fft2(field))
        ff = amp_target * np.exp(1j * np.angle(ff))
        near = np.fft.ifft2(np.fft.ifftshift(ff))
        new = np.angle(near)
        new = np.where(aperture, new, 0.0)
        # Error reducing / HIO blend keeps a weak seed alive on the zero order.
        phase = (
            new
            if it < n_iters // 2
            else np.angle(np.exp(1j * (new + 0.6 * (past - new))))
        )
        past = new
    return phase.astype(np.float32), {
        "grid": grid,
        "side_px": side_px,
        "n_iters": n_iters,
        "seed": seed,
        "aperture": "frozen pupil inscribed square",
        "target": "square superposed on the zero order",
        "design_is_surrogate": False,
        "phase_min": float(phase.min()),
        "phase_max": float(phase.max()),
    }


def panel_for(kind: str, npy_path: Path | None) -> tuple[np.ndarray, dict[str, Any]]:
    """Return ``(panel_uint16, meta)`` for a panel kind, checked against geometry."""
    mask = pupil_mask_full()
    meta: dict[str, Any] = {"kind": kind}
    if kind == "black":
        panel = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    elif kind == "flat":
        panel = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
        panel[mask] = TWO_PI_GRAY // 2
    elif kind == "design":
        panel, extra = _model_panel()
        meta.update(extra)
    elif kind in ("zerosquare", "gssquare"):
        if kind == "zerosquare":
            phase, extra = gs_zerosquare_panel()
        else:
            from gs_square_hypothesis_20261218 import gs_square_panel

            phase, extra = gs_square_panel()
        from ml.phase_retrieval.base import (
            SLMPanelConfig,
            phase_to_slm_grayscale,
            phase_to_slm_panel,
        )

        cfg = SLMPanelConfig(
            height=PANEL_H,
            width=PANEL_W,
            pupil_center_y=PUPIL_CY,
            pupil_center_x=PUPIL_CX,
            pupil_radius=PUPIL_RADIUS,
            two_pi_grayscale=TWO_PI_GRAY,
        )
        panel = np.asarray(
            phase_to_slm_grayscale(phase_to_slm_panel(phase, cfg), TWO_PI_GRAY),
            dtype=np.uint16,
        )
        meta.update(extra)
        meta["phase_sha256"] = sha256_array(phase)
    elif kind == "file":
        if npy_path is None:
            raise CaptureHardStop("--panel file requires --panel-npy")
        if not npy_path.is_file():
            raise CaptureHardStop(f"panel file not found: {npy_path}")
        arr = np.load(npy_path)
        if arr.shape != (PANEL_H, PANEL_W):
            raise CaptureHardStop(
                f"panel shape {arr.shape} != frozen {(PANEL_H, PANEL_W)}"
            )
        if arr.min() < 0 or arr.max() > FULL_SCALE:
            raise CaptureHardStop(f"panel gray range {arr.min()}..{arr.max()} invalid")
        panel = np.asarray(arr, dtype=np.uint16)
        meta["npy_path"] = str(npy_path)
        meta["npy_sha256"] = sha256_file(npy_path)
    else:  # pragma: no cover - argparse restricts choices
        raise CaptureHardStop(f"unknown panel kind {kind!r}")
    outside = int(np.count_nonzero((panel != 0) & ~mask))
    if outside:
        raise CaptureHardStop(
            f"panel {kind!r} has {outside} non-zero gray outside the frozen pupil; "
            "the light there would stay in the zero order, so the panel is refused"
        )
    return panel, meta


def _session_payload(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    return {
        "id": out_dir.name,
        "slm_serial": None,
        "camera_id": int(args.cam_id),
        "cam_type": args.cam_type,
        "exposure_ms": float(args.exposure_ms),
        "frames": int(args.frames),
        "settle_s": float(args.settle_s),
        "post_acquire_delay_s": float(args.post_acquire_delay_s),
        "operator": args.operator,
        "started_at_utc": utc_now_stamp(),
    }


def _open_slm(slm_number: int):
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec

    slm = Santec(slm_number=int(slm_number), wavelength=SLM_WAVELENGTH_NM, video_mode=0)
    slm.open()
    try:
        require_drive_board_entry(slm)
    except Exception:
        slm.close()
        raise
    return slm


def _open_camera(cam_type: str, cam_id: int, exposure_ms: float):
    from ao_shaping.drivers.ccd.common import create_camera

    cam = create_camera(
        cam_type, int(cam_id), exposure_time_ms=float(exposure_ms), bit_depth=12
    )
    cam.open()
    try:
        if hasattr(cam, "reset_exposure_time"):
            cam.reset_exposure_time(float(exposure_ms))
        elif hasattr(cam, "set_exposure_time"):
            cam.set_exposure_time(float(exposure_ms))
        else:
            raise CaptureHardStop("相机不支持设置曝光")
        effective = float(cam.get_exposure_time_ms())
        if abs(effective - float(exposure_ms)) > 1e-6:
            raise CaptureHardStop(
                f"曝光读回不符：请求 {exposure_ms} ms，实际 {effective} ms"
            )
    except Exception:
        cam.close()
        raise
    return cam


def _grab(cam) -> np.ndarray:
    """One raw 16-bit frame from the camera.

    The Daheng wrapper exposes ``get_numpy_image`` rather than ``grab``; a
    non-uint16 frame is refused because scaling would silently change the counts
    the saturation check is made against.
    """
    if hasattr(cam, "get_numpy_image"):
        frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False)).copy()
        if frame.dtype != np.dtype("uint16"):
            raise CaptureHardStop(f"要求 uint16 原始帧，实际 {frame.dtype}")
        return frame
    if hasattr(cam, "grab"):
        frame = cam.grab()
        if isinstance(frame, tuple):
            frame = frame[0]
        frame = np.asarray(frame)
        if frame.ndim != 2:
            raise CaptureHardStop(f"camera returned a {frame.ndim}-D frame")
        return frame
    raise CaptureHardStop(
        f"camera type {type(cam).__name__} exposes neither get_numpy_image nor grab"
    )


def _send(slm, panel: np.ndarray) -> None:
    slm.display_data(panel.astype(np.uint16))


def _frame_stats(frame: np.ndarray) -> dict[str, Any]:
    """Counts a frame at 12-bit full scale, whatever the sensor's own range.

    The Daheng full frame is 2592x1944 at 12 bit, so 4095 is saturation. A frame
    whose peak sits far above that has been rescaled on the way out and is
    refused by the caller's saturation rule.
    """
    return {
        "min": int(frame.min()),
        "max": int(frame.max()),
        "mean": float(frame.mean()),
        "saturated_px": int(np.count_nonzero(frame >= FULL_SCALE)),
        "peak_yx": [
            int(v) for v in np.unravel_index(int(np.argmax(frame)), frame.shape)
        ],
    }


def run_device(args: argparse.Namespace, out_dir: Path) -> int:
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    panel, meta = panel_for(args.panel, args.panel_npy)
    session = _session_payload(args, out_dir)
    config = {
        "issue": ISSUE,
        "schema": "panel_atomic_session/1",
        "script": str(SELF_PATH.relative_to(ROOT)).replace("\\", "/"),
        "script_sha256": sha256_file(SELF_PATH),
        "panel_kind": args.panel,
        "panel_meta": meta,
        "panel_sha256": sha256_array(panel),
        "geometry": {
            "panel_shape": [PANEL_H, PANEL_W],
            "pupil_center_x": PUPIL_CX,
            "pupil_center_y": PUPIL_CY,
            "pupil_radius": PUPIL_RADIUS,
            "two_pi_grayscale": TWO_PI_GRAY,
            "note": (
                "frozen bench geometry as used by bench_closed_loop_20261218; "
                "pupil centre/radius are being re-measured (issue #267), so a "
                "panel that fills the pupil edge is a probe of them, not proof."
            ),
        },
        "exposure_ms": float(args.exposure_ms),
        "frames": int(args.frames),
        "window": int(args.window),
        "session": session,
    }
    write_json(out_dir / "config.json", config)

    lock = slm = cam = None
    release: dict[str, Any] = {"errors": [], "captured": False}
    try:
        lock = DeviceLock.default("bench")
        if not lock.acquire(timeout=float(args.lock_timeout)):
            raise CaptureHardStop(f"权威锁获取失败: {lock.holder()}")
        logger.info("已取得 bench 锁 %s", lock.path)
        verdict = wait_until_idle(float(args.wait_until_idle), lock=lock)
        if not getattr(verdict, "ok", True):
            raise CaptureHardStop(f"设备未空闲: {verdict}")
        logger.info("持锁等待 %.1fs（SLM 开关冷却）", float(args.post_acquire_delay_s))
        time.sleep(float(args.post_acquire_delay_s))

        slm = _open_slm(int(args.slm_number))
        serial = getattr(slm, "serial_number", None)
        session["slm_serial"] = None if serial is None else str(serial)
        cam = _open_camera(args.cam_type, int(args.cam_id), float(args.exposure_ms))
        _send(slm, panel)
        time.sleep(float(args.settle_s))

        frames = []
        for repeat in range(int(args.frames)):
            frame = _grab(cam)
            stats = _frame_stats(frame)
            if stats["saturated_px"] > 0:
                raise CaptureHardStop(
                    f"frame#{repeat}: 饱和像素 {stats['saturated_px']}，拒收"
                )
            frames.append(frame)
            logger.info("frame#%d peak=%s", repeat, stats["peak_yx"])
        stack = np.stack(frames).astype(np.float64)
        median = np.median(stack, axis=0)

        label = f"{args.panel}_run_{out_dir.name}"
        rec = record_panel(
            out_dir,
            label="frame_median",
            panel=panel,
            panel_kind=args.panel,
            design_note=DESIGN_NOTE[args.panel],
            exposure_ms=float(args.exposure_ms),
            frame=np.round(median).astype(np.uint16),
            pupil_mask_full=pupil_mask_full(),
            session=session,
            extra={**meta, "frames_averaged": int(args.frames)},
        )
        rec["frame_stats"] = [_frame_stats(f) for f in frames]
        rec["radial_profile"] = radial_profile(
            median, None, (float(rec["peak_yx"][0]), float(rec["peak_yx"][1]))
        )
        # A spot that wanders between frames is not one panel's answer, so the
        # per-frame peak spread is recorded next to the median frame.
        peaks = np.array([st["peak_yx"] for st in rec["frame_stats"]], dtype=float)
        rec["peak_spread_px"] = {
            "dy": float(peaks[:, 0].max() - peaks[:, 0].min()),
            "dx": float(peaks[:, 1].max() - peaks[:, 1].min()),
        }
        write_json(out_dir / "frame_median.json", rec)

        release["captured"] = True
        release["panel_sha256"] = rec["panel_sha256"]
        release["label"] = label
        return 0
    except CaptureHardStop as exc:
        release["errors"].append(f"{type(exc).__name__}: {exc}")
        logger.error("hard stop: {}", exc)
        return 1
    finally:
        if slm is not None:
            try:
                _send(slm, np.zeros((PANEL_H, PANEL_W), dtype=np.uint16))
                release["slm_zeroed"] = True
            except Exception as exc:  # pragma: no cover - device teardown
                release["errors"].append(f"slm zero: {type(exc).__name__}: {exc}")
            try:
                slm.close()
                release["slm_closed"] = True
            except Exception as exc:  # pragma: no cover
                release["errors"].append(f"slm close: {type(exc).__name__}: {exc}")
        if cam is not None:
            try:
                cam.close()
                release["camera_closed"] = True
            except Exception as exc:  # pragma: no cover
                release["errors"].append(f"camera close: {type(exc).__name__}: {exc}")
        if lock is not None:
            try:
                lock.release()
                release["lock_released"] = True
            except Exception as exc:  # pragma: no cover
                release["errors"].append(f"lock release: {type(exc).__name__}: {exc}")
        write_json(out_dir / "device_release.json", release)


def run_dry(args: argparse.Namespace, out_dir: Path) -> int:
    panel, meta = panel_for(args.panel, args.panel_npy)
    mask = pupil_mask_full()
    plan = {
        "mode": "dry-run",
        "issue": ISSUE,
        "out_dir": _relative_or_abs(out_dir),
        "panel_kind": args.panel,
        "panel_meta": meta,
        "panel_sha256": sha256_array(panel),
        "panel_gray_min": int(panel.min()),
        "panel_gray_max": int(panel.max()),
        "pupil_px": int(mask.sum()),
        "exposure_ms": float(args.exposure_ms),
        "frames": int(args.frames),
        "window": int(args.window),
        "exposure_note": (
            "0.05 ms is the exposure verified non-saturating on this bench "
            "(0.06 ms holds, 0.08 ms saturates the zero order)"
        ),
        "device_command": (
            ".venv\\Scripts\\python.exe scripts/phase_retrieval/panel_atomic_capture_20261218.py "
            f'--panel {args.panel} --device --device-released --operator "<operator>" '
            f"--out-root {_relative_or_abs(out_dir)}"
        ),
    }
    if not args.no_write:
        write_json(out_dir / "dry_run.json", plan)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--panel", choices=PANEL_KINDS, default="black")
    p.add_argument("--panel-npy", type=Path, default=None)
    p.add_argument(
        "--device", action="store_true", help="open SLM/CCD (needs --device-released)"
    )
    p.add_argument(
        "--device-released",
        action="store_true",
        help="operator confirms the bench is released",
    )
    p.add_argument("--operator", default="unset")
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--exposure-ms", type=float, default=DEFAULT_EXPOSURE_MS)
    p.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
    p.add_argument(
        "--post-acquire-delay-s", type=float, default=DEFAULT_POST_ACQUIRE_DELAY_S
    )
    p.add_argument("--wait-until-idle", type=float, default=DEFAULT_WAIT_UNTIL_IDLE_S)
    p.add_argument("--lock-timeout", type=float, default=1200.0)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument(
        "--no-write", action="store_true", help="dry-run: print the plan, write nothing"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.device and not args.device_released:
        print(
            "拒绝: --device 必须与 --device-released 同时给出（用户显式放行）",
            file=sys.stderr,
        )
        return 2
    if args.device_released and not args.device:
        print("拒绝: --device-released 只在 --device 时有意义", file=sys.stderr)
        return 2
    stamp = utc_now_stamp()
    out_dir = (args.out_root / f"{stamp}_{args.panel}").resolve()
    if args.device and out_dir.exists() and any(out_dir.iterdir()):
        print(f"拒绝: 输出目录非空 {out_dir}", file=sys.stderr)
        return 2
    if not args.device:
        return run_dry(args, out_dir)
    if not (args.exposure_ms > 0):
        print("拒绝: --exposure-ms 必须为正", file=sys.stderr)
        return 2
    return run_device(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
