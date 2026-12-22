"""Issue #270 bench capture: known phases for real-environment recovery validation.

Why this script exists
----------------------
The only algorithm admitted by the frozen simulation gate is ``fourier_gsnet``,
certified on **source-unknown Fourier phase recovery** (far-field intensity ->
pupil-plane phase), not on beam shaping. Its ``design_phase`` output is a
recovery-network surrogate: it was already captured on the bench in 2026-12-18
and produced no target structure (target Pearson about -0.006, indistinguishable
from the black reference). Repeating that capture would not be evidence.

This script instead captures the pair needed to test the certified capability:
a deterministic known phase on the SLM and the resulting far-field intensity on
the CCD. ``bench_recover_analysis_20261220.py`` then feeds the measured far field
to the frozen model and compares the recovered phase with the known phase, with
a same-recipe simulated control to separate a sampling mismatch from an optics
mismatch.

Hard scope limits
-----------------
* This script does **not** claim beam-shaping quality. MAE/SSIM/FRCM from the
  simulation gate are recovery diagnostics, not shaping metrics.
* It does not open any device unless ``--device`` **and** ``--device-released``
  are both given. ``--dry-run`` only writes a plan.
* Frozen geometry is recorded, not re-fitted. The unresolved R=262 vs R about
  235 pupil conflict stays open; nothing here overrides a frozen gate.
* One SLM/camera session, one panel per block, A-B-B-A ordering, raw uint16
  frames, per-frame exposure read-back and saturation hard stop.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase_retrieval.frozen_probe_phases import (
    MODEL_GRID,
    PROBE_ORDER,
    known_phases,
    probe_manifest,
    sha256_array,
)

ISSUE = 270
ALGORITHM = "fourier_gsnet"
SELF_PATH = Path(__file__).resolve()

PANEL_H = 1200
PANEL_W = 1920
PUPIL_CY = 712.5
PUPIL_CX = 1050.0
PUPIL_RADIUS = 262.0
TWO_PI_GRAY = 1023
SLM_WAVELENGTH_NM = 1064
FULL_SCALE = 4095

# Capture recipe, frozen before the device session.
CROP_SIDE = 1944
REFERENCE_PANELS = ("black", "half")
SEQUENCE: tuple[tuple[str, str, int], ...] = (
    ("black", "reference", 3),
    ("half", "reference", 1),
    ("zern", "probe", 3),
    ("rand_lp", "probe", 3),
    ("rand_hp", "probe", 3),
    ("zern", "probe", 3),
    ("half", "reference", 1),
    ("black", "reference", 3),
)


class CaptureHardStop(RuntimeError):
    """Frozen stop rule: save the record, release devices, never retry in-place."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _panel_config() -> Any:
    from ml.phase_retrieval.base import SLMPanelConfig

    return SLMPanelConfig(
        height=PANEL_H,
        width=PANEL_W,
        pupil_center_y=PUPIL_CY,
        pupil_center_x=PUPIL_CX,
        pupil_radius=PUPIL_RADIUS,
        two_pi_grayscale=TWO_PI_GRAY,
    )


def _pupil_inside() -> np.ndarray:
    from ml.phase_retrieval.base import pupil_mask

    return pupil_mask(_panel_config())


def _gray_from_phase(phase: np.ndarray) -> np.ndarray:
    from ml.phase_retrieval.base import phase_to_slm_grayscale, phase_to_slm_panel

    panel = phase_to_slm_panel(np.asarray(phase, dtype=np.float32), _panel_config())
    return phase_to_slm_grayscale(panel, max_grayscale=TWO_PI_GRAY)


def build_panels() -> dict[str, np.ndarray]:
    """All frozen panels as uint16 grayscale, keyed by capture label."""
    panels: dict[str, np.ndarray] = {}
    panels["black"] = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    half = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    half[_pupil_inside()] = np.uint16(TWO_PI_GRAY // 2)
    panels["half"] = half
    for name, phase in known_phases().items():
        panels[name] = _gray_from_phase(phase)
    return panels


def planned_sequence(frames_per_probe: int = 3) -> list[dict[str, Any]]:
    """Frozen A-B-B-A capture order; ``frames_per_probe`` applies to probes only."""
    plan: list[dict[str, Any]] = []
    for label, kind, repeats in SEQUENCE:
        count = int(frames_per_probe) if kind == "probe" else int(repeats)
        plan.append({"label": label, "kind": kind, "frames": count})
    return plan


def _config_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "issue": ISSUE,
        "purpose": "frozen effective model: bench recovery with known phases",
        "created_at_utc": _utc_now(),
        "script": SELF_PATH.relative_to(ROOT).as_posix(),
        "script_sha256": _sha256_file(SELF_PATH),
        "algorithm": ALGORITHM,
        "model_grid": MODEL_GRID,
        "operator": args.operator,
        "exposure_ms": float(args.exposure_ms),
        "flat_exposure_ms": float(args.flat_exposure_ms),
        "settle_s": float(args.settle_s),
        "frames_per_probe": int(args.frames_per_probe),
        "max_peak_drift_px": float(args.max_peak_drift_px),
        "crop_side": CROP_SIDE,
        "slm": {
            "number": int(args.slm_number),
            "wavelength_nm": SLM_WAVELENGTH_NM,
            "video_mode": 0,
            "panel_h": PANEL_H,
            "panel_w": PANEL_W,
            "pupil_center_y": PUPIL_CY,
            "pupil_center_x": PUPIL_CX,
            "pupil_radius": PUPIL_RADIUS,
            "two_pi_grayscale": TWO_PI_GRAY,
        },
        "camera": {
            "type": args.cam_type,
            "id": int(args.cam_id),
            "bit_depth": 12,
            "full_scale": FULL_SCALE,
            "physical_roi": False,
        },
        "probes": probe_manifest(),
        "panels": {
            name: {
                "sha256": sha256_array(panel),
                "nonzero_px": int(np.count_nonzero(panel)),
                "max_gray": int(panel.max()),
            }
            for name, panel in build_panels().items()
        },
        "sequence": planned_sequence(int(args.frames_per_probe)),
        "open_items": [
            "pupil geometry R=262 vs measured about 235 remains unresolved",
            "device session requires user release and frozen prereg",
        ],
    }


def _frame_stats(frame: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(frame)
    peak_idx = int(np.argmax(arr))
    py, px = np.unravel_index(peak_idx, arr.shape)
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "dtype": str(arr.dtype),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": float(arr.mean()),
        "sum": float(arr.sum()),
        "saturated_px": int(np.count_nonzero(arr.reshape(-1) >= FULL_SCALE)),
        "peak_xy": [int(px), int(py)],
        "sha256": sha256_array(arr),
    }


def _open_slm(slm_number: int) -> Any:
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


def _open_camera(cam_type: str, cam_id: int, exposure_ms: float) -> Any:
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


def _set_exposure(cam: Any, ms: float) -> float:
    if hasattr(cam, "reset_exposure_time"):
        cam.reset_exposure_time(float(ms))
    elif hasattr(cam, "set_exposure_time"):
        cam.set_exposure_time(float(ms))
    else:
        raise CaptureHardStop("相机不支持设置曝光")
    return float(cam.get_exposure_time_ms())


def _read_frame(cam: Any) -> np.ndarray:
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False)).copy()
    if frame.dtype != np.dtype("uint16"):
        raise CaptureHardStop(f"要求 uint16 原始帧，实际 {frame.dtype}")
    return frame


def _display(cam: Any, slm: Any, panel: np.ndarray, settle_s: float) -> np.ndarray:
    slm.display_data(np.ascontiguousarray(panel))
    time.sleep(float(settle_s))
    return _read_frame(cam)


def _release_all(slm: Any, cam: Any, lock: Any) -> dict[str, Any]:
    status: dict[str, Any] = {
        "slm_closed": False,
        "camera_closed": False,
        "lock_released": False,
        "errors": [],
    }
    try:
        if slm is not None:
            slm.display_data(np.zeros((PANEL_H, PANEL_W), dtype=np.uint16))
            slm.close()
            status["slm_closed"] = True
    except Exception as exc:  # pragma: no cover - device path
        status["errors"].append(f"slm: {exc}")
    try:
        if cam is not None:
            cam.close()
            status["camera_closed"] = True
    except Exception as exc:  # pragma: no cover - device path
        status["errors"].append(f"camera: {exc}")
    try:
        if lock is not None:
            lock.release()
            status["lock_released"] = True
    except Exception as exc:  # pragma: no cover - device path
        status["errors"].append(f"lock: {exc}")
    return status


def _next_command(args: argparse.Namespace) -> str:
    return (
        f"{sys.executable} scripts/phase_retrieval/bench_recover_analysis_20261220.py "
        f"--capture-dir {args.out_dir}"
    )


def run_dry_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"输出目录非空，拒绝覆盖：{out_dir}", file=sys.stderr)
        return 2
    plan = {
        "mode": "dry_run",
        "issue": ISSUE,
        "created_at_utc": _utc_now(),
        "script": SELF_PATH.relative_to(ROOT).as_posix(),
        "algorithm": ALGORITHM,
        "device": False,
        "config": _config_payload(args),
        "out_dir": out_dir.as_posix(),
        "next_command": _next_command(args),
    }
    _write_json(out_dir / "dry_run.json", plan)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def run_device(args: argparse.Namespace) -> int:
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"输出目录非空，拒绝覆盖：{out_dir}", file=sys.stderr)
        return 2

    config = _config_payload(args)
    panels = build_panels()
    panel_dir = out_dir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    for name, panel in panels.items():
        np.save(panel_dir / f"{name}.npy", panel, allow_pickle=False)
    _write_json(out_dir / "config.json", config)

    lock: Any = None
    slm: Any = None
    cam: Any = None
    frames: list[dict[str, Any]] = []
    failure: str | None = None
    started = time.monotonic()
    try:
        lock = DeviceLock.default("bench")
        if not lock.acquire(timeout=float(args.lock_timeout)):
            raise CaptureHardStop(f"权威锁获取失败: {lock.holder()}")
        verdict = wait_until_idle(float(args.wait_until_idle), lock=lock)
        if not getattr(verdict, "ok", True):
            raise CaptureHardStop(f"设备未空闲: {verdict}")
        time.sleep(float(args.post_acquire_delay_s))
        slm = _open_slm(int(args.slm_number))
        cam = _open_camera(args.cam_type, int(args.cam_id), float(args.exposure_ms))

        for item in planned_sequence(int(args.frames_per_probe)):
            label = str(item["label"])
            exposure = float(
                args.flat_exposure_ms
                if item["kind"] == "reference"
                else args.exposure_ms
            )
            effective = _set_exposure(cam, exposure)
            if abs(effective - exposure) > 1e-6:
                raise CaptureHardStop(f"{label}: 曝光读回 {effective} != {exposure}")
            for repeat in range(int(item["frames"])):
                frame = _display(cam, slm, panels[label], float(args.settle_s))
                stats = _frame_stats(frame)
                if stats["saturated_px"] > 0:
                    raise CaptureHardStop(
                        f"{label}#{repeat}: 饱和像素 {stats['saturated_px']}，拒收该帧"
                    )
                # A-B-B-A repeats restart the local counter; use a global index.
                path = out_dir / f"{len(frames):03d}_{label}_{repeat:03d}.npy"
                with path.open("xb") as stream:
                    np.save(stream, frame, allow_pickle=False)
                frames.append(
                    {
                        "label": label,
                        "kind": item["kind"],
                        "repeat": repeat,
                        "path": path.relative_to(ROOT).as_posix(),
                        "file_sha256": _sha256_file(path),
                        "exposure_ms": exposure,
                        **stats,
                    }
                )
        black_peaks = [
            entry["peak_xy"] for entry in frames if entry["label"] == "black"
        ]
        if len(black_peaks) >= 2:
            first_x, first_y = black_peaks[0]
            last_x, last_y = black_peaks[-1]
            drift = float(np.hypot(last_x - first_x, last_y - first_y))
            if drift > float(args.max_peak_drift_px):
                raise CaptureHardStop(
                    f"black 首尾峰位漂移 {drift:.1f} px > {args.max_peak_drift_px}"
                )
    except Exception as exc:
        failure = str(exc)
    finally:
        status = _release_all(slm, cam, lock)
        status.update(
            {
                "released_at_utc": _utc_now(),
                "release_sequence": "SLM gray0 -> SLM close -> camera close -> bench.lock release",
                "capture_complete": failure is None,
                "errors": ([] if failure is None else [failure]) + status["errors"],
            }
        )
        _write_json(out_dir / "device_release.json", status)
        manifest = {
            "issue": ISSUE,
            "algorithm": ALGORITHM,
            "captured_at_utc": _utc_now(),
            "elapsed_s": float(time.monotonic() - started),
            "config_sha256": _sha256_file(out_dir / "config.json"),
            "frames": frames,
            "failure": failure,
            "next_command": _next_command(args),
        }
        _write_json(out_dir / "capture_manifest.json", manifest)
    if failure is not None:
        print(f"采集硬停：{failure}", file=sys.stderr)
        return 1
    print(json.dumps({"frames": len(frames), "out_dir": out_dir.as_posix()}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Issue #270 bench capture of known phases for frozen-model recovery validation"
    )
    parser.add_argument("--dry-run", action="store_true", help="print plan and exit (no device)")
    parser.add_argument("--device", action="store_true", help="actually open SLM and camera")
    parser.add_argument(
        "--device-released",
        action="store_true",
        help="operator statement that the bench is released (required with --device)",
    )
    parser.add_argument("--operator", default=None, help="who released the bench")
    parser.add_argument("--out-dir", required=True, help="fresh output directory under data/debug")
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--cam-type", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--exposure-ms", type=float, default=0.04)
    parser.add_argument("--flat-exposure-ms", type=float, default=0.04)
    parser.add_argument("--settle-s", type=float, default=0.35)
    parser.add_argument("--frames-per-probe", type=int, default=3)
    parser.add_argument("--max-peak-drift-px", type=float, default=60.0)
    parser.add_argument("--lock-timeout", type=float, default=30.0)
    parser.add_argument("--wait-until-idle", type=float, default=120.0)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.device and not args.device_released:
        print("需要 --device-released 才能打开设备", file=sys.stderr)
        return 2
    if args.frames_per_probe < 1:
        print("--frames-per-probe 必须 >= 1", file=sys.stderr)
        return 2
    if args.dry_run:
        return run_dry_run(args)
    if args.device:
        return run_device(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
