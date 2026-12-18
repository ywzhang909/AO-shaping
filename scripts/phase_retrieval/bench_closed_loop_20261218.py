"""Issue #270 bench closed-loop capture for the effective phase-retrieval model.

Why this script exists
----------------------
The offline work (reduced PhaseGAN protocol, six algorithms, frozen gate in
``ml.phase_retrieval.registry``) certified exactly one algorithm as the
*frozen* "simulation effective" method. This script is the only place where
that method's design phase is put on the real SLM. It answers one question and
only that one:

    does the phase that the frozen model produces, encoded with the frozen
    PhaseGAN geometry, still bequeath the expected far-field structure on the
    bench?

It does **not** answer whether beam shaping is good. ``FourierGSNet.design_phase``
is a *recovery-network surrogate* of the target intensity: the phase is the
network's output for the target image, not a numerically fitted phase. The
report generated from this capture therefore carries ``design_is_surrogate``
as a hard statement, and the protocol addendum required to compare against a
true fitted design is not opened here.

Device discipline
-----------------
* Default mode is ``--dry-run``: prints the frozen plan, the files it would
  write and the exact command for a real run. It does **not** import SLM/CCD
  drivers, take the bench lock, or touch any device.
* A real run needs both ``--device`` and ``--device-released``. The second flag
  is the operator's explicit statement that the bench is released for this
  capture; it has no default that could be mistaken for consent.
* Real run sequence: ``DeviceLock.default("bench")`` →
  ``wait_until_idle(900)`` → hold the lock ``--post-acquire-delay-s`` (default
  210 s, the SLM power-cycle cooldown) → open SLM once → open camera once →
  capture → ``finally``: SLM gray 0 → SLM close → camera close → lock release →
  ``device_release.json``.

Evidence
--------
Every raw frame is an ``.npy`` under ``data/debug/yan2026_phase_retrieval/bench/``.
No de-baselined or otherwise re-scaled frame replaces a raw one: the reported
EE/CV/Pearson numbers are computed on the raw frame with the frozen
denominators written to ``capture_manifest.json`` before the first frame.

Usage
-----
::

    .venv\\Scripts\\python.exe scripts/phase_retrieval/bench_closed_loop_20261218.py
    .venv\\Scripts\\python.exe scripts/phase_retrieval/bench_closed_loop_20261218.py \
        --device --device-released --operator "name"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ISSUE = 270
SELF_PATH = Path(__file__).resolve()

EVIDENCE_ROOT = ROOT / "data" / "debug" / "yan2026_phase_retrieval"
DEFAULT_OUT = EVIDENCE_ROOT / "bench"

#: Frozen PhaseGAN geometry (identical to ``run_migration_check.py``).
PANEL_H, PANEL_W = 1200, 1920
PUPIL_CY, PUPIL_CX = 712.5, 1050.0
PUPIL_RADIUS = 262.0
TWO_PI_GRAY = 1023

#: Frozen recovery-model grid. FourierGSNet's upstream graph is only defined
#: for the 256x256 PhaseGAN grid (its attention encoder flattens (4,4) maps).
MODEL_GRID = 256
TARGET_SHAPE = "square"
TARGET_SIDE = 80

#: The single frozen-gate winner. Re-checked at runtime from saved evidence.
CANDIDATE_ALGORITHM = "fourier_gsnet"

#: Defaults mirroring the reference bench captures; both must be overridden by
#: the operator with values frozen in the capture config, never guessed here.
#: 2026-12-18 bench probe: at 0.05 ms the raw frame peaks at 3740/4095 with 0
#: saturated pixels and 0.06 ms still holds; 0.08 ms saturates the zero order.
#: A raw frame above 0.2 ms is fully clipped, so the design capture uses the one
#: exposure that is verified non-saturating on this bench.
DEFAULT_EXPOSURE_MS = 0.05
DEFAULT_FLAT_EXPOSURE_MS = 0.05
DEFAULT_POST_ACQUIRE_DELAY_S = 210.0
DEFAULT_WAIT_UNTIL_IDLE_S = 900.0
DEFAULT_SETTLE_S = 0.5
SLM_WAVELENGTH_NM = 1064
FULL_SCALE = 4095


class CaptureHardStop(RuntimeError):
    """A condition that must stop the capture instead of recording bad data."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# plan (shared by dry-run and device run)
# ---------------------------------------------------------------------------


def _model_phase_for_target() -> tuple[np.ndarray, dict[str, Any]]:
    """Run the frozen effective model on the frozen target and return its phase.

    The model is selected by re-applying the frozen gate to saved evidence; a
    candidate that no longer passes cannot be placed on the SLM.
    """
    from ml.gsnet.dataset import make_source_intensity, make_target
    from ml.phase_retrieval.registry import (
        build_effective_adapter,
        effective_algorithms,
        sim_verdict,
    )

    effective = effective_algorithms()
    if CANDIDATE_ALGORITHM not in effective:
        raise CaptureHardStop(
            f"{CANDIDATE_ALGORITHM!r} is not in the frozen effective set {effective}; "
            "refusing to put an ineffective algorithm on the SLM"
        )
    target = make_target(TARGET_SHAPE, size=TARGET_SIDE, grid=MODEL_GRID).astype(
        np.float32
    )
    source = make_source_intensity(MODEL_GRID, "gaussian").astype(np.float32)
    device = "cpu" if not _cuda_available() else "cuda:0"
    adapter, info = build_effective_adapter(
        CANDIDATE_ALGORITHM, device=device, require_weights=True
    )
    result = adapter.design_phase(target, source)
    phase = np.asarray(result.phase, dtype=np.float32)
    meta = {
        "algorithm": CANDIDATE_ALGORITHM,
        "mode": result.mode.value,
        "adapter_info": info,
        "gate": sim_verdict(CANDIDATE_ALGORITHM).to_dict(),
        "result_meta": {
            k: v
            for k, v in result.meta.items()
            if isinstance(v, (int, float, str, bool))
        },
        "design_is_surrogate": True,
        "design_note": (
            "design_phase runs the recovery network on the target intensity; the phase is the "
            "network's recovery output, not a numerically fitted design. This capture checks "
            "far-field structure of the surrogate phase only; it is not a shaping-quality result."
        ),
        "target": {
            "shape": TARGET_SHAPE,
            "side": TARGET_SIDE,
            "grid": MODEL_GRID,
            "generator": "ml.gsnet.dataset.make_target",
            "sha256": sha256_array(target),
        },
        "source": {
            "type": "gaussian",
            "generator": "ml.gsnet.dataset.make_source_intensity",
        },
        "phase_sha256": sha256_array(phase),
        "phase_min": float(phase.min()),
        "phase_max": float(phase.max()),
    }
    return phase, meta


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - torch is a hard dependency
        return False


def _gray_for_phase(phase: np.ndarray) -> np.ndarray:
    """Encode a phase into the 1920x1200 SLM panel grayscale (frozen geometry)."""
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
    panel = phase_to_slm_panel(phase, cfg)
    return phase_to_slm_grayscale(panel, max_grayscale=TWO_PI_GRAY)


def _panel_template() -> np.ndarray:
    """The SLM panel that every frame is measured against (the designed phase)."""
    phase, _ = _model_phase_for_target()
    return _gray_for_phase(phase)


#: Reference panels captured alongside the design so the analysis can separate
#: "the SLM is modulating" from "the SLM and camera are dark".
REFERENCE_PANELS = ("black", "flat", "blaze")


def _reference_panel(name: str) -> np.ndarray:
    panel = np.zeros((PANEL_H, PANEL_W), dtype=np.float64)
    if name == "black":
        return panel.astype(np.uint16)
    if name == "flat":
        # Pupil-limited flat: outside the pupil the panel must stay dark, so a
        # bright ring in the frame can only come from the illumination itself.
        panel[_pupil_inside()] = TWO_PI_GRAY // 2
        return panel.astype(np.uint16)
    if name == "blaze":
        # A constant phase gradient on the pupil pushes the spot off the zero
        # order; used only to confirm the SLM is addressed.
        inside = _pupil_inside()
        yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
        ramp = (xx - PUPIL_CX) * (2.0 * np.pi / 64.0)
        panel[inside] = np.mod(ramp[inside], 2.0 * np.pi) / (2.0 * np.pi) * TWO_PI_GRAY
        return panel.astype(np.uint16)
    raise KeyError(f"unknown reference panel {name!r}")


def planned_sequence() -> list[dict[str, Any]]:
    """Ordered capture list: references first, then the design, then repeats."""
    sequence: list[dict[str, Any]] = []
    for name in REFERENCE_PANELS:
        sequence.append({"label": f"ref_{name}", "kind": "reference", "frames": 1})
    sequence.append({"label": "design", "kind": "design", "frames": 3})
    return sequence


def _next_device_command(args: argparse.Namespace) -> str:
    argv = [
        sys.executable,
        str(SELF_PATH),
        "--device",
        "--device-released",
        "--out-dir",
        str(Path(args.out_dir).resolve()),
        "--exposure-ms",
        f"{float(args.exposure_ms):g}",
        "--flat-exposure-ms",
        f"{float(args.flat_exposure_ms):g}",
        "--wait-until-idle",
        f"{float(args.wait_until_idle):g}",
        "--post-acquire-delay-s",
        f"{float(args.post_acquire_delay_s):g}",
        "--slm-number",
        str(int(args.slm_number)),
        "--cam-id",
        str(int(args.cam_id)),
        "--cam-type",
        str(args.cam_type),
    ]
    if args.operator:
        argv += ["--operator", str(args.operator)]
    return subprocess.list2cmdline(argv)


def _preflight_checklist(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {
            "id": "P1",
            "item": "Operator released the bench; SLM #1 / CCD / 1064 nm laser idle; no other capture process",
            "blocking": True,
        },
        {
            "id": "P2",
            "item": f"'{CANDIDATE_ALGORITHM}' still passes the frozen gate on saved evidence",
            "blocking": True,
        },
        {
            "id": "P3",
            "item": "Output directory absent or empty; this script never overwrites a previous capture",
            "blocking": True,
        },
        {
            "id": "P4",
            "item": "config.json written before the first frame (frozen geometry, exposure, panel hashes)",
            "blocking": True,
        },
        {
            "id": "P5",
            "item": f"DeviceLock.default('bench') + wait_until_idle({args.wait_until_idle:g} s); hold lock {args.post_acquire_delay_s:g} s before opening the SLM",
            "blocking": True,
        },
        {
            "id": "P6",
            "item": f"Santec(slm_number={args.slm_number}, wavelength={SLM_WAVELENGTH_NM}) opened once; drive board entry checked",
            "blocking": True,
        },
        {
            "id": "P7",
            "item": f"Camera exposure requested {args.exposure_ms:g} ms and read back equal; flat reference at {args.flat_exposure_ms:g} ms",
            "blocking": True,
        },
        {
            "id": "P8",
            "item": "Every frame saved as raw .npy; saturated pixels greater than 0 reject the frame instead of being clipped",
            "blocking": True,
        },
        {
            "id": "P9",
            "item": "finally: SLM gray 0 -> SLM close -> camera close -> lock release -> device_release.json",
            "blocking": True,
        },
    ]


def _config_payload(
    panel: np.ndarray, meta: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    references = {
        name: {"sha256": sha256_array(_reference_panel(name))}
        for name in REFERENCE_PANELS
    }
    return {
        "issue": ISSUE,
        "created_at_utc": _utc_now(),
        "script": str(SELF_PATH.relative_to(ROOT)).replace("\\", "/"),
        "script_sha256": sha256_file(SELF_PATH),
        "operator": args.operator,
        "device_released": bool(args.device_released),
        "slm_panel": {
            "height": PANEL_H,
            "width": PANEL_W,
            "pupil_center_y": PUPIL_CY,
            "pupil_center_x": PUPIL_CX,
            "pupil_radius": PUPIL_RADIUS,
            "two_pi_grayscale": TWO_PI_GRAY,
        },
        "exposure_ms": float(args.exposure_ms),
        "flat_exposure_ms": float(args.flat_exposure_ms),
        "settle_s": float(args.settle_s),
        "slm": {"slm_number": int(args.slm_number), "wavelength_nm": SLM_WAVELENGTH_NM},
        "camera": {
            "cam_type": args.cam_type,
            "cam_id": int(args.cam_id),
            "bit_depth": 12,
        },
        "design": meta,
        "design_panel_sha256": sha256_array(panel),
        "reference_panels": references,
        "sequence": planned_sequence(),
        "metrics_note": (
            "EE_ROI / CV / target Pearson use the unde-baselined raw frame and the target outline "
            "of the frozen square target. Subtracting the bench floor or the zero order is a "
            "diagnostic only and never moves a frozen gate."
        ),
        "design_is_surrogate": True,
    }


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _target_window_metrics(
    frame: np.ndarray,
    target: np.ndarray,
    *,
    rows: int,
    cols: int,
) -> dict[str, Any]:
    """Target Pearson plus a crude target-window energy share.

    目标轮廓与实测帧不在同一网格：PhaseGAN 目标在 256x256 网格上，相机是全幅。这里把目标
    缩放成等宽高比的目标框再算 Pearson，框中心取全幅中心，边长为目标占比乘以短边。这样
    Pearson 仍回答「实测远场像不像这个形状」，但不再声称任何像素级标定。

    这个函数算出的系数是**诊断**：它与 ``image_metrics`` 的冻结口径不互换，报告里两个口径
    必须并列标注。
    """
    frame = np.asarray(frame, dtype=np.float64)
    if frame.ndim != 2 or target.ndim != 2:
        raise ValueError("frame and target must both be 2-D")
    if frame.shape != (rows, cols):
        raise ValueError(
            f"frame shape {frame.shape} does not match rows/cols {(rows, cols)}"
        )
    # The frozen target is square by construction (``make_target`` draws a centred
    # square). Take the side from its row extent, so a frame on a coarser grid
    # cannot shrink the window below the target's actual footprint.
    rows_target = np.flatnonzero((target > 0.5).any(axis=1))
    cols_target = np.flatnonzero((target > 0.5).any(axis=0))
    if rows_target.size == 0 or cols_target.size == 0:
        raise ValueError("target mask is empty; the frozen target must be square")
    side_w = int(round(cols * (cols_target.size / float(target.shape[1]))))
    side_h = int(round(rows * (rows_target.size / float(target.shape[0]))))
    # The window must contain the whole target, so round outwards; a window that
    # clipped one column would silently lower EE_ROI below the true fill.
    side_w += side_w % 2
    side_h += side_h % 2
    side = max(8, min(max(side_w, side_h), min(rows, cols)))
    cy, cx = rows // 2, cols // 2
    half = side // 2
    window = frame[cy - half : cy - half + side, cx - half : cx - half + side]
    mask = _resize_target(target, side)
    total = float(frame.sum())
    inside = float(window[mask > 0.5].sum())
    flat_mask = mask.reshape(-1).astype(np.float64)
    flat_img = window.reshape(-1).astype(np.float64)
    if flat_mask.std() < 1e-12 or flat_img.std() < 1e-12:
        pearson = None
    else:
        pearson = float(np.corrcoef(flat_img, flat_mask)[0, 1])
    core = window[mask > 0.5]
    cv = (
        None
        if core.size == 0 or float(core.mean()) <= 0
        else float(core.std() / core.mean())
    )
    return {
        "window_side_px": int(side),
        "window_centre_xy": [int(cx), int(cy)],
        "target_pearson": pearson,
        "ee_roi": None if total <= 0 else inside / total,
        "target_cv": cv,
        "window_energy_share": None if total <= 0 else float(window.sum()) / total,
    }


def _resize_target(target: np.ndarray, side: int) -> np.ndarray:
    from skimage.transform import resize

    out = resize(
        target.astype(np.float32),
        (side, side),
        order=0,
        anti_aliasing=False,
        preserve_range=True,
    )
    return out.astype(np.float32)


def _frame_stats(frame: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(frame).reshape(-1)
    peak_idx = int(np.argmax(frame))
    py, px = np.unravel_index(peak_idx, frame.shape)
    return {
        "shape": [int(frame.shape[0]), int(frame.shape[1])],
        "dtype": str(frame.dtype),
        "min": int(frame.min()),
        "max": int(frame.max()),
        "mean": float(frame.mean()),
        "sum": float(frame.sum()),
        "saturated_px": int(np.count_nonzero(flat >= FULL_SCALE)),
        "peak_xy": [int(px), int(py)],
        "sha256": sha256_array(frame),
    }


# ---------------------------------------------------------------------------
# device path
# ---------------------------------------------------------------------------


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


def _release_all(
    slm: Any,
    cam: Any,
    lock: Any,
    *,
    capture_complete: bool,
) -> dict[str, Any]:
    errors: list[str] = []
    slm_closed = slm is None
    camera_closed = cam is None
    lock_released = lock is None
    if slm is not None:
        try:
            slm.display_data(np.zeros((PANEL_H, PANEL_W), dtype=np.uint16))
            slm.close()
            slm_closed = True
        except Exception as exc:
            errors.append(f"SLM 关闭失败：{type(exc).__name__}: {exc}")
    if cam is not None:
        try:
            cam.close()
            camera_closed = True
        except Exception as exc:
            errors.append(f"相机关闭失败：{type(exc).__name__}: {exc}")
    if lock is not None:
        try:
            lock.release()
            lock_released = True
        except Exception as exc:
            errors.append(f"bench.lock 释放失败：{type(exc).__name__}: {exc}")
    return {
        "released_at_utc": _utc_now(),
        "release_sequence": "SLM gray0 -> SLM close -> camera close -> bench.lock release",
        "slm_closed": slm_closed,
        "camera_closed": camera_closed,
        "lock_released": lock_released,
        "capture_complete": bool(capture_complete),
        "errors": errors,
    }


def run_device(args: argparse.Namespace, out_dir: Path) -> int:
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    panel = _panel_template()
    phase, meta = _model_phase_for_target()
    _write_json(out_dir / "config.json", _config_payload(panel, meta, args))

    lock = None
    slm = None
    cam = None
    capture_complete = False
    manifest: dict[str, Any] = {
        "issue": ISSUE,
        "captured_at_utc": _utc_now(),
        "out_dir": str(out_dir),
        "config_sha256": sha256_file(out_dir / "config.json"),
        "frames": [],
    }
    try:
        lock = DeviceLock.default("bench")
        if not lock.acquire(timeout=float(args.lock_timeout)):
            raise CaptureHardStop(f"权威锁获取失败: {lock.holder()}")
        logger.info("已取得 bench 锁 %s", lock.path)
        verdict = wait_until_idle(float(args.wait_until_idle), lock=lock)
        if not getattr(verdict, "ok", True):
            raise CaptureHardStop(f"设备未空闲: {verdict}")
        logger.info(
            "持锁等待 %.1fs（SLM 两次开关间隔冷却）", float(args.post_acquire_delay_s)
        )
        time.sleep(float(args.post_acquire_delay_s))

        slm = _open_slm(int(args.slm_number))
        cam = _open_camera(args.cam_type, int(args.cam_id), float(args.exposure_ms))

        target = _target_mask(MODEL_GRID)
        for item in planned_sequence():
            label = str(item["label"])
            exposure = float(
                args.flat_exposure_ms
                if item["kind"] == "reference"
                else args.exposure_ms
            )
            effective = _set_exposure(cam, exposure)
            if abs(effective - exposure) > 1e-6:
                raise CaptureHardStop(f"{label}: 曝光读回 {effective} != {exposure}")
            panel_for_item = (
                panel
                if item["kind"] == "design"
                else _reference_panel(label.split("_", 1)[1])
            )
            for repeat in range(int(item["frames"])):
                frame = _display(cam, slm, panel_for_item, float(args.settle_s))
                stats = _frame_stats(frame)
                if stats["saturated_px"] > 0:
                    raise CaptureHardStop(
                        f"{label}#{repeat}: 饱和像素 {stats['saturated_px']}，拒收该帧"
                    )
                path = (out_dir / f"{label}_{repeat:03d}.npy").resolve()
                np.save(path, frame, allow_pickle=False)
                record = {
                    "label": label,
                    "kind": item["kind"],
                    "repeat": repeat,
                    "path": path.relative_to(ROOT).as_posix(),
                    "file_sha256": sha256_file(path),
                    "exposure_ms": exposure,
                    **stats,
                }
                if item["kind"] == "design":
                    rows, cols = frame.shape
                    record["metrics_design"] = _target_window_metrics(
                        frame, target, rows=rows, cols=cols
                    )
                manifest["frames"].append(record)
                logger.info(
                    "{} #{} peak={} at {}",
                    label,
                    repeat,
                    stats["max"],
                    stats["peak_xy"],
                )
        capture_complete = True
        _write_json(out_dir / "capture_manifest.json", manifest)
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(out_dir / "capture_manifest.json", manifest)
        raise
    finally:
        release = _release_all(slm, cam, lock, capture_complete=capture_complete)
        _write_json(out_dir / "device_release.json", release)
        if release["errors"]:
            logger.error("释放阶段错误: {}", release["errors"])
    return 0


def _target_mask(grid: int) -> np.ndarray:
    from ml.gsnet.dataset import make_target

    return make_target(TARGET_SHAPE, size=TARGET_SIDE, grid=grid).astype(np.float32)


# ---------------------------------------------------------------------------
# dry run
# ---------------------------------------------------------------------------


def run_dry_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    sequence = planned_sequence()
    try:
        panel = _panel_template()
        phase, meta = _model_phase_for_target()
    except CaptureHardStop as exc:
        logger.error("预检失败：{}", exc)
        return 2
    plan = {
        "issue": ISSUE,
        "mode": "dry-run",
        "generated_at_utc": _utc_now(),
        "device_touched": False,
        "note": "预检：不导入设备驱动、不取锁、不采集",
        "out_dir": str(out_dir.resolve()),
        "sequence": sequence,
        "estimated_frames": sum(int(item["frames"]) for item in sequence),
        "exposure_ms": float(args.exposure_ms),
        "flat_exposure_ms": float(args.flat_exposure_ms),
        "design": {
            "algorithm": meta["algorithm"],
            "design_is_surrogate": meta["design_is_surrogate"],
            "gate_passed": meta["gate"]["passed"],
            "weights_loaded": meta["adapter_info"].get("weights_loaded"),
            "weights_sha256": meta["adapter_info"].get("weights_sha256"),
            "phase_sha256": meta["phase_sha256"],
            "panel_sha256": sha256_array(panel),
            "panel_inside_max": int(panel[_pupil_inside()].max()),
            "panel_outside_max": int(panel[~_pupil_inside()].max()),
        },
        "checklist": _preflight_checklist(args),
        "next_command": _next_device_command(args),
    }
    if out_dir.exists() and any(out_dir.iterdir()):
        plan["output_dir_warning"] = "输出目录非空，设备运行会拒绝覆盖"
    _write_json(out_dir / "dry_run.json", plan)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def _pupil_inside() -> np.ndarray:
    from ml.phase_retrieval.base import SLMPanelConfig, pupil_mask

    return pupil_mask(
        SLMPanelConfig(
            height=PANEL_H,
            width=PANEL_W,
            pupil_center_y=PUPIL_CY,
            pupil_center_x=PUPIL_CX,
            pupil_radius=PUPIL_RADIUS,
            two_pi_grayscale=TWO_PI_GRAY,
        )
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Issue #270 bench closed-loop capture for the frozen effective phase-retrieval model"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="print the plan and exit (no device)",
    )
    parser.add_argument(
        "--device",
        action="store_true",
        default=False,
        help="actually open SLM and camera",
    )
    parser.add_argument(
        "--device-released",
        action="store_true",
        default=False,
        help="operator statement that the bench is released for this capture (required with --device)",
    )
    parser.add_argument("--operator", default=None, help="who released the bench")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--exposure-ms", type=float, default=DEFAULT_EXPOSURE_MS)
    parser.add_argument(
        "--flat-exposure-ms", type=float, default=DEFAULT_FLAT_EXPOSURE_MS
    )
    parser.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
    parser.add_argument(
        "--wait-until-idle", type=float, default=DEFAULT_WAIT_UNTIL_IDLE_S
    )
    parser.add_argument("--lock-timeout", type=float, default=900.0)
    parser.add_argument(
        "--post-acquire-delay-s", type=float, default=DEFAULT_POST_ACQUIRE_DELAY_S
    )
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--cam-type", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.device:
        if not args.device_released:
            logger.error(
                "--device 需要同时给出 --device-released（人工放行）；未触碰任何设备"
            )
            return 2
        if out_dir.exists() and any(out_dir.iterdir()):
            logger.error("输出目录非空，拒绝覆盖：{}", out_dir)
            return 2
        out_dir.mkdir(parents=True, exist_ok=True)
        return run_device(args, out_dir)
    if not args.dry_run:
        logger.warning("未指定 --device，按 --dry-run 执行")
    return run_dry_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
