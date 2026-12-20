"""Offline analysis of the issue #270 bench recovery capture.

Reads raw uint16 frames written by ``bench_recover_capture_20261220.py``,
feeds each measured far field to the frozen effective model and compares the
recovered pupil phase against the known phase that was put on the SLM. A
same-recipe simulated far field is analysed as a control: if the control
recovers and the measurement does not, the gap is in the optical path or the
measurement; if neither recovers, the model does not transfer to this sampling.

All numbers in the output are **phase-recovery diagnostics**. They are not beam
shaping quality and must not be used to reopen a frozen shaping gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase_retrieval.frozen_probe_phases import (
    MODEL_GRID,
    PROBE_ORDER,
    _coordinates,
    known_phases,
    sha256_array,
    zernike_basis,
)

SELF_PATH = Path(__file__).resolve()
ALGORITHM = "fourier_gsnet"
CROP_SIDE = 1944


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


def _wrap(phase: np.ndarray) -> np.ndarray:
    arr = np.asarray(phase, dtype=np.float64)
    return np.mod(arr + np.pi, 2.0 * np.pi) - np.pi


def crop_bin(
    frame: np.ndarray,
    peak_xy: tuple[int, int],
    *,
    crop_side: int = CROP_SIDE,
    grid: int = MODEL_GRID,
) -> np.ndarray:
    """Crop a square around the optical axis and resample to the model grid.

    Pixel placement is deterministic: the crop is centred on ``peak_xy`` and
    zero-padded when it would leave the sensor. The resample uses linear
    interpolation with anti-aliasing, matching the panel embedding recipe.
    """
    from skimage.transform import resize

    src = np.asarray(frame, dtype=np.float32)
    h, w = src.shape
    px, py = int(peak_xy[0]), int(peak_xy[1])
    y0 = py - crop_side // 2
    x0 = px - crop_side // 2
    crop = np.zeros((crop_side, crop_side), dtype=np.float32)
    dst_y0 = max(0, -y0)
    dst_x0 = max(0, -x0)
    src_y0 = max(0, y0)
    src_x0 = max(0, x0)
    height = min(crop_side - dst_y0, h - src_y0)
    width = min(crop_side - dst_x0, w - src_x0)
    if height > 0 and width > 0:
        crop[dst_y0 : dst_y0 + height, dst_x0 : dst_x0 + width] = src[
            src_y0 : src_y0 + height, src_x0 : src_x0 + width
        ]
    out = resize(
        crop,
        (grid, grid),
        order=1,
        anti_aliasing=True,
        preserve_range=True,
    )
    return np.ascontiguousarray(out.astype(np.float32))


def normalise_intensity(intensity: np.ndarray) -> np.ndarray:
    """Scale a non-negative intensity to [0, 1] by its global maximum."""
    arr = np.asarray(intensity, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"intensity must be square, got {arr.shape}")
    if np.any(arr < 0.0) or not np.isfinite(arr).all():
        raise ValueError("intensity must be finite and non-negative")
    peak = float(arr.max())
    if peak <= 0.0:
        raise ValueError("intensity is all zero")
    return (arr / peak).astype(np.float32)


def _embed_box(values: np.ndarray, box: int, grid: int = MODEL_GRID) -> np.ndarray:
    from skimage.transform import resize

    arr = np.asarray(values, dtype=np.float64)
    out = resize(
        arr, (box, box), order=1, mode="constant", cval=0.0, preserve_range=True
    )
    return np.ascontiguousarray(out.astype(np.float32))


def simulate_far_field(
    phase: np.ndarray,
    *,
    crop_side: int = CROP_SIDE,
    grid: int = MODEL_GRID,
) -> np.ndarray:
    """Simulate the same-recipe far field of a known phase on the frozen pupil.

    The pupil box is centred in the FFT canvas, so the result is directly
    comparable with a measured crop centred on the black-reference peak.
    """
    from ml.gsnet.dataset import make_source_intensity

    box = 2 * int(round(grid * 0.5))
    if box > crop_side:
        raise ValueError(f"pupil box {box} exceeds crop side {crop_side}")
    phase_box = _embed_box(phase, box, grid)
    amp_box = np.sqrt(np.maximum(make_source_intensity(grid, "gaussian"), 0.0))
    amp_box = _embed_box(amp_box, box, grid)
    field = np.zeros((crop_side, crop_side), dtype=np.complex64)
    y0 = (crop_side - box) // 2
    x0 = (crop_side - box) // 2
    field[y0 : y0 + box, x0 : x0 + box] = (
        amp_box.astype(np.complex64) * np.exp(1j * phase_box).astype(np.complex64)
    )
    far = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
    return crop_bin(far, (crop_side // 2, crop_side // 2), crop_side=crop_side, grid=grid)


def recovery_metrics(
    recovered: np.ndarray,
    known: np.ndarray,
    *,
    grid: int = MODEL_GRID,
) -> dict[str, Any]:
    """Compare wrapped phases on the pupil disk after removing low order terms."""
    rho, theta, disk = _coordinates(grid)
    rec = np.asarray(recovered, dtype=np.float64)
    ref = np.asarray(known, dtype=np.float64)
    if rec.shape != ref.shape or rec.shape != (grid, grid):
        raise ValueError(f"phase shape mismatch: {rec.shape} vs {ref.shape}")
    diff = _wrap(rec - ref)
    basis = zernike_basis(rho, theta)[disk]
    coef, *_ = np.linalg.lstsq(basis, diff[disk], rcond=None)
    residual = diff[disk] - basis @ coef
    return {
        "raw_phase_mae_rad": float(np.mean(np.abs(diff[disk]))),
        "raw_circular_agreement": float(np.mean(np.cos(diff[disk]))),
        "phase_mae_rad": float(np.mean(np.abs(residual))),
        "circular_agreement": float(np.mean(np.cos(residual))),
        "frac_within_0p5rad": float(np.mean(np.abs(residual) < 0.5)),
        "low_order_coefficients": [float(value) for value in coef],
        "pupil_px": int(np.count_nonzero(disk)),
    }


def load_capture(capture_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    capture = Path(capture_dir).resolve()
    config = json.loads((capture / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((capture / "capture_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("failure") is not None:
        raise RuntimeError(f"capture ended with a hard stop: {manifest['failure']}")
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["frames"]:
        groups.setdefault(str(entry["label"]), []).append(entry)
    for name in (*PROBE_ORDER, "black"):
        if not groups.get(name):
            raise RuntimeError(f"capture has no frames for {name!r}")
    return config, manifest, groups


def _frame_path(capture: Path, relative: str) -> Path:
    """Resolve a manifest path, which is relative to the repository root."""
    path = Path(relative)
    if path.is_absolute():
        return path
    root_relative = (ROOT / path).resolve()
    if root_relative.is_file():
        return root_relative
    return (capture / path).resolve()


def _mean_frame(capture: Path, entries: list[dict[str, Any]]) -> np.ndarray:
    frames = [
        np.load(_frame_path(capture, entry["path"]), allow_pickle=False)
        for entry in entries
    ]
    for frame, entry in zip(frames, entries, strict=True):
        if sha256_array(frame) != entry["sha256"]:
            raise RuntimeError(f"frame hash mismatch: {entry['path']}")
    return np.mean(np.stack(frames, axis=0), axis=0).astype(np.float32)


def run_analysis(capture_dir: Path, device: str, output: Path | None) -> dict[str, Any]:
    from ml.phase_retrieval.registry import build_effective_adapter

    capture = Path(capture_dir).resolve()
    config, manifest, groups = load_capture(capture)
    adapter, gate_info = build_effective_adapter(
        ALGORITHM, device=device, require_weights=True
    )
    probes = known_phases()
    black = groups["black"][0]
    peak = (int(black["peak_xy"][0]), int(black["peak_xy"][1]))
    crop_side = int(config.get("crop_side", CROP_SIDE))

    results: dict[str, Any] = {}
    for name in PROBE_ORDER:
        measured = normalise_intensity(
            crop_bin(_mean_frame(capture, groups[name]), peak, crop_side=crop_side)
        )
        control = normalise_intensity(simulate_far_field(probes[name], crop_side=crop_side))
        recovered_measured = adapter.recover_phase(measured)
        recovered_control = adapter.recover_phase(control)
        results[name] = {
            "measured": recovery_metrics(recovered_measured.phase, probes[name]),
            "simulated_control": recovery_metrics(recovered_control.phase, probes[name]),
            "null_recovered_zero": recovery_metrics(np.zeros_like(probes[name]), probes[name]),
            "measured_intensity_sha256": sha256_array(measured),
            "control_intensity_sha256": sha256_array(control),
            "frames": len(groups[name]),
        }

    payload = {
        "issue": 270,
        "purpose": "frozen effective model: bench phase recovery with known phases",
        "created_at_utc": config["created_at_utc"],
        "script": SELF_PATH.relative_to(ROOT).as_posix(),
        "script_sha256": _sha256_file(SELF_PATH),
        "capture_dir": capture.as_posix(),
        "config_sha256": _sha256_file(capture / "config.json"),
        "manifest_sha256": _sha256_file(capture / "capture_manifest.json"),
        "algorithm": ALGORITHM,
        "gate": gate_info,
        "axis_peak_xy": list(peak),
        "crop_side": crop_side,
        "model_grid": MODEL_GRID,
        "results": results,
        "interpretation_guard": (
            "These are phase-recovery diagnostics only. They are not beam-shaping "
            "quality and do not reopen any frozen shaping gate. A measured/control "
            "gap separates optics or sampling from model transfer; a failure in both "
            "means the frozen model does not transfer to this sampling."
        ),
    }
    target = Path(output).resolve() if output else capture / "analysis.json"
    _write_json(target, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline recovery analysis of the issue #270 known-phase bench capture"
    )
    parser.add_argument("--capture-dir", required=True)
    parser.add_argument("--device", default="cpu", help="torch device for the frozen model")
    parser.add_argument("--out", default=None, help="analysis.json output path")
    args = parser.parse_args(argv)
    try:
        payload = run_analysis(Path(args.capture_dir), args.device, args.out)
    except Exception as exc:
        print(f"分析失败：{exc}", file=sys.stderr)
        return 1
    for name in PROBE_ORDER:
        entry = payload["results"][name]
        print(
            f"{name:8s} measured MAE={entry['measured']['phase_mae_rad']:.4f} "
            f"control MAE={entry['simulated_control']['phase_mae_rad']:.4f} "
            f"null MAE={entry['null_recovered_zero']['phase_mae_rad']:.4f} "
            f"| raw measured={entry['measured']['raw_phase_mae_rad']:.4f} "
            f"control={entry['simulated_control']['raw_phase_mae_rad']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
