"""旧台架单次内存模式核验及原始灰度响应采集。"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.drivers.ccd.common import create_camera
from ao_shaping.drivers.slm.santec.driver import Santec
from ao_shaping.tools.kernels.device_mutex import DeviceLock, default_lock_path
from ao_shaping.tools.slm.transfer.optical_probe import (
    DEFAULT_MAX_ZERO_DRIFT_PX,
    DEFAULT_MIN_FLAT_SIMILARITY,
    DEFAULT_TOL_ZERO_PX,
    compare_flat_frames,
)
from ao_shaping.utils.image.frame_analysis import measure_spot
from scripts.slm.issue238_gray_phase_probes import binary_gray

BASE = Path("data/debug/offaxis_physics_aware_baseline_20261229_101547.json")
SHAPE = (1944, 2592)
SAME_DAY_TOL_PX = 2.0
CROSS_DAY_MAX_OFFSET_PX = float(DEFAULT_MAX_ZERO_DRIFT_PX)
CROSS_DAY_MIN_SIMILARITY = float(DEFAULT_MIN_FLAT_SIMILARITY)
CROSS_DAY_NO_FLAT_TOL_PX = float(DEFAULT_TOL_ZERO_PX)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


class StrictPanel(Santec):
    def _read_identity(self) -> tuple[str, str]:
        # 禁止驱动默认的ReadSD重试与选板回退。
        drive, option = ctypes.create_string_buffer(16), ctypes.create_string_buffer(16)
        rc = self._slm.SLM_Ctrl_ReadSDO(1, drive, option)
        check(rc == 0, f"ReadSDO rc={rc}")
        self.option = option.value.decode().strip()
        return drive.value.decode().strip(), "driveboard"


DARK_MARKER = "three frames, operator-confirmed beam block"


def validate_frame(frame: np.ndarray, peak: int, saturated: int, name: str) -> None:
    check(
        frame.dtype == np.uint16
        and frame.shape == SHAPE
        and peak <= 0.7 * 4095
        and saturated == 0,
        f"invalid frame: {name}",
    )


def json_safe(value: Any) -> Any:
    """把 NaN/Inf 转成 None，保证落盘为严格 JSON。"""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def baseline_measured_at(ref: dict[str, Any]) -> tuple[datetime, str]:
    """返回基准测量时刻及其时间来源（新基线显式记录；旧基线回退到来源 record）。"""
    zero = ref["zero_order"]
    raw = zero.get("measured_at")
    source = zero.get("time_source")
    if raw is None:
        provenance = ref.get("provenance") or {}
        source_dir = provenance.get("source_dir")
        check(source_dir is not None, "baseline missing measured_at/time_source")
        record_raw = (Path(source_dir) / "record.json").read_bytes()
        expected = provenance.get("record_sha256")
        if expected is not None:
            check(
                hashlib.sha256(record_raw).hexdigest() == expected,
                "legacy baseline record hash mismatch",
            )
        raw = json.loads(record_raw)["start"]
        source = f"{source_dir}/record.json:start (legacy provenance fallback)"
    check(
        isinstance(raw, str) and isinstance(source, str) and bool(source),
        "baseline missing measured_at/time_source",
    )
    measured_at = datetime.fromisoformat(raw)
    check(measured_at.tzinfo is not None, "baseline measured_at must be timezone-aware")
    return measured_at, source


def load_reference_frames(ref: dict[str, Any]) -> list[np.ndarray]:
    """按基线登记的文件与 SHA-256 载入平场形状参照帧。"""
    zero = ref["zero_order"]
    flat = zero.get("flat_reference")
    if flat:
        source_dir = Path(flat["source_dir"])
        files = list(flat["files"])
        hashes = dict(flat["sha256"])
    else:
        provenance = ref.get("provenance") or {}
        hashes = dict(provenance.get("sha256") or {})
        files = sorted(k for k in hashes if k.startswith("pre_flat_"))
        source_dir = (
            Path(provenance["source_dir"]) if provenance.get("source_dir") else None
        )
    if not files:
        return []
    check(source_dir is not None, "baseline missing flat reference source_dir")
    frames: list[np.ndarray] = []
    for name in files:
        raw = (source_dir / name).read_bytes()
        check(
            hashlib.sha256(raw).hexdigest() == hashes.get(name),
            f"flat reference hash mismatch: {name}",
        )
        frame = np.load(io.BytesIO(raw), allow_pickle=False)
        validate_frame(
            frame, int(frame.max()), int(np.count_nonzero(frame >= 4095)), name
        )
        frames.append(frame.astype(np.float64))
    return frames


def evaluate_zero_gate(
    *,
    baseline_zero_xy: list[float],
    baseline_measured_at: datetime,
    current_dt: datetime,
    current_xy: tuple[float, float],
    current_frames: list[np.ndarray] | None,
    reference_frames: list[np.ndarray] | None,
) -> dict[str, Any]:
    """零级位置门禁：同日 2 px；跨自然日 40 px + 平场形状复核，无平场退回 5 px。"""
    bx, by = (float(v) for v in baseline_zero_xy)
    x, y = (float(v) for v in current_xy)
    dx, dy = x - bx, y - by
    offset = {
        "dx": dx,
        "dy": dy,
        "hypot": float(np.hypot(dx, dy)),
        "max_abs_axis": max(abs(dx), abs(dy)),
    }
    base_dt = baseline_measured_at.astimezone()
    cur_dt = current_dt.astimezone()
    same_day = base_dt.date() == cur_dt.date()
    result: dict[str, Any] = {
        "same_natural_day": same_day,
        "baseline_measured_at": baseline_measured_at.isoformat(),
        "baseline_date": base_dt.date().isoformat(),
        "capture_date": cur_dt.date().isoformat(),
        "zero_offset_px": offset,
        "shape_check": None,
    }
    if same_day:
        result.update(
            mode="same_day_zero",
            accepted=offset["hypot"] <= SAME_DAY_TOL_PX,
            adopted_limit_px=SAME_DAY_TOL_PX,
            limit_metric="hypot centroid offset <= 2.0 px (same natural day, unchanged)",
        )
        return result
    if current_frames and reference_frames:
        try:
            cur_med = np.median(
                np.stack([np.asarray(f, dtype=np.float64) for f in current_frames]),
                axis=0,
            )
            ref_med = np.median(
                np.stack([np.asarray(f, dtype=np.float64) for f in reference_frames]),
                axis=0,
            )
            flat = compare_flat_frames(cur_med, ref_med)
        except (TypeError, ValueError) as exc:
            result.update(
                mode="cross_day_flat_shape",
                accepted=False,
                adopted_limit_px=CROSS_DAY_MAX_OFFSET_PX,
                limit_metric="flat frame comparison failed; rejected fail-closed",
                shape_check={"passed": False, "error": str(exc)},
            )
            return result
        drift = [float(flat.drift_px[0]), float(flat.drift_px[1])]
        max_drift = max(abs(drift[0]), abs(drift[1]))
        shape_ok = bool(flat.shape_comparison.within_tolerance)
        similarity_ok = float(flat.similarity) >= CROSS_DAY_MIN_SIMILARITY
        offset_ok = max_drift <= CROSS_DAY_MAX_OFFSET_PX
        result.update(
            mode="cross_day_flat_shape",
            accepted=bool(offset_ok and similarity_ok and shape_ok),
            adopted_limit_px=CROSS_DAY_MAX_OFFSET_PX,
            limit_metric=(
                "compare_flat_frames: max(|drift_x|,|drift_y|) <= 40.0 px AND "
                "similarity >= 0.90 AND shape within_tolerance (project reuse rule)"
            ),
            shape_check={
                "method": "median of three frames vs median baseline reference",
                "similarity": float(flat.similarity),
                "min_similarity": CROSS_DAY_MIN_SIMILARITY,
                "drift_px": drift,
                "max_abs_drift_px": max_drift,
                "max_offset_px": CROSS_DAY_MAX_OFFSET_PX,
                "shape_within_tolerance": shape_ok,
                "shape": json_safe(flat.shape_comparison.to_dict()),
                "offset_ok": bool(offset_ok),
                "similarity_ok": bool(similarity_ok),
                "shape_ok": shape_ok,
                "passed": bool(offset_ok and similarity_ok and shape_ok),
            },
        )
        return result
    result.update(
        mode="cross_day_no_flat_fallback",
        accepted=offset["max_abs_axis"] <= CROSS_DAY_NO_FLAT_TOL_PX,
        adopted_limit_px=CROSS_DAY_NO_FLAT_TOL_PX,
        limit_metric=(
            "no flat frames: max(|dx|,|dy|) <= 5.0 px (project reuse zero fallback)"
        ),
    )
    return result


def verified_dark(source: Path, ref: dict[str, Any]) -> dict[str, Any]:
    raw = (source / "record.json").read_bytes()
    meta = json.loads(raw)
    check(meta.get("dark") == DARK_MARKER, "unconfirmed beam block")
    check(
        meta["camera"] == ref["camera"]["serial"]
        and meta["model"] == ref["camera"]["model"]
        and meta["bits"] == 12
        and meta["exposure_ms"] == 0.02
        and meta["gain"] == 0,
        "dark camera/settings mismatch",
    )
    hashes = {}
    for n in range(3):
        name = f"dark_0000_{n}.npy"
        data = (source / name).read_bytes()
        frame = np.load(io.BytesIO(data), allow_pickle=False)
        validate_frame(
            frame, int(frame.max()), int(np.count_nonzero(frame >= 4095)), name
        )
        hashes[name] = hashlib.sha256(data).hexdigest()
    return dict(
        source_dir=str(source.resolve()),
        record_sha256=hashlib.sha256(raw).hexdigest(),
        sha256=hashes,
        dark=meta["dark"],
        beam_block_confirmed=meta.get("beam_block_confirmed"),
    )


def zero_gate_failure_message(
    x: float, y: float, peak: int, gate: dict[str, Any]
) -> str:
    """按门禁实际采用的偏移指标生成失败信息，不改变门禁判定。"""
    offset = gate["zero_offset_px"]
    mode = gate["mode"]
    if mode == "same_day_zero":
        metric = "hypot"
        value = offset["hypot"]
    elif mode == "cross_day_flat_shape":
        metric = "shape_drift_max_axis"
        shape = gate.get("shape_check") or {}
        value = shape.get("max_abs_drift_px")
    else:
        metric = "max_abs_axis"
        value = offset["max_abs_axis"]
    shown = f"{value:.3f}" if isinstance(value, (int, float)) else "unavailable"
    return (
        f"zero order {x, y, peak} mode={mode} metric={metric} offset={shown} "
        f"limit={gate['adopted_limit_px']} accepted={gate['accepted']}"
    )


def capture(
    panel: StrictPanel,
    cam: Any,
    out: Path,
    record: dict[str, Any],
    reference_frames: list[np.ndarray],
) -> None:
    shape = tuple(reversed(panel.Panel_Res))
    check(shape == (1200, 1920), str(shape))
    gain = float(cam.cam.Gain.get())
    exposure = float(cam.get_exposure_time_ms())
    record.update(gain=gain, exposure_ms=exposure, dark="pending")
    check(exposure == 0.02 and gain == 0.0, "exposure/gain")

    def take(tag: str, gray: int, binary: bool = False) -> tuple[int, int, int]:
        image = (
            binary_gray(shape, gray=gray, period_px=16)
            if binary
            else np.full(shape, gray, np.uint16)
        )
        # 固定槽位重复显示会被固件当作 NO-OP；由驱动轮换槽位。
        panel.display_data(image, wait_time_s=0.3, memory_number=None)
        peaks = []
        for n in range(3):
            frame = cam.get_numpy_image(n_sample=1, skip_first=n == 0)
            name = f"{tag}_{gray:04}_{n}.npy"
            np.save(out / name, frame)
            peak = int(frame.max())
            y, x = map(int, np.unravel_index(frame.argmax(), frame.shape))
            sat = int(np.count_nonzero(frame >= 4095))
            row = dict(
                file=name,
                time=now(),
                gray=gray,
                peak=peak,
                x=x,
                y=y,
                saturated=sat,
                gain=float(cam.cam.Gain.get()),
                exposure_ms=float(cam.get_exposure_time_ms()),
            )
            with (out / "frames.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row) + "\n")
            validate_frame(frame, peak, sat, name)
            check(
                row["gain"] == gain and row["exposure_ms"] == exposure, "settings drift"
            )
            peaks.append((x, y, peak))
        return tuple(map(int, np.median(peaks, axis=0)))

    if "dark_reference" in record:
        record["dark"] = "reused: see dark_reference"
    else:
        check(
            input("确认已实体遮光，输入BLOCKED采集暗帧：") == "BLOCKED",
            "beam block not confirmed",
        )
        record["beam_block_confirmed"] = now()
        take("dark", 0)
        record["dark"] = DARK_MARKER
    check(
        input("按现场规程恢复光路后输入CLEAR：") == "CLEAR",
        "beam clearance not confirmed",
    )
    record["beam_clear_confirmed"] = now()
    _, _, p = take("pre_flat", 0)
    pre_frames = [
        np.load(out / f"pre_flat_0000_{n}.npy", allow_pickle=False) for n in range(3)
    ]
    spots = [measure_spot(frame) for frame in pre_frames]
    x, y = np.mean([(s.centroid_x, s.centroid_y) for s in spots], axis=0).tolist()
    gate = evaluate_zero_gate(
        baseline_zero_xy=record["baseline_zero_xy"],
        baseline_measured_at=datetime.fromisoformat(record["baseline_measured_at"]),
        current_dt=datetime.now().astimezone(),
        current_xy=(x, y),
        current_frames=pre_frames,
        reference_frames=reference_frames,
    )
    record.update(
        zero=[x, y, p],
        zero_order_delta_px=gate["zero_offset_px"]["hypot"],
        zero_gate=gate,
    )
    check(
        p > 250 and gate["accepted"],
        zero_gate_failure_message(x, y, p, gate),
    )
    a, b, q = take("pre_binary16", 496, True)
    record.update(zero=[x, y, p], diffracted=[a, b, q])
    check(
        q > 100 and np.hypot(a - x, b - y) > 30 and 40 < a < 2552 and 40 < b < 1904,
        "diffraction unconfirmed",
    )
    (out / "preflight.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    levels = sorted(set(range(0, 1024, 16)) | {992, 993, 994, 1023})
    for tag, binary in [("uniform", False), ("binary16", True)]:
        for gray in levels:
            take(tag, gray, binary)
        take(tag + "_end", 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reuse-dark", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASE,
        help="显式选择基线 JSON（默认 2026-12-29 登记的新基线）",
    )
    args = parser.parse_args()
    baseline_path = args.baseline
    baseline = baseline_path.read_bytes()
    ref = json.loads(baseline)
    expected = ref["expected_serial"]
    check(
        expected == ref["slm"]["drive_board"] == ref["slm"]["require_drive_board"]
        and expected != "23020027",
        "baseline",
    )
    zero = ref["zero_order"]
    check(
        ref["pass_conditions"]["all_pass"] and zero["tol_px"] == SAME_DAY_TOL_PX,
        "invalid zero baseline",
    )
    measured_at, time_source = baseline_measured_at(ref)
    reference_frames = load_reference_frames(ref)
    if args.execute:
        check(
            sys.stdin is not None and sys.stdin.isatty(),
            "interactive operator required",
        )
    else:
        logger.info(
            "Offline baseline and imports verified baseline={} measured_at={} "
            "source={} ref_frames={} limits=({}, {}, {})",
            baseline_path,
            measured_at.isoformat(),
            time_source,
            len(reference_frames),
            SAME_DAY_TOL_PX,
            CROSS_DAY_MAX_OFFSET_PX,
            CROSS_DAY_NO_FLAT_TOL_PX,
        )
        return
    dark = verified_dark(args.reuse_dark, ref) if args.reuse_dark else None
    out = Path("data/debug") / datetime.now().strftime(
        "offaxis_physics_aware_%Y%m%d_%H%M%S"
    )
    out.mkdir(exist_ok=False)
    logger.add(out / "capture.log")
    logger.info("Output {}", out)
    lock = DeviceLock.default("bench")
    record: dict[str, Any] = dict(
        start=now(),
        baseline=str(baseline_path),
        baseline_sha256=hashlib.sha256(baseline).hexdigest(),
        baseline_measured_at=measured_at.isoformat(),
        baseline_time_source=time_source,
        baseline_date=measured_at.astimezone().date().isoformat(),
        expected=expected,
        slm_number=1,
        baseline_zero_xy=zero["mean"],
        zero_tol_px=zero["tol_px"],
        baseline_reference_frames=len(reference_frames),
        zero_gate_policy=dict(
            same_day_tol_px=SAME_DAY_TOL_PX,
            cross_day_max_offset_px=CROSS_DAY_MAX_OFFSET_PX,
            cross_day_min_similarity=CROSS_DAY_MIN_SIMILARITY,
            cross_day_no_flat_tol_px=CROSS_DAY_NO_FLAT_TOL_PX,
            source=(
                "ao_shaping.tools.slm.transfer.optical_probe defaults "
                "(40 px / 0.90 / shape moments; 5 px without flat) "
                "+ 2026-12-29 user decision"
            ),
        ),
        geometry_mtime=Path("data/slm_geometry_calib.npz").stat().st_mtime,
        geometry_verified=False,
    )
    if dark is not None:
        record["dark_reference"] = dark
    try:
        check(
            not Path("data/debug/bench.lock").exists() and lock.acquire(timeout=0),
            "busy",
        )
        try:
            record["locked"] = now()
            panel = StrictPanel(1, video_mode=0)
            sdk = panel._slm
            rc = sdk.SLM_Ctrl_Open(1)
            check(rc == 0, f"Open rc={rc}")
            try:
                panel.is_open = True
                record["opened"] = now()
                time.sleep(0.5)
                mode = ctypes.c_uint32(99)
                rc = sdk.SLM_Ctrl_ReadVI(1, mode)
                record["mode"] = mode.value
                check(rc == 0 and mode.value == 0, f"ReadVI rc={rc} mode={mode.value}")
                serial = panel.require_drive_board()
                record.update(serial=serial, option=panel.option)
                status = panel.drive_board_status()
                if status is None:
                    raise RuntimeError("missing drive board status")
                record["source"] = status.source
                check(
                    serial == expected
                    and record["source"] == "driveboard"
                    and panel.option == "23020027",
                    "identity",
                )
                wl, gray = panel.get_wavelength_info()
                record.update(wavelength_nm=wl, two_pi_gray=gray)
                check((wl, gray) == (1064, 993), "wavelength or phase scale")
                temps = panel.temperature
                record["temperature_c"] = temps
                check(all(0 < t < 70 for t in temps), "temperature")
                logger.info("Identity and temperature verified {}", temps)
                cam = create_camera(
                    "daheng", cam_id=0, exposure_time_ms=0.02, bit_depth=12
                )
                try:
                    cam.open()
                    record.update(
                        camera=cam.serial_number,
                        model=cam.model_name,
                        bits=int(cam.bit_depth),
                        window=cam.get_window(),
                    )
                    check(
                        cam.serial_number == ref["camera"]["serial"]
                        and cam.model_name == ref["camera"]["model"]
                        and cam.bit_depth == 12
                        and tuple(cam.get_window()[0]) == SHAPE[::-1],
                        "camera",
                    )
                    capture(panel, cam, out, record, reference_frames)
                    record["complete"] = True
                finally:
                    cam.close()
                    record["camera_closed"] = now()
            finally:
                rc = sdk.SLM_Ctrl_Close(1)
                panel.is_open = False
                record.update(close_rc=rc, closed=now())
                check(rc == 0, f"Close rc={rc}")
        finally:
            lock.release()
            record.update(released=now(), lock_free=not default_lock_path().exists())
    finally:
        if sys.exception() is not None:
            record["error"] = repr(sys.exception())
            logger.exception("Stopped")
        (out / "record.json").write_text(
            json.dumps(record, indent=2, default=str), encoding="utf8"
        )


if __name__ == "__main__":
    main()
