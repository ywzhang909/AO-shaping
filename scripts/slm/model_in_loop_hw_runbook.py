"""Hardware runbook: model-in-the-loop square shaping on the real bench.

Needs devices (Santec SLM-200 in memory mode + far-field camera). The sequence
below is packaged so a session does not re-derive it:

    stage collect   phase-diverse calibration records (varied pupil phase)
    stage calibrate solve panel disc / beam waist / far-field scale
    stage shape     compute a square phase with the calibrated model, display
                    it, and measure the real far field

Stage 1 needs *varied* phase on purpose. The geometry is solved by correlating
speckle; Zernike runs built over a large panel radius leave the illuminated core
nearly flat, so there is no speckle to correlate and the solve saturates at the
edge of its search grid (the calibrator warns when that happens).

Usage:
    python scripts/slm/model_in_loop_hw_runbook.py --stage preflight --out data/model_in_loop_hw
    python scripts/slm/model_in_loop_hw_runbook.py --stage shape --dry-run
    python scripts/slm/model_in_loop_hw_runbook.py --stage all --target-cam-px 40
    python scripts/slm/model_in_loop_hw_runbook.py --stage collect --probes 12
    python scripts/slm/model_in_loop_hw_runbook.py --stage calibrate

``--stage preflight`` and ``--stage shape --dry-run`` are offline: they check
the run path (bench_geometry.json), the weight pair, the retest budget point,
the bench lock and the 220 s cooldown, write ``<out>/preflight_check.json``,
and print the retest command. Neither opens a device, and the plan-only dry run
never overwrites the run-path ``bench_geometry.json``.

See report/slm/model_in_loop_bench_calibration.md for the measured constants and
the failure modes this script works around.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import zoom

from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_shaping import (
    create_target_mask,
)
from ao_shaping.algorithm.signal_processing.zernike_coefficient_optimizer import (
    ZernikeCoefficientOptimizer,
)
from ao_shaping.drivers.ccd.common import create_camera, full_scale, is_saturated
from ao_shaping.drivers.slm.santec import Santec
from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
    BenchGeometry,
    CalibrationRecord,
    StepBConfig,
    calibrate_bench_geometry,
    calibrate_shared_aberration,
    shape_phase_with_frozen_aberration,
    square_metrics_at_zero_order,
)
from ao_shaping.tools.kernels.bench_kernels import (
    SLM_PANEL_H,
    SLM_PANEL_W,
    SLM_PITCH_M,
    core_fraction,
    crop_around_zero_order,
    estimate_shift,
    gaussian_grid,
    measure_flat_reference,
    phase_to_panel,
    ramp_panel,
    zernike_panel,
)
from ao_shaping.tools.kernels.bench_kernels import (
    measure_spot as _measure_spot,
)
from ao_shaping.tools.slm.panel.focus_preflight import (
    FocusPreflight,
    FocusPreflightError,
    build_focus_preflight,
    write_preflight_record,
)
from ao_shaping.tools.zernike.sweep_probe import (
    capture_settled,
)
from ao_shaping.utils.image.beam_metrics import zero_order_center
from ao_shaping.utils.image.exposure_control import (
    DAHENG_EXPOSURE_LIMIT_ENV,
    configured_daheng_exposure_limit,
    probe_exposure_ceiling_ms,
    resolve_daheng_exposure_limit,
)
from ao_shaping.utils.io.recorder_keys import (
    RECORD_EPOCH,
    RECORD_IMAGE,
    RECORD_PHASE,
)


class _LiveStream:
    """Loguru sink that resolves ``sys.<name>`` on every write.

    Loguru binds a stream once, when ``logger.add`` runs, so ``logger.add(sys.stdout)``
    keeps writing to whichever object was bound at import time rather than the one a
    test capture installed afterwards. Resolving the attribute per write keeps records
    on the live stream, which is also what ``capsys`` inspects.

    ``write`` takes ``str`` and returns ``None`` to match loguru's ``Writable``
    sink protocol, which drops the return value.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    def write(self, message: str) -> None:
        getattr(sys, self._name).write(message)

    def flush(self) -> None:
        getattr(sys, self._name).flush()


# This runbook narrates to the operator, so its own report stays on stdout -- the
# channel `print` wrote to here before -- while records raised by the libraries it
# calls keep loguru's default stderr sink. The two filters route each record to one
# stream only, so no line is emitted twice. `configure` replaces the default handler
# and passes each dict straight to `add`.
logger.configure(
    handlers=[
        {"sink": _LiveStream("stdout"), "filter": lambda record: record["name"] == __name__},
        {"sink": _LiveStream("stderr"), "filter": lambda record: record["name"] != __name__},
    ]
)

# Panel geometry comes from the shared bench kernel rather than being restated
# here, so a different SLM cannot silently disagree with the sweep constants.
PANEL_H, PANEL_W = SLM_PANEL_H, SLM_PANEL_W
# Full-scale (saturation) value is bit-depth dependent (8/12/16 bit -> 255/4095/65535),
# so it is never a module constant here: always ask ``common.full_scale(frame, cam)``
# / ``common.is_saturated(frame, cam)`` with the camera in hand (issue #246: MONO12
# frames ride in a uint16 container whose dtype upper bound is NOT the full scale).


def probe_phase(region: int, seed: int) -> np.ndarray:
    """Random pupil phase, uniform [0, 2*pi): scatters the beam for speckle."""
    return np.random.default_rng(int(seed)).uniform(
        0.0, 2.0 * np.pi, (int(region), int(region))
    )


def save_records(records: list[CalibrationRecord], out: Path) -> None:
    """Persist calibration records so the solve can be re-run offline."""
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=np.stack([np.asarray(r.image, np.float32) for r in records]),
        phases=np.stack([np.asarray(r.phase, np.float32) for r in records]),
        labels=np.array([r.label for r in records]),
    )


def load_records(path: Path) -> list[CalibrationRecord]:
    """Load records written by save_records."""
    data = np.load(path, allow_pickle=False)
    return [
        CalibrationRecord(
            image=np.asarray(data["images"][i], np.float64),
            phase=np.asarray(data["phases"][i], np.float64),
            label=str(data["labels"][i]),
        )
        for i in range(len(data["labels"]))
    ]


def geometry_to_json(geo: BenchGeometry) -> str:
    """Serialise a BenchGeometry (delegates to :meth:`BenchGeometry.to_json`)."""
    return geo.to_json()


def geometry_from_json(text: str) -> BenchGeometry:
    """Inverse of geometry_to_json (delegates to ``BenchGeometry.from_json_text``)."""
    return BenchGeometry.from_json_text(text)


def save_phase_png(path: Path, phase: np.ndarray) -> None:
    """Save a displayed phase as a viewable PNG (cyclic map, mod 2*pi).

    The panel phase is what the hardware actually saw, so it is the primary
    evidence that the pupil phase landed on the beam.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    wrapped = np.mod(np.asarray(phase, dtype=np.float64), 2.0 * np.pi)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, wrapped, cmap="twilight", vmin=0.0, vmax=2.0 * np.pi)
    plt.close("all")


def save_frame_png(path: Path, frame: np.ndarray) -> None:
    """Save a CCD frame with a robust percentile stretch.

    A speckle frame has a bright core over a wide dark halo, so a plain min/max
    stretch hides everything; the 99.5th percentile puts the core at full scale
    while keeping the halo visible.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    img = np.asarray(frame, dtype=np.float64)
    hi = float(np.percentile(img, 99.5)) or 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.clip(img / hi, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
    plt.close("all")


def defocus_panel(
    defocus_rad: float, radius: int, pupil_center: tuple[int, int]
) -> np.ndarray:
    """A Noll-4 defocus over the illuminated disc, in panel coordinates.

    Injected into the *displayed* phase only, never into the model's pupil phase,
    so Step A has to recover it from the measurement. That is the whole point: on
    this bench an aberration-free pupil left Step A with no signal (the fit gained
    +0.3%, pure noise), so a known ground truth is what makes the Step A hardware
    result meaningful.
    """
    return zernike_panel({(2, 0): float(defocus_rad)}, radius, pupil_center)


def _pupil_center(args: argparse.Namespace) -> tuple[int, int]:
    """Beam centre in panel pixels (x, y) from the ``--pupil-center`` option.

    Measured on the panel by writing a random-phase disc at candidate positions
    and keeping the one that changes the far field most; the camera 0-order is a
    different coordinate frame and must not be used here.
    """
    parts = str(args.pupil_center).split(",")
    if len(parts) != 2:
        raise SystemExit(
            f"--pupil-center must be 'x,y' in panel px, got {args.pupil_center!r}"
        )
    return int(parts[0]), int(parts[1])


def _focus_tilt_shift(args: argparse.Namespace) -> tuple[float, float] | None:
    """``--focus-tilt-shift 'dx,dy'`` → 相机像素的期望位移 (``None`` = 不用)。"""
    raw = str(getattr(args, "focus_tilt_shift", "") or "").strip()
    if not raw:
        return None
    parts = [float(v) for v in raw.split(",") if v.strip()]
    if len(parts) != 2:
        raise SystemExit(
            f"--focus-tilt-shift must be 'dx,dy' in camera px, got {raw!r}"
        )
    return (parts[0], parts[1])


def _build_focus_preflight(args: argparse.Namespace, out_dir: Path) -> FocusPreflight:
    """Assemble the acquisition preflight stage and write its evidence.

    The preflight is the *first* thing a capture stage does: the 2f bench
    sits permanently **out of focus**, and a forward model fitted on an
    uncorrected bench predicts a **broader** spot than the hardware produces
    (measured width ratio 1.328, CV bias -0.3009 on 51/51 records -- see
    ``report/shape_trials/experiment_summary_20261022.md`` §2).  So the
    Fresnel focus phase has to be on the panel for *every* displayed pupil
    phase, not just for the probes.

    Compensation is **off by default** and, when off, the panel phase that
    reaches the SLM is the very same object it was before this stage existed
    -- the run stays bit-identical.

    The evidence file is written **either way** (``focus_preflight.json``), so
    a later reader can tell "compensation was off" from "nothing was
    recorded".
    """
    pupil = _pupil_center(args)
    focus_dir = str(getattr(args, "focus_dir", "") or "").strip()
    try:
        preflight = build_focus_preflight(
            focus_dir=focus_dir or None,
            enabled=bool(getattr(args, "focus_compensation", False)),
            allow_live_probe=bool(getattr(args, "focus_live_probe", False)),
            live_probe_kwargs={
                "slm_number": int(args.slm_number),
                "cam_type": str(args.cam_type),
                "cam_id": int(args.cam_id),
                "wavelength_nm": int(args.slm_wavelength),
            },
            panel_shape=(PANEL_H, PANEL_W),
            pupil_center=pupil,
            run_pupil_center=pupil,
            tilt_axis_map_path=(
                str(getattr(args, "focus_tilt_map", "") or "").strip() or None
            ),
            desired_shift_px=_focus_tilt_shift(args),
        )
    except FocusPreflightError as exc:
        raise SystemExit(f"焦面补偿前置阶段失败: {exc}") from exc
    path = write_preflight_record(out_dir, preflight)
    if preflight.enabled:
        calibration = preflight.calibration
        logger.info(
            "[*] focus compensation ON: f={:.1} mm (1/f={:+.4f} m^-1), "
            "centre={} r={}px -> {}",
            calibration.focal_mm if calibration else float("nan"),
            calibration.diopter_m1 if calibration and calibration.diopter_m1 else float("nan"),
            pupil,
            calibration.radius_px if calibration else 0,
            path,
        )
        for note in preflight.warnings:
            logger.warning("[*] focus compensation: {}", note)
    else:
        logger.info(
            "[*] focus compensation OFF ({}); evidence -> {}",
            preflight.disable_reason,
            path,
        )
        if preflight.requested:
            # The operator asked for compensation and did not get it: running
            # anyway would put the run back on the uncorrected bench, which is
            # exactly the failure this stage exists to remove.
            raise SystemExit(
                f"焦面补偿被要求但没有生效: {preflight.disable_reason}"
            )
    return preflight


def measure_spot(frame: np.ndarray) -> tuple[float, float, float, float, float]:
    """``(peak, fwhm_px, cx, cy, hollowness)`` for one CCD frame.

    Thin tuple-shaped adapter over the shared kernel in
    :mod:`ao_shaping.tools.kernels.bench_kernels`, which owns the logic and the
    offline tests. The kernel despikes with a median before blurring -- a box blur
    alone does not stop a single hot pixel, and on this bench the reference
    centroid used to wander 60 px, which was enough to call a healthy panel
    "unmoved".
    """
    m = _measure_spot(frame)
    return m.peak, m.fwhm_px, m.centroid_x, m.centroid_y, m.hollowness


def _resolve_exposure_ceiling(cam, args: argparse.Namespace) -> float:
    """Per-session Daheng ceiling: env var, else a one-time image probe.

    The ceiling is set by the optical path (laser power, attenuation), so it
    is never a constant here.  Resolved once per stage (the camera is open and
    the panel shows whatever the previous stage left — a brighter leftover
    only lowers the estimate, the safe direction) and stashed on ``args`` for
    the per-frame read-back guard in :func:`shoot`.
    """
    ceiling = resolve_daheng_exposure_limit(camera=cam)
    if args.exposure_ms == 0:
        args.exposure_ms = max(0.02, 0.5 * ceiling)
    if args.exposure_ms > ceiling + 1e-9:
        raise ValueError(
            f"Daheng exposure {args.exposure_ms} ms exceeds the resolved "
            f"ceiling {ceiling} ms"
        )
    args.exposure_ceiling_ms = ceiling
    # The probe left the camera at the last ladder step; re-arm the working
    # exposure (reset_exposure_time takes milliseconds; passing us clamps to
    # 1000 ms and blows every frame out to full scale).
    cam.reset_exposure_time(float(args.exposure_ms))
    return ceiling


def _verify_camera_bit_depth(camera: Any, requested: int) -> int | None:
    """核对相机**设备回读**的位深; 不符即停, 不带着错的满量程继续。

    位深决定满量程 (8/12/16 bit → 255/4095/65535), 全部饱和/线性度判据都按
    满量程折算 (ccd/AGENTS.md 满量程小节)。8 bit 下 sweep 峰值只到 ~37 counts,
    远场反演无法区分 tilt/defocus 信号与噪声 —— 所以这里宁可停, 也不静默继续。

    没有位深真值的后端 (ffmpeg / image_folder / 仿真: ``bit_depth`` 恒 ``None``)
    不参与校验: 它们的满量程按帧 dtype 兜底, 不存在「位深错了」这回事。

    返回:
        设备回读的位深; 该后端不报告位深时返回 ``None``。

    抛出:
        RuntimeError: 回读值 ≠ 请求值 (调用方拿到的位深不可信)。
    """
    reported = getattr(camera, "bit_depth", None)
    if reported is None:
        logger.warning(
            f"相机 {type(camera).__name__} 不报告位深 (bit_depth=None): "
            f"跳过 --bit-depth={int(requested)} 的校验, 满量程按帧 dtype 兜底"
        )
        return None
    actual = int(reported)
    if actual != int(requested):
        supported = getattr(camera, "supported_bit_depths", None)
        raise RuntimeError(
            f"相机位深与请求不符: 请求 {int(requested)} bit, 设备回读 {actual} bit。"
            f"满量程会按回读位深 ({(1 << actual) - 1}) 折算, 与本次运行假设的 "
            f"{(1 << int(requested)) - 1} 不是同一量纲; 继续下去饱和判据全错。"
            f"该后端位深档位: supported_bit_depths={supported} "
            "(拉流中替换 PixelFormat 不生效, 位深必须在开流前写好)。"
        )
    full_scale_value = (1 << actual) - 1
    logger.info(f"相机位深: {actual} bit (设备回读 = 请求值, 满量程 {full_scale_value})")
    return actual


def shoot(cam, slm, phase_panel: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """Display a panel phase and return the averaged far-field frame.

    Delegates to :func:`capture_settled` in the sweep probe, which owns the
    settle discipline. It settles on a *stability* criterion rather than a fixed
    wait: the panel was measured still relaxing more than a second after a large
    gray-map change, and an unsettled frame silently corrupts a single-shot sweep
    (a ramp sweep came out non-monotone purely for this reason).
    """
    frame = capture_settled(
        cam, slm, phase_panel, n_frames=args.frames, n_discard=args.discard,
        wait_time_s=args.settle_s, stable_tol=args.stable_tol,
        max_wait_s=args.max_wait_s,
    )
    if args.cam_type == "daheng":
        # The read-back guard exists because a real Daheng saturates and the
        # resulting metrics are meaningless above the session ceiling. That is
        # a property of the *optical path* (attenuation, laser power), not of
        # the camera type name: a stand-in / simulated camera reports whatever
        # it was told, so applying the ceiling there would reject perfectly
        # valid runs. Opt out via the ``is_mock`` marker. The ceiling is
        # resolved once per stage (env var, else an image probe) by
        # ``_resolve_exposure_ceiling`` and stashed on ``args``.
        if not getattr(cam, "is_mock", False):
            ceiling = getattr(args, "exposure_ceiling_ms", None)
            if ceiling is None:
                ceiling = configured_daheng_exposure_limit()
            if ceiling and not 0 < float(cam.exposure_time) <= ceiling:
                raise RuntimeError(
                    f"unsafe Daheng exposure readback: {cam.exposure_time} ms "
                    f"(ceiling {ceiling} ms)"
                )
        if is_saturated(frame, cam):
            raise RuntimeError("Daheng CCD saturated during sweep")
    return frame


def stage_collect(args: argparse.Namespace, out_dir: Path) -> None:
    """Capture phase-diverse records for the geometry solve."""
    probes: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    dframes: list[np.ndarray] = []
    vis = out_dir / "frames" / "collect"
    from ao_shaping.utils.io.file import Recorder

    # The preflight runs before any device is opened, so a bad focus.json
    # costs nothing.
    preflight = _build_focus_preflight(args, out_dir)

    recorder = Recorder(mark="peak", mode="min")
    with Santec(
        slm_number=args.slm_number, wavelength=args.slm_wavelength, video_mode=0
    ) as slm, create_camera(
        args.cam_type, args.cam_id, exposure_time_ms=0.02,
        bit_depth=args.bit_depth,
    ) as cam:
        if not getattr(cam, "is_mock", False):
            _verify_camera_bit_depth(cam, args.bit_depth)
        # reset_exposure_time takes milliseconds; passing us clamps to 1000 ms
        # and blows every frame out to full scale.
        if args.exposure_ms == 0:
            measure_flat_reference(cam, slm, n_frames=1)
        if args.cam_type == "daheng" and not getattr(cam, "is_mock", False):
            _resolve_exposure_ceiling(cam, args)
        else:
            if args.exposure_ms == 0:
                estimate = probe_exposure_ceiling_ms(
                    cam.reset_exposure_time,
                    lambda: np.asarray(cam.get_numpy_image(n_sample=2)),
                )
                args.exposure_ms = max(0.02, 0.5 * estimate.ceiling_ms)
            cam.reset_exposure_time(float(args.exposure_ms))
        flat = shoot(
            cam, slm, preflight.apply_to_panel_phase(np.zeros((PANEL_H, PANEL_W))), args
        )
        if args.save_frames:
            save_frame_png(vis / "flat_ccd.png", flat)
        cx, cy = zero_order_center(flat, refine=False)
        pupil = _pupil_center(args)
        logger.info(
            "[*] flat peak={:.0f}/{} camera 0-order=({},{})",
            flat.max(), full_scale(flat, cam), cx, cy,
        )
        logger.info(
            "[*] pupil on panel (x,y)={}  [panel centre ({},{})]  disc r={}px",
            pupil, PANEL_W // 2, PANEL_H // 2, args.collect_disc,
        )
        if flat.max() >= full_scale(flat, cam) * 0.98:
            logger.info("    WARNING: clipping; lower --exposure-ms")
        defocus = defocus_panel(args.defocus_rad, args.zernike_radius, pupil)
        logger.info(
            "[*] capturing TWO sets per probe: bare (geometry solve) and "
            "+{:+.3f} rad Noll-4 defocus over a radius-{} px disc "
            "(Step A ground truth, withheld from the model)",
            args.defocus_rad, args.zernike_radius,
        )
        for index in range(args.probes):
            phase = probe_phase(args.region, args.seed + index)
            base_panel = phase_to_panel(phase, args.collect_disc, pupil)
            # Bare set: the model prediction must match this one exactly, so no
            # aberration may be displayed here or the geometry solve is fitting
            # a model of a beam that does not exist.  (The focus compensation is
            # not an aberration: it is the bench's own defocus being undone,
            # so the model still only ever sees the probe phase.)
            display_panel = preflight.apply_to_panel_phase(base_panel)
            frame = shoot(cam, slm, display_panel, args)
            probes.append(phase)
            frames.append(crop_around_zero_order(frame, args.crop))
            # Defocus set: identical probe seed, plus a known aberration the
            # model never sees, so Step A has something to recover.
            dpanel = base_panel + defocus
            ddisplay = preflight.apply_to_panel_phase(dpanel)
            dframe = shoot(cam, slm, ddisplay, args)
            dframes.append(crop_around_zero_order(dframe, args.crop))
            tag = f"probe{index:02d}"
            for variant, panel_v, frame_v in (
                ("bare", display_panel, frame),
                ("defocus", ddisplay, dframe),
            ):
                pk, fw, rcx, rcy, rh = measure_spot(frame_v)
                recorder.append(
                    {
                        "peak": pk,
                        # save_recorder_debug_artifacts keys the output dict by
                        # `_epoch`, so it must be explicit; two records per probe.
                        RECORD_EPOCH: 2 * index + (0 if variant == "bare" else 1),
                        "probe": index,
                        # 0 = bare, 2 = +defocus; names in the sidecar.
                        "mode_id": 0 if variant == "bare" else 2,
                        "axis_id": 0,
                        "label": f"{tag}_{variant}",
                        "coefficient": 0.0 if variant == "bare" else args.defocus_rad,
                        "fwhm_px": fw,
                        "centroid_x": rcx,
                        "centroid_y": rcy,
                        "hollowness": rh,
                        "flat_peak": float(flat.max()),
                        "flat_core40": core_fraction(flat, int(cx), int(cy), 40.0),
                        RECORD_PHASE: np.asarray(panel_v, dtype=np.float32),
                        RECORD_IMAGE: np.asarray(frame_v, dtype=np.float32),
                    }
                )
            if args.save_frames:
                save_phase_png(vis / f"{tag}_phase_bare.png", display_panel)
                save_phase_png(vis / f"{tag}_phase_defocus.png", ddisplay)
                save_frame_png(vis / f"{tag}_ccd_bare.png", frame)
                save_frame_png(vis / f"{tag}_ccd_defocus.png", dframe)
            logger.info(
                "    probe {}/{}: bare peak={:.0f} defocus peak={:.0f} 0-order={}",
                index + 1, args.probes, frames[-1].max(), dframes[-1].max(),
                zero_order_center(frame, refine=False),
            )
    save_records(
        [
            CalibrationRecord(image=f, phase=p, label=f"probe{i}")
            for i, (p, f) in enumerate(zip(probes, frames, strict=True))
        ],
        out_dir / "calibration_records.npz",
    )
    save_records(
        [
            CalibrationRecord(image=f, phase=p, label=f"probe{i}")
            for i, (p, f) in enumerate(zip(probes, dframes, strict=True))
        ],
        out_dir / "defocus_records.npz",
    )
    (out_dir / "beam_offset.json").write_text(
        json.dumps(
            {
                "pupil_center_panel": list(pupil),
                "collect_disc": args.collect_disc,
                "camera_zero_order": [int(cx), int(cy)],
                "exposure_ms": args.exposure_ms,
            }
        ),
        encoding="utf-8",
    )
    logger.info("[*] saved {} bare records -> {}",
                len(frames), out_dir / "calibration_records.npz")
    logger.info("[*] saved {} defocus records -> {}",
                len(dframes), out_dir / "defocus_records.npz")
    if args.save_frames:
        logger.info("[*] saved phase + CCD images -> {}", vis)
    # Step A needs the model-side pupil phase (the probe alone, without the
    # injected defocus), which the geometry solve does not use.
    np.save(
        out_dir / "probe_phases.npy",
        np.stack([np.asarray(p, dtype=np.float32) for p in probes]),
    )
    logger.info("[*] saved model-side probe phases -> {}",
                out_dir / "probe_phases.npy")
    png = _save_recorder(
        recorder, args, "collect", "SLM phase-diverse probe records (bare + defocus)",
        extra={
            "n_probes": len(probes),
            "camera_zero_order": [int(cx), int(cy)],
            "mode_codes": {"bare": 0, "defocus": 2},
            "array_keys": ["_phase (displayed panel, radians)",
                           "_img (full CCD frame)"],
        },
    )
    logger.info("[*] saved recorder artefacts -> {}", png.parent)


#: Stable integer codes for the sweep modes, so the per-record pkl keeps the
#: provenance as numeric columns. ``save_recorder_debug_artifacts`` casts every
#: ``scalar_keys`` entry with ``float()`` and silently drops anything not
#: declared, so string columns cannot survive it; the name mapping goes into the
#: json sidecar instead (see ``_recorder_payload``).
SWEEP_MODE_CODES: dict[str, int] = {
    "flat": 0,
    "tilt": 1,
    "defocus": 2,
    "astig_x": 3,
    "astig_y": 4,
    "ramp": 5,
    "coma_x": 6,
    "coma_y": 7,
    "spherical": 8,
}
AXIS_CODES: dict[str, int] = {"": 0, "x": 1, "y": 2}


def _recorder_payload(
    args: argparse.Namespace, stage: str, extra: dict | None = None
) -> dict:
    """The ``.json`` sidecar describing a run, in the repo's standard shape."""
    payload = {
        "stage": stage,
        "bench": "Santec SLM-200 #1 22030108, 1920x1200, 2pi=993 @1064nm; "
        "Daheng MER2-507 2592x1944 @2.2um",
        "pupil_center_panel": list(_pupil_center(args)),
        "collect_disc": args.collect_disc,
        "zernike_radius": args.zernike_radius,
        "defocus_rad": args.defocus_rad,
        "exposure_ms": args.exposure_ms,
        "frames_per_point": args.frames,
        "slm_number": args.slm_number,
        "slm_wavelength": args.slm_wavelength,
        "cam_type": args.cam_type,
        "cam_id": args.cam_id,
        "region": args.region,
        "far_field_size": args.far_field_size,
        "method": args.method,
        "note": "panel<->camera axes are swapped 90 deg on this bench; the camera "
        "0-order is NOT a panel coordinate",
        "mode_codes": SWEEP_MODE_CODES,
        "axis_codes": AXIS_CODES,
    }
    if extra:
        payload.update(extra)
    return payload


def _save_recorder(
    recorder,
    args: argparse.Namespace,
    stage: str,
    title: str,
    extra: dict | None = None,
):
    """Persist a :class:`Recorder` in the repo's standard debug-artefact shape.

    Writes ``data/debug/<prefix>_<ts>/{recorder_<ts>.pkl, .json, .png}``. The pkl is
    a plain ``{epoch: record}`` dict, which is the form every report generator
    under ``scripts/generate_*_report.py`` already knows how to read, so a hardware
    sweep can be re-rendered offline without re-running the bench.
    """
    from ao_shaping.utils.io.file import save_recorder_debug_artifacts

    return save_recorder_debug_artifacts(
        recorder,
        root_dir=str(ROOT / "data"),
        subdir_prefix=f"model_in_loop_hw_{stage}",
        scalar_keys=(
            "coefficient", "fwhm_px", "centroid_x", "centroid_y", "peak",
            "hollowness", "flat_peak", "flat_core40", "mode_id", "axis_id",
            "probe", "shift_x", "shift_y", "shift_corr",
        ),
        img_keys=("_img", "_phase"),
        json_payload=_recorder_payload(args, stage, extra),
        title=title,
    )


def stage_sweep(args: argparse.Namespace, out_dir: Path) -> None:
    """Capture a smooth Zernike tilt + defocus sweep for the sweep calibration.

    Replaces the speckle route, which cannot work on this bench: the panel's
    effective phase resolution is far coarser than one pixel, so a random pupil
    phase leaves the far field a single tight focus and there is no speckle to
    correlate. Smooth modes *do* produce a measurable response, and a tilt sweep
    fixes the far-field scale with no assumption about f, pitch or pixel size.
    """
    from ao_shaping.optimizer.wfless.model_in_loop_shaping import SweepRecord
    from ao_shaping.utils.io.file import Recorder

    pupil = _pupil_center(args)
    vis = out_dir / "frames" / "sweep"
    tilt_axis = [(1, 1), (1, -1)]  # (n, m) for the two tilts
    points: list[SweepRecord] = []
    recorder = Recorder(mark="peak", mode="min")
    flat_peak = float("nan")
    flat_core = float("nan")
    flat_frame: np.ndarray | None = None

    # The preflight runs before any device is opened, so a bad focus.json
    # costs nothing.  The sweep measures the *bench as it is actually used*,
    # so the compensation has to be on the panel for every point.
    preflight = _build_focus_preflight(args, out_dir)

    with Santec(
        slm_number=args.slm_number, wavelength=args.slm_wavelength, video_mode=0
    ) as slm, create_camera(
        args.cam_type, args.cam_id, exposure_time_ms=0.02,
        bit_depth=args.bit_depth,
    ) as cam:
        if not getattr(cam, "is_mock", False):
            _verify_camera_bit_depth(cam, args.bit_depth)
        if args.exposure_ms == 0:
            measure_flat_reference(cam, slm, n_frames=1)
        if args.cam_type == "daheng" and not getattr(cam, "is_mock", False):
            _resolve_exposure_ceiling(cam, args)
        else:
            if args.exposure_ms == 0:
                estimate = probe_exposure_ceiling_ms(
                    cam.reset_exposure_time,
                    lambda: np.asarray(cam.get_numpy_image(n_sample=2)),
                )
                args.exposure_ms = max(0.02, 0.5 * estimate.ceiling_ms)
            cam.reset_exposure_time(float(args.exposure_ms))

        def acquire(mode: str, coeff: float, axis: str, tag: str) -> None:
            nonlocal flat_peak, flat_core, flat_frame
            if mode == "flat":
                panel = np.zeros((PANEL_H, PANEL_W))
            else:
                if mode == "tilt":
                    nm = tilt_axis[0] if axis == "x" else tilt_axis[1]
                elif mode == "defocus":
                    nm = (2, 0)
                else:
                    nm = {
                        "astig_x": (2, -2), "astig_y": (2, 2),
                        "coma_x": (3, -1), "coma_y": (3, 1),
                        "spherical": (4, 0),
                    }[mode]
                panel = zernike_panel({nm: float(coeff)}, args.zernike_radius, pupil)
            panel = preflight.apply_to_panel_phase(panel)
            frame = shoot(cam, slm, panel, args)
            peak, fwhm, cx, cy, hollow = measure_spot(frame)
            if mode == "flat":
                flat_peak = peak
                flat_core = core_fraction(frame, cx, cy, 40.0)
                flat_frame = frame
            points.append(
                SweepRecord(
                    label=tag, mode=mode, coefficient=float(coeff), axis=axis,
                    fwhm_px=fwhm, centroid_x=cx, centroid_y=cy, peak=peak,
                    hollowness=hollow,
                )
            )
            recorder.append(
                {
                    # `peak` is the Recorder mark (mode="min"), so a run can be
                    # ranked by "sharpest focus" without re-reading the arrays.
                    "peak": peak,
                    # save_recorder_debug_artifacts keys the output dict by
                    # `_epoch` (Recorder.append only sets `_id`), so it must be
                    # explicit -- this is the index into the sweep order.
                    RECORD_EPOCH: len(points) - 1,
                    # Provenance as numeric columns; names live in the sidecar.
                    "mode_id": SWEEP_MODE_CODES[mode],
                    "axis_id": AXIS_CODES[axis],
                    "label": tag,
                    "coefficient": float(coeff),
                    "fwhm_px": fwhm,
                    "centroid_x": cx,
                    "centroid_y": cy,
                    "hollowness": hollow,
                    "flat_peak": flat_peak,
                    "flat_core40": flat_core,
                    # Raw process data: the displayed panel phase (radians) and
                    # the CCD frame it produced.
                    RECORD_PHASE: np.asarray(panel, dtype=np.float32),
                    RECORD_IMAGE: np.asarray(frame, dtype=np.float32),
                }
            )
            if args.save_frames:
                save_phase_png(vis / f"{tag}_phase.png", panel)
                save_frame_png(vis / f"{tag}_ccd.png", frame)
            logger.info(
                "    {:<16} peak={:>6.0f} fwhm={:>6.1f}px "
                "hollow={:>4.2f} c=({:7.1f},{:7.1f})",
                tag, peak, fwhm, hollow, cx, cy,
            )

        # Flat FIRST: the panel retains the previous run's pattern, so a "flat"
        # read before any write is really the last speckle frame.
        logger.info("[*] flat reference")
        acquire("flat", 0.0, "", "flat")

        # Ramp sweep -- the authoritative focal-scale measurement. A 2*pi phase
        # ramp over P panel px, applied across the WHOLE panel, moves the spot by
        # S/P camera px and the spot stays a single lobe at any amplitude. A
        # Zernike tilt of the equivalent coefficient does not behave the same
        # (measured 3x too small above ~1.5 rad), so this is a real ramp, not an
        # equivalent tilt.
        for axis in ("x", "y"):
            for period in args.sweep_ramps:
                panel = ramp_panel(
                    int(period), 1 if axis == "x" else 0, (PANEL_H, PANEL_W)
                )
                panel = preflight.apply_to_panel_phase(panel)
                frame = shoot(cam, slm, panel, args)
                pk, fw, rcx, rcy, rh = measure_spot(frame)
                points.append(
                    SweepRecord(
                        label=f"ramp{axis}{period}", mode="ramp",
                        coefficient=float(period), axis=axis, fwhm_px=fw,
                        centroid_x=rcx, centroid_y=rcy, peak=pk, hollowness=rh,
                    )
                )
                recorder.append(
                    {
                        "peak": pk,
                        RECORD_EPOCH: len(points) - 1,
                        "mode_id": SWEEP_MODE_CODES["ramp"],
                        "axis_id": AXIS_CODES[axis],
                        "coefficient": float(period),
                        "fwhm_px": fw,
                        "centroid_x": rcx,
                        "centroid_y": rcy,
                        "hollowness": rh,
                        "flat_peak": flat_peak,
                        "flat_core40": flat_core,
                        RECORD_PHASE: np.asarray(panel, dtype=np.float32),
                        RECORD_IMAGE: np.asarray(frame, dtype=np.float32),
                    }
                )
                logger.info(
                    "    ramp {} P={:>5}px  peak={:>6.0f} "
                    "fwhm={:>6.1f}px c=({:7.1f},{:7.1f})",
                    axis, period, pk, fw, rcx, rcy,
                )
        for axis in ("x", "y"):
            # ABBA interleave: A B B A around each point, so slow intensity drift
            # (the reason the two tilt axes disagreed by 11% at +/-1 rad) cancels
            # instead of biasing one side of the sweep.
            for coeff in args.sweep_tilt:
                seq = [coeff, -coeff, -coeff, coeff] if args.sweep_repeats >= 2 else [coeff]
                logger.info("[*] tilt {} = {:+.3f} rad (x{})", axis, coeff, len(seq))
                spots = []
                for k, c in enumerate(seq):
                    nm = tilt_axis[0] if axis == "x" else tilt_axis[1]
                    panel = zernike_panel({nm: float(c)}, args.zernike_radius, pupil)
                    panel = preflight.apply_to_panel_phase(panel)
                    frame = shoot(cam, slm, panel, args)
                    _pk, _fw, rcx, rcy, _rh = measure_spot(frame)
                    # Phase correlation against the flat reference: immune to the
                    # spot deforming, unlike the centroid.
                    if flat_frame is not None:
                        sdy, sdx, scorr = estimate_shift(flat_frame, frame)
                    else:
                        sdy = sdx = scorr = float("nan")
                    spots.append((rcx, rcy))
                    points.append(
                        SweepRecord(
                            label=f"tilt{axis}{c:+.2f}#{k}", mode="tilt",
                            coefficient=float(c), axis=axis, fwhm_px=_fw,
                            centroid_x=rcx, centroid_y=rcy, peak=_pk, hollowness=_rh,
                            shift_x=sdx, shift_y=sdy, shift_corr=scorr,
                        )
                    )
                    recorder.append(
                        {
                            "peak": _pk,
                            RECORD_EPOCH: len(points) - 1,
                            "mode_id": SWEEP_MODE_CODES["tilt"],
                            "axis_id": AXIS_CODES[axis],
                            "coefficient": float(c),
                            "fwhm_px": _fw,
                            "centroid_x": rcx,
                            "centroid_y": rcy,
                            "hollowness": _rh,
                            "shift_x": sdx,
                            "shift_y": sdy,
                            "shift_corr": scorr,
                            "flat_peak": flat_peak,
                            "flat_core40": flat_core,
                            RECORD_PHASE: np.asarray(panel, dtype=np.float32),
                            RECORD_IMAGE: np.asarray(frame, dtype=np.float32),
                        }
                    )
                    if args.save_frames:
                        tag = f"tilt{axis}{c:+.2f}_{k}"
                        save_phase_png(vis / f"{tag}_phase.png", panel)
                        save_frame_png(vis / f"{tag}_ccd.png", frame)
                mcx = float(np.mean([s[0] for s in spots]))
                mcy = float(np.mean([s[1] for s in spots]))
                logger.info(
                    "    tilt {} {:+.3f} mean c=({:7.1f},{:7.1f}) "
                    "spread={:.2f}px "
                    "shift=({:+.2f},{:+.2f}) "
                    "corr={:.3f}",
                    axis, coeff, mcx, mcy,
                    max(abs(s[0] - mcx) for s in spots),
                    np.nanmean([p.shift_x for p in points if p.axis == axis]),
                    np.nanmean([p.shift_y for p in points if p.axis == axis]),
                    np.nanmean([p.shift_corr for p in points if p.axis == axis]),
                )
        for coeff in args.sweep_defocus:
            logger.info("[*] defocus = {:+.3f} rad", coeff)
            acquire("defocus", coeff, "", f"defocus{coeff:+.2f}")
        for mode in ("astig_x", "astig_y"):
            for coeff in args.sweep_astig:
                logger.info("[*] {} = {:+.3f} rad", mode, coeff)
                acquire(mode, coeff, "", f"{mode}{coeff:+.2f}")
        for mode, coeffs in (
            ("coma_x", args.sweep_coma), ("coma_y", args.sweep_coma),
            ("spherical", args.sweep_spherical),
        ):
            for coeff in coeffs:
                logger.info("[*] {} = {:+.3f} rad", mode, coeff)
                acquire(mode, coeff, "", f"{mode}{coeff:+.2f}")

    np.savez_compressed(
        out_dir / "sweep_records.npz",
        label=np.array([p.label for p in points]),
        mode=np.array([p.mode for p in points]),
        axis=np.array([p.axis for p in points]),
        coefficient=np.array([p.coefficient for p in points]),
        fwhm_px=np.array([p.fwhm_px for p in points]),
        centroid_x=np.array([p.centroid_x for p in points]),
        centroid_y=np.array([p.centroid_y for p in points]),
        peak=np.array([p.peak for p in points]),
        hollowness=np.array([p.hollowness for p in points]),
        shift_x=np.array([p.shift_x for p in points]),
        shift_y=np.array([p.shift_y for p in points]),
        shift_corr=np.array([p.shift_corr for p in points]),
        # Provenance the fit needs, so a later `--stage calibrate` cannot
        # silently substitute its own defaults (it used to: a 200 px default
        # against a sweep run at 450 px made the physical check read "1.6 mm").
        zernike_radius=np.array(args.zernike_radius),
        collect_disc=np.array(args.collect_disc),
        pupil_center=np.array(_pupil_center(args)),
    )
    logger.info("[*] saved {} sweep points -> {}",
                len(points), out_dir / "sweep_records.npz")
    if args.save_frames:
        logger.info("[*] saved phase + CCD images -> {}", vis)
    # Standard debug artefacts, so the run can be re-rendered offline by the
    # report generators without re-running the bench.
    png = _save_recorder(
        recorder, args, "sweep", "SLM smooth-Zernike sweep (tilt/defocus/astig)",
        extra={
            "n_points": len(points),
            "sweep_tilt_rad": list(args.sweep_tilt),
            "sweep_defocus_rad": list(args.sweep_defocus),
            "sweep_astig_rad": list(args.sweep_astig),
            "sweep_ramps_panel_px": list(args.sweep_ramps),
            "sweep_coma_rad": list(args.sweep_coma),
            "sweep_spherical_rad": list(args.sweep_spherical),
            "array_keys": ["_phase (displayed panel, radians)",
                           "_img (CCD frame)"],
        },
    )
    logger.info("[*] saved recorder artefacts -> {}", png.parent)


def stage_calibrate_sweep(args: argparse.Namespace, out_dir: Path) -> BenchGeometry:
    """Solve the geometry from the tilt + defocus sweep."""
    from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
        SweepRecord,
        calibrate_bench_geometry_from_sweep,
    )

    path = out_dir / "sweep_records.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run --stage sweep first")
    d = np.load(path, allow_pickle=False)
    # Provenance from the sweep that was actually run, not this command's
    # defaults: the physical aperture check is only meaningful against the radius
    # the Zernike modes were built on.
    sweep_radius = int(d["zernike_radius"]) if "zernike_radius" in d else args.zernike_radius
    sweep_disc = int(d["collect_disc"]) if "collect_disc" in d else args.collect_disc
    if sweep_radius != args.zernike_radius or sweep_disc != args.collect_disc:
        logger.info(
            "    NOTE: sweep was run with zernike_radius={}, "
            "collect_disc={}; this command has "
            "{}/{}. Using the sweep's values.",
            sweep_radius, sweep_disc, args.zernike_radius, args.collect_disc,
        )
    records = [
        SweepRecord(
            label=str(d["label"][i]), mode=str(d["mode"][i]),
            coefficient=float(d["coefficient"][i]), axis=str(d["axis"][i]),
            fwhm_px=float(d["fwhm_px"][i]), centroid_x=float(d["centroid_x"][i]),
            centroid_y=float(d["centroid_y"][i]), peak=float(d["peak"][i]),
            hollowness=float(d["hollowness"][i]) if "hollowness" in d else 1.0,
            shift_x=float(d["shift_x"][i]) if "shift_x" in d else float("nan"),
            shift_y=float(d["shift_y"][i]) if "shift_y" in d else float("nan"),
            shift_corr=float(d["shift_corr"][i]) if "shift_corr" in d else float("nan"),
        )
        for i in range(len(d["label"]))
    ]
    dropped_modes: dict[str, str] = {}
    geo = calibrate_bench_geometry_from_sweep(
        records,
        region=args.region,
        far_field_size=args.far_field_size,
        model_to_panel=2.0 * sweep_disc / args.region,
        # Which swept modes had no usable width response, and why. The
        # calibration drops them from the fit; without this record the run
        # looks like it calibrated cleanly even when a whole mode was noise.
        dropped=dropped_modes,
        # Physical cross-check on the tilt slope: the measured shift per radian
        # of Zernike tilt must be consistent with the illuminated aperture, or the
        # spot has deformed and the measurement is worthless.
        #
        # A measured illumination radius wins over ``sweep_radius``: the Zernike
        # radius is what the modes were *built* on, not what is actually lit, and
        # both focal-scale routes scale with this number -- so an unmeasured value
        # here is what makes them disagree. See
        # ``--illumination-radius-px``.
        aperture_m=(
            args.illumination_radius_px
            if args.illumination_radius_px > 0
            else sweep_radius
        )
        * SLM_PITCH_M,
    )
    if dropped_modes:
        logger.info(
            "  swept modes with no usable width response (dropped from the "
            "fit): {}",
            ", ".join(f"{m} ({r})" for m, r in sorted(dropped_modes.items())),
        )
    if args.illumination_radius_px > 0:
        logger.info(
            "  aperture_m from the MEASURED illumination radius {:.0f} px "
            "(sweep's constructed Zernike radius was {:.0f} px)",
            args.illumination_radius_px, sweep_radius,
        )
    (out_dir / "bench_geometry.json").write_text(geometry_to_json(geo), encoding="utf-8")
    logger.info("{}", json.dumps(asdict(geo), indent=2))
    logger.info("  notes: {}", geo.calibration_notes)
    return geo


def stage_calibrate(args: argparse.Namespace, out_dir: Path) -> BenchGeometry:
    """Solve the bench geometry from the captured records."""
    path = out_dir / "calibration_records.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run --stage collect first")
    records = load_records(path)
    logger.info("[*] calibrating on {} records", len(records))
    geo = calibrate_bench_geometry(
        records,
        region=args.region,
        far_field_size=args.far_field_size,
        # The probes were displayed over a 2 x collect_disc box, so the model
        # grid samples the pupil at (2*collect_disc/region) x the SLM pitch.
        # Omitting this makes the modelled aperture 3.5x too small physically.
        panel_span_px=2.0 * args.collect_disc,
    )
    (out_dir / "bench_geometry.json").write_text(geometry_to_json(geo), encoding="utf-8")
    logger.info("{}", json.dumps(asdict(geo), indent=2))
    if geo.correlation < 0.75:
        logger.info(
            "    NOTE: correlation < 0.75 -- the pupil phase probably did not vary"
        )
        logger.info(
            "    across the illuminated area, so this geometry is NOT usable."
        )
    return geo


def stage_fit(args: argparse.Namespace, out_dir: Path) -> None:
    """Run Step A on the real captures and score it against the injected defocus.

    This is the validation that was impossible on an aberration-free bench: the
    displayed phase carries a known Noll-4 defocus that the model never sees, so
    the recovered coefficient is a true ground-truth comparison.
    """
    # The images must come from the DEFOCUS set: the bare set is what the
    # geometry solve consumed, and it contains no aberration to recover.
    rec_path = out_dir / "defocus_records.npz"
    probe_path = out_dir / "probe_phases.npy"
    geo_path = out_dir / "bench_geometry.json"
    for path in (rec_path, probe_path, geo_path):
        if not path.exists():
            raise SystemExit(f"missing {path}; run --stage collect/calibrate first")
    records = load_records(rec_path)
    probes = np.load(probe_path)
    geo = geometry_from_json(geo_path.read_text(encoding="utf-8"))
    logger.info("[*] Step A on {} real captures, injected defocus {:+.3f} rad",
                len(records), args.defocus_rad)

    fit_records = [
        CalibrationRecord(
            image=r.image, phase=np.asarray(probes[i], dtype=np.float64), label=r.label
        )
        for i, r in enumerate(records)
    ]
    result = calibrate_shared_aberration(
        fit_records, region=geo.region, n_orders=args.n_orders,
        epochs=args.fit_epochs, lr=args.fit_lr, seed=args.seed,
        far_field_size=geo.far_field_size,
    )
    noll = 4  # (2,0) defocus
    recovered = float(result.coefficients[noll - 1])
    logger.info("  source={}  records={}  steps={}",
                result.source, result.n_records, result.iterations)
    logger.info("  injected Noll 4 : {:+.4f} rad", args.defocus_rad)
    logger.info("  recovered Noll 4: {:+.4f} rad   error {:.4f} rad",
                recovered, abs(recovered - args.defocus_rad))
    others = np.delete(result.coefficients, noll - 1)
    logger.info("  ||other modes|| = {:.4f} rad (max |c| {:.4f})",
                float(np.linalg.norm(others)), float(np.abs(others).max()))
    if result.loss_history:
        logger.info("  loss {:.4e} -> {:.4e}",
                    result.loss_history[0], result.loss_history[-1])
    else:
        logger.info("  no loss history")
    (out_dir / "step_a_fit.json").write_text(
        json.dumps(
            {
                "injected_defocus_rad": args.defocus_rad,
                "recovered_defocus_rad": recovered,
                "error_rad": abs(recovered - args.defocus_rad),
                "n_records": result.n_records,
                "iterations": result.iterations,
                "other_modes_rms": float(np.sqrt(np.mean(others**2))),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    verdict = "RECOVERED" if abs(recovered - args.defocus_rad) < 0.3 else "NOT RECOVERED"
    logger.info("  VERDICT: {} (tolerance 0.3 rad)", verdict)


# ---------------------------------------------------------------------------
# Retest preflight (offline, never opens a device)
# ---------------------------------------------------------------------------
# The retest checklist (docs/dev/pupil_b_retest_checklist_20261203.md) names one
# selected Step B point and a cooldown on SLM #1. Both are checked here before a
# run may open anything: the offline budget sweep already picked the point, and
# a held lock or a still-cold panel is not something the run can recover from
# once the devices are open.
#
# Every probe in this block is read-only. `.lock` files are inspected through
# `DeviceLock.holder()`, which reads the metadata region and never acquires,
# rewrites or deletes the lock (a held lock must be released by its owner).
RETEST_SELECTED_ITERATIONS = 150
RETEST_SELECTED_TARGET_CAM_PX = 40.0
RETEST_SELECTED_WEIGHTS: tuple[float, float] = (0.2, 0.8)
#: Checklist §2: SLM #1 must have been released for at least this long.
DEFAULT_COOLDOWN_S = 220.0
PREFLIGHT_SCHEMA = "model-in-loop-hw/preflight-check/v1"
_RELEASED_KEYS = ("released_utc", "released_at_utc", "released_at", "last_released_at")


def _utc_now_iso() -> str:
    """Current UTC time as a compact ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_timestamp(value: object) -> float | None:
    """ISO 8601 text or epoch seconds to Unix seconds; ``None`` when unusable."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return None
    if moment.tzinfo is None:
        # Evidence files from other tools are sometimes naive UTC.
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    """Read a JSON object, or ``None`` when the file is absent/unreadable."""
    try:
        # utf-8-sig: evidence files written on Windows often carry a BOM.
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _release_epoch(data: dict[str, Any]) -> float | None:
    """Last release time in a lock evidence document, or ``None``."""
    for blob in (data.get("lock"), data.get("occupancy"), data):
        if not isinstance(blob, dict):
            continue
        for key in _RELEASED_KEYS:
            if key in blob:
                stamp = _parse_timestamp(blob[key])
                if stamp is not None:
                    return stamp
    return None


def _pid_is_alive(pid: int) -> bool:
    """Delegates to the shared mutex helper (conservative when unknowable)."""
    try:
        from ao_shaping.tools.kernels.device_mutex import pid_alive
    except Exception:  # pragma: no cover - import guard
        return True
    return bool(pid_alive(int(pid)))


def _lock_holder(path: Path) -> dict[str, Any] | None:
    """Holder of a DeviceLock file, read without acquiring it."""
    try:
        from ao_shaping.tools.kernels.device_mutex import DeviceLock
    except Exception:  # pragma: no cover - import guard
        return None
    try:
        holder = DeviceLock(path).holder()
    except Exception:  # pragma: no cover - a corrupt lock is handled as unknown
        return None
    if holder is None:
        return None
    return {
        "pid": int(holder.pid),
        "cmdline": holder.cmdline,
        "acquired_at": holder.acquired_at,
    }


def _inspect_lock_evidence(path: Path) -> dict[str, Any]:
    """Whether a lock/evidence file is held, plus its last release time.

    Two shapes are handled:
    * JSON evidence (``device_lock.json``, ``optical_path_record.json``, a
      hand-written ``.device.lock``) -- ``held`` flag or a live holder pid and
      no release timestamp means still occupied.
    * A raw ``DeviceLock`` file (mutex byte first, JSON metadata after it) --
      parsed by ``DeviceLock.holder()`` so the mutex byte is not mistaken for
      corruption.
    """
    evidence: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "held": False,
        "holder": None,
        "released_epoch": None,
    }
    if not evidence["exists"]:
        return evidence
    data = _read_json_dict(path)
    if data is not None:
        evidence["released_epoch"] = _release_epoch(data)
        lock = data.get("lock") if isinstance(data.get("lock"), dict) else data
        pid = lock.get("pid")
        if evidence["released_epoch"] is None:
            if lock.get("held") is True:
                evidence["held"] = True
            elif isinstance(pid, int) and pid > 0 and _pid_is_alive(pid):
                evidence["held"] = True
            if evidence["held"]:
                evidence["holder"] = {
                    "pid": pid,
                    "cmdline": str(lock.get("cmdline", "")),
                    "acquired_at": lock.get("acquired_utc") or lock.get("acquired_at"),
                }
        return evidence
    if path.suffix == ".lock":
        holder = _lock_holder(path)
        if holder is not None:
            evidence["held"] = True
            evidence["holder"] = holder
    return evidence


def preflight_lock_paths(args: argparse.Namespace, out_dir: Path) -> list[Path]:
    """Lock/evidence files inspected for the cooldown check (deduplicated)."""
    candidates = [
        out_dir / "device_lock.json",
        out_dir / "optical_path_record.json",
        out_dir / ".device.lock",
        ROOT / ".device.lock",
        ROOT / "device_lock.json",
        ROOT / "bench.lock",
    ]
    extra = getattr(args, "preflight_lock", None)
    if extra:
        candidates.insert(0, Path(extra))
    try:
        from ao_shaping.tools.kernels.device_mutex import default_lock_path
        candidates.append(default_lock_path("bench"))
    except Exception:  # pragma: no cover - import guard
        pass
    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path.expanduser().resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _check(
    check_id: str, verdict: str, detail: str, evidence: dict[str, Any] | None = None
) -> dict[str, Any]:
    """One preflight entry: stable id, verdict, human detail, machine evidence."""
    return {
        "id": check_id,
        "verdict": verdict,
        "detail": detail,
        "evidence": evidence or {},
    }


def _geometry_check(
    geo: Any, geo_path: Path, args: argparse.Namespace, *, mismatch_verdict: str
) -> list[dict[str, Any]]:
    """bench_geometry.json presence and agreement with the CLI run path."""
    if geo is None:
        return [_check(
            "bench_geometry", "FAIL",
            f"missing or unreadable {geo_path}; run --stage calibrate first "
            "(no device was opened)",
            {"path": str(geo_path), "exists": geo_path.exists()},
        )]
    panel_disc = int(geo.panel_disc_radius)
    collect_disc = int(getattr(args, "collect_disc", panel_disc))
    zernike_radius = int(getattr(args, "zernike_radius", panel_disc))
    region = int(getattr(args, "region", geo.region))
    far_field_size = int(getattr(args, "far_field_size", geo.far_field_size))
    illumination = float(getattr(args, "illumination_radius_px", 0.0))
    aperture = getattr(geo, "aperture_radius_panel_px", None)

    mismatches: list[str] = []
    if collect_disc != panel_disc:
        mismatches.append(f"--collect-disc {collect_disc} != panel_disc_radius {panel_disc}")
    if zernike_radius != panel_disc:
        mismatches.append(f"--zernike-radius {zernike_radius} != panel_disc_radius {panel_disc}")
    if illumination > 0 and abs(illumination - panel_disc) > 1.0:
        mismatches.append(
            f"--illumination-radius-px {illumination:g} != panel_disc_radius {panel_disc}"
        )
    expected_span = 2 * panel_disc
    if abs(float(geo.beam_waist_panel_px) - expected_span) > 0.01 * expected_span:
        mismatches.append(
            f"beam_waist_panel_px {float(geo.beam_waist_panel_px):g} != 2*R "
            f"({expected_span}); run-path span is not {expected_span}"
        )
    if aperture is not None and float(aperture) > 0 and abs(float(aperture) - panel_disc) > 1.0:
        mismatches.append(
            f"aperture_radius_panel_px {float(aperture):g} != panel_disc_radius {panel_disc}"
        )
    if region != int(geo.region):
        mismatches.append(f"--region {region} != geometry region {int(geo.region)}")
    if far_field_size != int(geo.far_field_size):
        mismatches.append(
            f"--far-field-size {far_field_size} != geometry far_field_size "
            f"{int(geo.far_field_size)}"
        )
    evidence = {
        "path": str(geo_path),
        "panel_disc_radius": panel_disc,
        "span_px": expected_span,
        "region": int(geo.region),
        "far_field_size": int(geo.far_field_size),
        "mismatches": mismatches,
    }
    if mismatches:
        return [_check(
            "run_path_consistency", mismatch_verdict,
            "; ".join(mismatches), evidence,
        )]
    return [_check(
        "run_path_consistency", "PASS",
        f"R={panel_disc} span={expected_span} region={int(geo.region)} "
        f"far_field_size={int(geo.far_field_size)} match the CLI run path",
        evidence,
    )]


def _weight_check(args: argparse.Namespace) -> dict[str, Any]:
    """CLI weight convention: both weights in (0, 1] and summing to 1."""
    # Same getattr fallbacks as stage_shape, so the offline shortloop caller
    # (a SimpleNamespace without weight fields) stays valid.
    w_u = float(getattr(args, "weight_uniformity", 0.4))
    w_e = float(getattr(args, "weight_efficiency", 0.6))
    valid = (
        0.0 < w_u <= 1.0
        and 0.0 < w_e <= 1.0
        and abs(w_u + w_e - 1.0) <= 1e-6
    )
    evidence = {"weight_uniformity": w_u, "weight_efficiency": w_e, "sum": w_u + w_e}
    detail = (
        f"w_uniformity={w_u:g} w_efficiency={w_e:g}"
        if valid
        else f"w_uniformity={w_u:g} w_efficiency={w_e:g} must both be in (0, 1] "
        "and sum to 1"
    )
    return _check("weights", "PASS" if valid else "FAIL", detail, evidence)


def _budget_check(args: argparse.Namespace) -> dict[str, Any]:
    """The retest point chosen by the offline budget sweep, else a warning."""
    iterations = int(getattr(args, "shape_iterations", RETEST_SELECTED_ITERATIONS))
    target = float(getattr(args, "target_cam_px", RETEST_SELECTED_TARGET_CAM_PX))
    w_u = float(getattr(args, "weight_uniformity", 0.4))
    w_e = float(getattr(args, "weight_efficiency", 0.6))
    selected = (
        iterations == RETEST_SELECTED_ITERATIONS
        and abs(target - RETEST_SELECTED_TARGET_CAM_PX) <= 1e-9
        and abs(w_u - RETEST_SELECTED_WEIGHTS[0]) <= 1e-9
        and abs(w_e - RETEST_SELECTED_WEIGHTS[1]) <= 1e-9
    )
    evidence = {
        "shape_iterations": iterations,
        "target_cam_px": target,
        "weight_uniformity": w_u,
        "weight_efficiency": w_e,
        "selected": {
            "shape_iterations": RETEST_SELECTED_ITERATIONS,
            "target_cam_px": RETEST_SELECTED_TARGET_CAM_PX,
            "weights": list(RETEST_SELECTED_WEIGHTS),
        },
    }
    if selected:
        return _check(
            "budget_point", "PASS",
            "150 steps + 0.2/0.8 + target 40 px is the offline-selected retest "
            "point (EE 0.00589, +32% over 0.4/0.6)",
            evidence,
        )
    return _check(
        "budget_point", "WARN",
        f"steps={iterations} target={target:g} px weights={w_u:g}/{w_e:g} is "
        "not the offline-selected retest point (150, 40, 0.2/0.8); allowed but "
        "its EE/cv is not the measured one",
        evidence,
    )


def _cooldown_check(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    """Refuse to run while the bench lock is held or SLM #1 is still cooling."""
    cooldown_s = float(getattr(args, "cooldown_s", DEFAULT_COOLDOWN_S))
    now = time.time()
    sources = [_inspect_lock_evidence(p) for p in preflight_lock_paths(args, out_dir)]
    evidence = {
        "cooldown_s": cooldown_s,
        "now_utc": _utc_now_iso(),
        "sources": sources,
    }
    held = [source for source in sources if source["held"]]
    if held:
        owner = ", ".join(
            f"{source['path']} ({source['holder']})" for source in held
        )
        return _check(
            "device_cooldown", "FAIL",
            f"device lock is held: {owner}; abort without killing the holder "
            "or bypassing the lock",
            evidence,
        )
    released = [
        source["released_epoch"]
        for source in sources
        if source["released_epoch"] is not None
    ]
    if not released:
        return _check(
            "device_cooldown", "PASS",
            "no lock/evidence file present; treated as idle (nothing to cool down)",
            evidence,
        )
    last = max(released)
    age_s = now - last
    released_utc = datetime.fromtimestamp(last, timezone.utc).isoformat(timespec="seconds")
    evidence["last_released_utc"] = released_utc
    evidence["age_s"] = round(age_s, 1)
    if age_s >= cooldown_s:
        return _check(
            "device_cooldown", "PASS",
            f"last release {released_utc}, {age_s:.0f} s ago >= {cooldown_s:g} s",
            evidence,
        )
    return _check(
        "device_cooldown", "FAIL",
        f"last release {released_utc}, only {age_s:.0f} s ago < {cooldown_s:g} s; "
        f"wait {cooldown_s - age_s:.0f} s before opening SLM #1",
        evidence,
    )


def _pupil_check(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    """Cross-check --pupil-center against the coordinates stage_shape will read."""
    path = out_dir / "beam_offset.json"
    evidence: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return _check(
            "pupil_center", "PASS",
            "no beam_offset.json; --pupil-center is used as given",
            evidence,
        )
    try:
        wanted = list(_pupil_center(args))
    except SystemExit as exc:
        return _check(
            "pupil_center", "FAIL", f"--pupil-center is malformed: {exc}", evidence
        )
    recorded = (_read_json_dict(path) or {}).get("pupil_center_panel")
    evidence["requested"] = wanted
    evidence["beam_offset_recorded"] = recorded
    if recorded == wanted:
        return _check(
            "pupil_center", "PASS",
            f"--pupil-center {wanted[0]},{wanted[1]} matches beam_offset.json",
            evidence,
        )
    return _check(
        "pupil_center", "WARN",
        f"--pupil-center {wanted[0]},{wanted[1]} differs from the collect run's "
        f"{recorded}; the geometry solve used the latter",
        evidence,
    )


def occupancy_summary(args: argparse.Namespace) -> str:
    """What a real `--stage shape` run costs the bench, in one line."""
    frames = int(getattr(args, "frames", 3))
    discard = int(getattr(args, "discard", 3))
    max_wait_s = float(getattr(args, "max_wait_s", 6.0))
    cooldown_s = float(getattr(args, "cooldown_s", DEFAULT_COOLDOWN_S))
    return (
        "SLM #1 shoot ×2（before/shaped），窗口数秒"
        f"（frames={frames} discard={discard}，settle ≤ {max_wait_s:g} s/帧）；"
        f"冷却 ≥ {cooldown_s:g} s；plan-only 不打开任何设备"
    )


def _fmt_num(value: object) -> str:
    """Render an argument value the way the checklist command spells it."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:g}"


def retest_command(args: argparse.Namespace) -> str:
    """The retest run command (checklist §3) rebuilt from ``args``."""
    out_dir = str(getattr(args, "out", "")).replace("\\", "/")
    parts = [
        r".\.venv\Scripts\python.exe",
        "-X", "utf8",
        "scripts/slm/model_in_loop_hw_runbook.py",
        "--stage", "shape",
        "--out", out_dir,
        "--region", str(int(getattr(args, "region", 256))),
        "--far-field-size", str(int(getattr(args, "far_field_size", 4096))),
        "--collect-disc", str(int(getattr(args, "collect_disc", 262))),
        "--zernike-radius", str(int(getattr(args, "zernike_radius", 262))),
        "--illumination-radius-px",
        _fmt_num(getattr(args, "illumination_radius_px", 262.0)),
        "--pupil-center", str(getattr(args, "pupil_center", "1050,712")),
        "--target-cam-px", _fmt_num(getattr(args, "target_cam_px", 40.0)),
        "--shape-iterations", str(int(getattr(args, "shape_iterations", 150))),
        "--weight-uniformity", _fmt_num(getattr(args, "weight_uniformity", 0.4)),
        "--weight-efficiency", _fmt_num(getattr(args, "weight_efficiency", 0.6)),
        "--exposure-ms", _fmt_num(getattr(args, "exposure_ms", 0.08)),
        "--frames", str(int(getattr(args, "frames", 3))),
        "--discard", str(int(getattr(args, "discard", 3))),
        "--settle-s", _fmt_num(getattr(args, "settle_s", 0.5)),
        "--max-wait-s", _fmt_num(getattr(args, "max_wait_s", 6.0)),
    ]
    return " ".join(parts)


def run_preflight(
    args: argparse.Namespace,
    out_dir: Path,
    *,
    strict_geometry: bool,
    write: bool = True,
) -> dict[str, Any]:
    """Run the retest checks, print them, and write ``preflight_check.json``.

    Args:
        strict_geometry: geometry-vs-CLI mismatches become FAIL (the checklist
            reading) instead of WARN (the in-run gate's reading -- a run is not
            aborted for a parameter the solve does not consume).
        write: write the JSON evidence file under ``out_dir``.

    Returns:
        The report dict; ``report["overall"]`` is ``pass``/``warn``/``fail``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    geo_path = out_dir / "bench_geometry.json"
    geo: Any = None
    if geo_path.exists():
        try:
            geo = geometry_from_json(geo_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, KeyError, TypeError):
            geo = None
    checks: list[dict[str, Any]] = []
    checks.extend(_geometry_check(
        geo, geo_path, args,
        mismatch_verdict="FAIL" if strict_geometry else "WARN",
    ))
    checks.append(_weight_check(args))
    checks.append(_budget_check(args))
    checks.append(_cooldown_check(args, out_dir))
    checks.append(_pupil_check(args, out_dir))
    if any(check["verdict"] == "FAIL" for check in checks):
        overall = "fail"
    elif any(check["verdict"] == "WARN" for check in checks):
        overall = "warn"
    else:
        overall = "pass"
    report: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "written_utc": _utc_now_iso(),
        "out": str(out_dir),
        "stage": str(getattr(args, "stage", "")),
        "dry_run": bool(getattr(args, "dry_run", False)),
        "overall": overall,
        "command": retest_command(args),
        "occupancy": occupancy_summary(args),
        "checks": checks,
    }
    for check in checks:
        print(f"[preflight] {check['verdict']:<4} {check['id']}: {check['detail']}")
    print(f"[preflight] overall: {overall.upper()}")
    if write:
        try:
            (out_dir / "preflight_check.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError as exc:  # pragma: no cover - operator-facing guard
            logger.warning("could not write preflight evidence {}: {}", out_dir, exc)
    return report


def plan_only_shape(args: argparse.Namespace, out_dir: Path) -> int:
    """`--stage shape --dry-run`: retest rehearsal, never opens a device.

    Prints the exact retest command and the device occupancy it would cost, so
    the operator has a drill artefact before the real run. Step B is not run
    here on purpose: this path has to stay fast and device-free, and the real
    stage_shape already solves Step B before opening devices.
    """
    report = run_preflight(
        args, out_dir, strict_geometry=not bool(
            getattr(args, "preflight_lenient_geometry", False)
        )
    )
    print("=" * 72)
    print("[plan-only] 实验命令 (仓库根目录执行):")
    print(retest_command(args))
    print(f"[plan-only] 预计设备占用: {occupancy_summary(args)}")
    print("[plan-only] 本次 dry-run 只做离线预检与命令复现, 不打开 SLM/CCD, "
          "未执行任何采集。")
    if report["overall"] == "fail":
        failing = ", ".join(
            check["id"] for check in report["checks"] if check["verdict"] == "FAIL"
        )
        print(f"[plan-only] 预检未通过 ({failing}); 修复后重跑本 dry-run")
        return 2
    return 0


def stage_shape(args: argparse.Namespace, out_dir: Path) -> None:
    """Compute a square phase with the calibrated model and measure the result."""
    geo_path = out_dir / "bench_geometry.json"
    if not geo_path.exists():
        raise SystemExit(f"missing {geo_path}; run --stage calibrate first")
    gate = run_preflight(
        args, out_dir,
        strict_geometry=bool(getattr(args, "preflight_strict_geometry", False)),
    )
    if gate["overall"] == "fail":
        failing = ", ".join(
            check["id"] for check in gate["checks"] if check["verdict"] == "FAIL"
        )
        raise SystemExit(
            f"preflight FAIL ({failing}); see {out_dir / 'preflight_check.json'}; "
            "no device was opened"
        )
    geo = geometry_from_json(geo_path.read_text(encoding="utf-8"))
    # compute_square_metrics indexes with the side, so it needs an int; the
    # float form is only meaningful for converting to model pixels.
    side_cam = max(1, int(round(args.target_cam_px)))
    side = geo.model_side_for_camera(side_cam)
    logger.info("[*] target {} camera px -> {} model px", side_cam, side)
    logger.info(
        "    region={} far_field_size={} disc={}px w0={:.0f}px corr={:.3f}",
        geo.region, geo.far_field_size, geo.panel_disc_radius,
        geo.beam_waist_panel_px, geo.correlation,
    )

    region = geo.region
    opt = ZernikeCoefficientOptimizer(
        n_orders=6, region=region, dtype="float64", device=None, seed=0,
        far_field_size=geo.far_field_size,
    )
    zeros = np.zeros(opt.n_coefficients)
    amp = gaussian_grid(
        region, geo.beam_waist_panel_px * region / (2.0 * geo.panel_disc_radius)
    )
    target = create_target_mask("square", (region, region), side)
    # Weights default to the hardware-validated 0.4/0.6; getattr keeps the
    # non-CLI callers (verify_bench_geometry_shortloop's SimpleNamespace) valid.
    w_u = getattr(args, "weight_uniformity", 0.4)
    w_e = getattr(args, "weight_efficiency", 0.6)
    step_b = StepBConfig(
        iterations=args.shape_iterations, lr=0.05, target_side=side,
        w_uniformity=w_u, w_efficiency=w_e,
    )

    # Step B is pure CPU/torch: it never touches the SLM or camera. Run it BEFORE
    # opening the devices so the (for 600+ steps, minutes-long) optimisation is
    # not charged to hardware occupancy. The device window then covers only the
    # two short captures, which is what reducing device occupancy requires.
    phase, history = shape_phase_with_frozen_aberration(
        opt, zeros, target, np.zeros((region, region)), step_b,
        dtype="float64", device=None, seed=0, source_amplitude=amp,
    )
    logger.info("    Step B loss {:.4f} -> {:.4f}", history[0], history[-1])

    if args.dry_run:
        predicted = opt.forward_intensity(zeros, phase, amp)
        logger.info("    [dry-run] target {} model px = {:.1f} camera px",
                    side, side * geo.camera_px_per_model_px)
        logger.info("    [dry-run] predicted far field {} finite={}",
                    predicted.shape, bool(np.isfinite(predicted).all()))
        logger.info(
            "    [dry-run] panel placement {}",
            phase_to_panel(phase, geo.panel_disc_radius, _pupil_center(args)).shape,
        )
        return

    recorded = json.loads((out_dir / "beam_offset.json").read_text(encoding="utf-8"))
    pupil = _pupil_center(args)
    if tuple(recorded.get("pupil_center_panel", pupil)) != tuple(pupil):
        logger.info("    NOTE: pupil {} differs from the collect run {}; "
                    "geometry solve used the latter",
                    pupil, recorded.get("pupil_center_panel"))
    with Santec(
        slm_number=args.slm_number, wavelength=args.slm_wavelength, video_mode=0
    ) as slm, create_camera(
        args.cam_type, args.cam_id, exposure_time_ms=0.02,
        bit_depth=args.bit_depth,
    ) as cam:
        if not getattr(cam, "is_mock", False):
            _verify_camera_bit_depth(cam, args.bit_depth)
        if args.cam_type == "daheng" and not getattr(cam, "is_mock", False):
            _resolve_exposure_ceiling(cam, args)
        else:
            cam.reset_exposure_time(float(args.exposure_ms))
        vis = out_dir / "frames" / "shape"
        before = shoot(cam, slm, np.zeros((PANEL_H, PANEL_W)), args)
        if args.save_frames:
            save_frame_png(vis / "before_ccd.png", before)
        base, base_c = square_metrics_at_zero_order(before, side_cam)
        logger.info(
            "    baseline EE={:.4f} cv={:.4f} flat={:.4f} centre={}",
            base["encircled_energy"], base["uniformity_cv"],
            base["flatness_factor"], base_c,
        )
        # Phase already solved before the device window (see above).
        shaped_panel = phase_to_panel(phase, geo.panel_disc_radius, pupil)
        if args.save_frames:
            save_phase_png(vis / "shaped_phase.png", shaped_panel)
        after = shoot(cam, slm, shaped_panel, args)
        if args.save_frames:
            save_frame_png(vis / "after_ccd.png", after)
            logger.info("    saved phase + CCD images -> {}", vis)
        shaped, shaped_c = square_metrics_at_zero_order(after, side_cam)
        logger.info(
            "    shaped   EE={:.4f} cv={:.4f} flat={:.4f} centre={}",
            shaped["encircled_energy"], shaped["uniformity_cv"],
            shaped["flatness_factor"], shaped_c,
        )
        logger.info("\n    VERDICT")
        logger.info(
            "      cv   {:.4f} -> {:.4f}  ({})",
            base["uniformity_cv"], shaped["uniformity_cv"],
            "FLATTER" if shaped["uniformity_cv"] < base["uniformity_cv"]
            else "NOT flatter",
        )
        logger.info("      flat {:.4f} -> {:.4f}",
                    base["flatness_factor"], shaped["flatness_factor"])
        logger.info("      EE   {:.4f} -> {:.4f}",
                    base["encircled_energy"], shaped["encircled_energy"])
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        np.save(out_dir / f"hw_before_{stamp}.npy", before)
        np.save(out_dir / f"hw_shaped_{stamp}.npy", after)
        np.save(out_dir / f"hw_phase_{stamp}.npy", phase)


def dry_run(args: argparse.Namespace, out_dir: Path) -> None:
    """Exercise every non-device step, including a synthetic geometry solve."""
    logger.info("[dry-run] geometry search on synthetic records")
    region, ffs, disc, waist = 128, 2048, 200, 24.0
    cam_px = 2.2e-6
    cam_per_model = (1064e-9 * 0.125 / (ffs * 8e-6)) / cam_px
    rng = np.random.default_rng(3)
    panel = 4 * disc
    opt = ZernikeCoefficientOptimizer(
        n_orders=1, region=region, dtype="float64", device="cpu", far_field_size=ffs
    )
    zeros = np.zeros(opt.n_coefficients)
    amp = gaussian_grid(region, waist * region / (2.0 * disc))
    records = []
    for _ in range(3):
        panel_phase = rng.uniform(0.0, 2 * np.pi, (panel, panel))
        cy = cx = panel // 2
        sub = panel_phase[cy - disc : cy + disc, cx - disc : cx + disc]
        grid = np.asarray(zoom(sub, (region / sub.shape[0],) * 2, order=1))
        model = opt.forward_intensity(zeros, grid, amp)
        rows = int(round(160 / cam_per_model))
        top = (model.shape[0] - rows) // 2
        frame = np.asarray(
            zoom(model[top : top + rows, top : top + rows],
                 (160 / rows, 160 / rows), order=1)
        )
        records.append(CalibrationRecord(image=frame, phase=panel_phase, label="dry"))
    geo = calibrate_bench_geometry(records, region=region, far_field_size=ffs)
    logger.info("[dry-run] disc={} (truth {})  w0={:.1f} (truth {})  corr={:.4f}",
                geo.panel_disc_radius, disc, geo.beam_waist_panel_px, waist,
                geo.correlation)
    logger.info("[dry-run] target 40 camera px -> {} model px",
                geo.model_side_for_camera(40))
    logger.info(
        "[dry-run] panel placement {}",
        phase_to_panel(np.zeros((region, region)), geo.panel_disc_radius, (0, 0)).shape,
    )
    stage_shape(args, out_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("collect", "sweep", "calibrate", "fit", "shape", "all", "preflight"),
                    default="all")
    ap.add_argument(
        "--sweep-tilt", default="-1.0,1.0",
        help="Tilt coefficients in rad. Keep this SMALL: theory says 9.18 cam px "
        "per rad for the 262 px illuminated radius, and the small-angle runs "
        "measured 3.3-3.6 (ratio 0.37, below the credible band). At +/-1.5-3 rad the spot "
        "deforms, the centroid stops tracking the peak, and the measured slope "
        "halves to 1.7 -- which would imply an 1120 mm aperture, larger than the "
        "panel. The calibrator now checks this ratio and warns.",
    )
    ap.add_argument(
        "--sweep-coma", default="-1.2,-0.6,0.6,1.2",
        help="coma_x/coma_y sweep coefficients in rad. Together with spherical "
        "these are what make the beam waist identifiable; the quadratic modes "
        "alone stay degenerate with residual defocus.",
    )
    ap.add_argument("--sweep-spherical", default="-1.2,-0.6,0.6,1.2",
                    help="spherical (4,0) sweep coefficients in rad")
    ap.add_argument(
        "--illumination-radius-px",
        type=float,
        default=0.0,
        help="Measured illuminated radius in panel px (beam_extent far_edge minus "
        "the located centre). 0 = fall back to the sweep's own Zernike radius, "
        "which is a CONSTRUCTED radius, not a measurement. Both focal-scale "
        "routes scale with aperture_m, so passing the measured value is what "
        "makes them comparable.",
    )
    ap.add_argument(
        "--sweep-ramps", default="120,240,480,960,1920",
        help="Phase-ramp periods in panel px for the authoritative focal-scale "
        "measurement. Displacement is S/P, measured cleanly at any amplitude; "
        "the equivalent Zernike tilt does NOT behave the same above ~1.5 rad.",
    )
    ap.add_argument(
        "--sweep-repeats", type=int, default=2,
        help="Extra interleaved (ABBA) repeats per tilt point, to cancel slow "
        "intensity drift. Averages into one measurement.",
    )
    ap.add_argument(
        "--sweep-defocus", default="-4.0,-2.5,-1.5,-0.75,0.75,1.5,2.5,4.0",
        help="Defocus coefficients in rad. The range must reach well past the "
        "point where the spot width saturates, otherwise the illumination "
        "profile (waist) is not constrained -- a ±2 rad sweep on this bench "
        "fitted to only 25% residual",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "model_in_loop_hw")
    ap.add_argument("--probes", type=int, default=12)
    ap.add_argument("--region", type=int, default=256)
    ap.add_argument("--far-field-size", type=int, default=4096)
    ap.add_argument(
        "--collect-disc", type=int, default=262,
        help="Random-phase disc radius on the panel, px (default 262 = measured "
        "illuminated radius R; the run path span is 2*R = 524). The preflight "
        "rejects a value that disagrees with bench_geometry.panel_disc_radius",
    )
    # argparse has no `--x/--no-x` syntax (that is Click); it needs two options
    # sharing one dest, or `--x/--no-x` silently becomes a value-taking option.
    ap.add_argument(
        "--save-frames", dest="save_frames", action="store_true", default=True,
        help="Save every displayed panel phase and CCD frame under <out>/frames "
        "(the primary evidence that the pupil phase landed on the beam)",
    )
    ap.add_argument(
        "--no-save-frames", dest="save_frames", action="store_false",
        help="Do not write the phase/CCD image record",
    )
    # Focus (defocus) compensation as an acquisition preflight stage.  Off by
    # default: the 2f bench sits permanently out of focus, and the forward
    # model fitted on an uncorrected bench predicts a broader spot than the
    # hardware produces.  Two options sharing one dest because argparse has no
    # `--x/--no-x` syntax (that is Click) -- see the `--save-frames` pair.
    ap.add_argument(
        "--focus-dir", default="",
        help="Directory holding the focus calibration evidence (focus.json), "
        "as written by `python -m ao_shaping.tools.slm.panel.alignment_probe`. "
        "The Fresnel focus phase is built from it and added to every "
        "displayed pupil phase.",
    )
    ap.add_argument(
        "--focus-compensation", dest="focus_compensation", action="store_true",
        default=False,
        help="Enable the focus (defocus) compensation preflight stage "
        "(default: off, so the run stays bit-identical to before)",
    )
    ap.add_argument(
        "--no-focus-compensation", dest="focus_compensation", action="store_false",
        help="Explicitly disable the focus compensation even if --focus-dir "
        "is given (the evidence file then records that it was turned off)",
    )
    ap.add_argument(
        "--focus-live-probe", dest="focus_live_probe", action="store_true",
        default=False,
        help="Allow an on-the-spot focus calibration when --focus-dir is not "
        "given. This OPENS the panel and the camera; the offline paths never "
        "do it.",
    )
    ap.add_argument(
        "--focus-tilt-map", default="",
        help="JSON file with the measured panel-ramp -> camera-shift map "
        "(the `axis_map` block written by scripts/slm/hw_gs_defocus_probe.py). "
        "Enables the de-steer ramp; needs --focus-tilt-shift as well.",
    )
    ap.add_argument(
        "--focus-tilt-shift", default="",
        help="Camera-pixel shift the de-steer ramp must cancel, 'dx,dy'. "
        "Needs --focus-tilt-map as well.",
    )
    ap.add_argument(
        "--pupil-center",
        default="1000,480",
        help=(
            "Beam centre in PANEL pixels 'x,y'. Measured on the panel (a random-"
            "phase disc written at candidate positions, keep the one that changes "
            "the far field most). Do NOT use the camera 0-order: on this bench the "
            "two axes are swapped and the scales differ."
        ),
    )
    ap.add_argument("--crop", type=int, default=512,
                    help="window size stored per capture, centred on the 0-order")
    ap.add_argument("--target-cam-px", type=float, default=40.0)
    ap.add_argument("--shape-iterations", type=int, default=150,
                    help="Step B budget: 150 is the hardware-validated default "
                         "(CV 13.83->0.651 at far_field_size=4096, no energy loss; "
                         "more steps overfit the model-internal loss)")
    ap.add_argument("--weight-uniformity", type=float, default=0.4,
                    help="Step B w_uniformity (default 0.4). Offline 2026-12-03 "
                         "budget sweep: lowering it to 0.2 with w_efficiency=0.8 at "
                         "150 steps raised EE 0.00446->0.00589 (+32%%).")
    ap.add_argument("--weight-efficiency", type=float, default=0.6,
                    help="Step B w_efficiency = weight of (1 - encircled energy). "
                         "EE is already in the objective; more iterations LOWER EE "
                         "(150>300>600), so prefer raising this weight over steps.")
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-type", default="daheng")
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument(
        "--bit-depth", type=int, default=12,
        help="Requested camera output bit depth (8/12/16). Default 12 to match the "
        "optical-path probe (MONO12, full scale 4095); the device read-back is "
        "verified after open and a mismatch aborts. Full scale is bit-depth "
        "dependent, so the sweep saturation guard and exposure ceiling both "
        "resolve it from the camera, never from the frame dtype (issue #246).",
    )
    ap.add_argument("--exposure-ms", type=float, default=0.02)
    ap.add_argument("--defocus-rad", type=float, default=1.0,
                    help="Noll-4 defocus injected into the DISPLAYED phase only")
    ap.add_argument("--zernike-radius", type=int, default=262,
                    help="Zernike radius of the injected defocus, panel px")
    ap.add_argument(
        "--method", choices=("speckle", "sweep"), default="sweep",
        help="Geometry calibration: 'sweep' (smooth Zernike tilt+defocus, the "
        "only route that works on this bench) or 'speckle' (random-phase "
        "correlation, needs pixel-scale phase the panel cannot deliver)",
    )
    ap.add_argument(
        "--sweep-astig", default="-3.0,-1.5,1.5,3.0",
        help="Astigmatism coefficients in rad for both astig axes. Defocus alone "
        "leaves the bench's astigmatism/coma unmodelled and the waist "
        "unidentifiable; sweeping astig too lets the two be separated",
    )
    ap.add_argument("--n-orders", type=int, default=6)
    ap.add_argument("--fit-epochs", type=int, default=150)
    ap.add_argument("--fit-lr", type=float, default=0.1)
    ap.add_argument("--settle-s", type=float, default=0.5,
                    help="显式液晶翻转等待 s (默认 0.5)")
    ap.add_argument("--stable-tol", type=float, default=0.02,
                    help="稳定判据: 连续两次的 peak/质心 相对偏差 (默认 0.02)")
    ap.add_argument("--max-wait-s", type=float, default=6.0,
                    help="等待稳定的上限 s (默认 6.0)")
    ap.add_argument("--discard", type=int, default=3)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S,
        help="Retest preflight: minimum seconds since the bench lock/evidence "
        "last reported a release before SLM #1 may be opened (default 220, "
        "checklist §2).",
    )
    ap.add_argument(
        "--preflight-lock", type=Path, default=None,
        help="Extra lock or release-evidence file to inspect in the cooldown "
        "check (JSON or a DeviceLock file). Default candidates: "
        "<out>/device_lock.json, <out>/optical_path_record.json, "
        "<out>/.device.lock, repo .device.lock / device_lock.json / bench.lock "
        "and DeviceLock's own bench path.",
    )
    ap.add_argument(
        "--preflight-lenient-geometry", action="store_true", default=False,
        help="Downgrade run-path geometry mismatches to WARN in the standalone "
        "--stage preflight and plan-only dry-run (default: FAIL, checklist "
        "reading). The in-run gate is lenient unless --preflight-strict-geometry.",
    )
    ap.add_argument(
        "--preflight-strict-geometry", action="store_true", default=False,
        help="Make run-path geometry mismatches abort the real --stage shape "
        "run (default: WARN; a mismatch of options stage_shape does not consume "
        "would otherwise stop a valid run).",
    )
    args = ap.parse_args(argv)
    if args.cam_type == "daheng":
        if args.exposure_ms < 0:
            ap.error("Daheng exposure must be non-negative (0 = auto)")
        env_ceiling = configured_daheng_exposure_limit()
        if env_ceiling > 0 and args.exposure_ms > env_ceiling:
            ap.error(
                f"Daheng exposure {args.exposure_ms} ms exceeds the "
                f"{env_ceiling} ms ceiling ({DAHENG_EXPOSURE_LIMIT_ENV})"
            )
    args.sweep_tilt = [float(v) for v in str(args.sweep_tilt).split(",") if v.strip()]
    args.sweep_defocus = [
        float(v) for v in str(args.sweep_defocus).split(",") if v.strip()
    ]
    args.sweep_astig = [float(v) for v in str(args.sweep_astig).split(",") if v.strip()]
    args.sweep_ramps = [float(v) for v in str(args.sweep_ramps).split(",") if v.strip()]
    args.sweep_coma = [float(v) for v in str(args.sweep_coma).split(",") if v.strip()]
    args.sweep_spherical = [float(v) for v in str(args.sweep_spherical).split(",") if v.strip()]
    args.sweep_repeats = int(args.sweep_repeats)

    w_u = float(args.weight_uniformity)
    w_e = float(args.weight_efficiency)
    if not (
        0.0 < w_u <= 1.0
        and 0.0 < w_e <= 1.0
        and abs(w_u + w_e - 1.0) <= 1e-6
    ):
        ap.error(
            f"--weight-uniformity {w_u:g} + --weight-efficiency {w_e:g} must both "
            "be in (0, 1] and sum to 1 (checklist uses 0.2 + 0.8)"
        )

    if args.stage == "preflight":
        # Standalone retest check (checklist reading: geometry mismatch is FAIL).
        report = run_preflight(
            args, args.out,
            strict_geometry=not bool(args.preflight_lenient_geometry),
        )
        return 0 if report["overall"] != "fail" else 2

    if args.dry_run:
        if args.stage == "shape":
            # Plan-only rehearsal (checklist §3): print the real command and the
            # occupancy it costs, after the offline preflight. It must not fall
            # through to the synthetic-geometry simulation below: that would
            # overwrite the run-path bench_geometry.json with fake numbers.
            return plan_only_shape(args, args.out)
        # Give the dry run a self-consistent synthetic geometry to consume.
        # Written to a sandbox subdirectory so the real run-path geometry is
        # never replaced by a dry run.
        geo = BenchGeometry(
            panel_disc_radius=200, region=128, beam_waist_panel_px=24.0,
            far_field_size=2048, camera_px_per_model_px=(1064e-9 * 0.125 / (2048 * 8e-6)) / 2.2e-6,
            spot_fwhm_camera_px=12.0, spot_fwhm_model_px=44.0, correlation=0.97,
        )
        sandbox = args.out / "dry_run"
        sandbox.mkdir(parents=True, exist_ok=True)
        (sandbox / "bench_geometry.json").write_text(
            geometry_to_json(geo), encoding="utf-8"
        )
        dry_run(args, sandbox)
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("collect", "all"):
        stage_collect(args, args.out)
    if args.stage in ("sweep", "all"):
        stage_sweep(args, args.out)
    if args.stage in ("calibrate", "all"):
        if args.method == "sweep" or not (args.out / "calibration_records.npz").exists():
            stage_calibrate_sweep(args, args.out)
        else:
            stage_calibrate(args, args.out)
    if args.stage in ("fit", "all"):
        stage_fit(args, args.out)
    if args.stage in ("shape", "all"):
        stage_shape(args, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
