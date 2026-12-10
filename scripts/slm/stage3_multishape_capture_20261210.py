"""Stage 3 多形状 / 多幅度相位掩膜采集：6 形状 x 8 幅度 = 48 帧。

相位口径
--------
本批不跑任何反演：掩膜就是"期望的焦面图形"在 SLM 面板上的栅格化结果，
写进面板的相位是

    phase_rad(x, y) = A_rad * shape_mask(x, y)

``shape_mask`` 为 0/1 硬边（float64），``A_rad`` 取 8 档
(0.25 … 2.0 rad)，最大 2.0 rad < 2π，因此**不需要包裹**。掩膜之外既不补倾斜
也不额外置零——面板上写的相位逐元素等于上式（设备侧无叠加层时），写盘前按
``ao_shaping.tools.slm.transfer.capture.panel_array_sha256`` 记哈希。

形状与尺寸
----------
6 个形状：square / triangle / circle / star / cross / annular；其中
star / cross / annular 是 **held-out**（照常采集，但 manifest 里标
``held_out=true`` 并声明不进拟合/阈值/模板构建）。尺寸统一取一个常数
``SHAPE_SIZE_PX = 400``（面板 px，外接尺寸；``shape_kwargs`` 与
``scripts/slm/target_phase_matrix_20261120.py`` 同口径）。``cross`` 的臂长
在该实现里默认贯穿整块面板，这里额外乘一个 size x size 的包围盒把外接尺寸
也钉在 400 px（manifest 的 ``cross_clip`` 记录该处理）。

设备纪律（与 S2b2 完全一致）
----------------------------
``--wait-until-idle`` 先等设备空闲并拿 ``bench.lock``；排队场景须再加
``--post-acquire-delay-s 210``。任何 ``-10002`` 都只做一次 Windows 侧枚举判定
物理层，绝不反复 open。``finally`` 一定释放锁并写 ``device_release.json``。
饱和是硬约束（sat=0）：单帧降曝光重取至多 ``MAX_FRAME_RETAKES`` 次，仍饱和就
记失败、干净收设备停手，绝不把饱和帧当有效帧落盘。

用法
----
``--self-test`` 只构造掩膜/相位并校验唯一性、held-out 划分、phase == A*mask、
哈希稳定性与 max|phase| <= 2.0，**不碰任何硬件**。不带 ``--self-test`` 的任何
调用都会真的去等设备、开 SLM 与相机。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# 复用 S2b 的取帧 / 曝光 / 一级窗 / 锁 / 写盘辅助，保持与 S2b2 同一份口径
_spec = importlib.util.spec_from_file_location(
    "s2b_stage3_helpers",
    REPO_ROOT / "scripts" / "slm" / "hwverify_s2b_illumination_map_20261210.py",
)
S2B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S2B)

PANEL_H, PANEL_W = S2B.PANEL_H, S2B.PANEL_W
FULL_SCALE = S2B.FULL_SCALE
BLAZE_PERIOD = S2B.BLAZE_PERIOD
DWELL_S = S2B.DWELL_S
FIRST_ORDER_HALF = S2B.FIRST_ORDER_HALF

_logger = S2B.logger
_iso = S2B._iso
_git_head = S2B._git_head
_write_json = S2B._write_json
_save_npy = S2B._save_npy
_frame_stats = S2B._frame_stats
_peak_xy = S2B._peak_xy
_display = S2B._display
_grab_with_retake = S2B._grab_with_retake
_tune_exposure = S2B._tune_exposure
_first_order_peak = S2B._first_order_peak
_release_lock = S2B._release_lock
_device_unavailable = S2B._device_unavailable
_utc_now = S2B._utc_now

# --------------------------------------------------------------------------- #
# 固定配置（不在运行中改变，保证跨批次可比）
# --------------------------------------------------------------------------- #
SCHEMA = "stage3-multishape/1"

SHAPES = ("square", "triangle", "circle", "star", "cross", "annular")
HELD_OUT_SHAPES = ("star", "cross", "annular")
AMPLITUDES_RAD = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)

SHAPE_SIZE_PX = 400.0
#: 受照光瞳候选中心（面板 px，2026-12-02 实测 262 @ (1050, 712.5)）。
#: 掩膜必须落在有光的地方，否则调制的是暗区；--centre-panel 可覆盖。
SHAPE_CENTER_PANEL = (1050.0, 712.5)
ANNULAR_INNER_RATIO = 0.6
CROSS_ARM_WIDTH_FRAC = 0.2

MAX_FRAME_RETAKES = 3
ABORT_SATURATED_EXIT = 3

PHASE_ENCODING_FORMULA = "phase_rad = A_rad * shape_mask"
HELD_OUT_EXCLUDED_FROM = ("fitting", "threshold_selection", "template_building")


# --------------------------------------------------------------------------- #
# 掩膜 / 相位（纯数组，无硬件）
# --------------------------------------------------------------------------- #
def shape_kwargs(
    shape: str,
    size_px: float = SHAPE_SIZE_PX,
    grid: tuple[int, int] = (PANEL_H, PANEL_W),
) -> dict[str, float]:
    """尺寸语义 -> ``create_target_shape`` 参数（与 target_phase_matrix 同口径）。

    ``circle``/``triangle``/``star`` 走 ``radius_ratio``：半径 = 外接圆半径，故
    ``radius_ratio = size / min(grid)`` 给出**外接尺寸 == size**。``square`` 的
    ``side`` 就是边长；``annular`` 传绝对像素半径；``cross`` 的 ``thickness``
    是半宽占 ``min(grid)/2`` 的比例，臂宽取 ``CROSS_ARM_WIDTH_FRAC * size``。
    """
    size = float(size_px)
    if not np.isfinite(size) or size <= 0:
        raise ValueError(f"尺寸必须是有限正数, 收到 {size_px!r}")
    if shape == "square":
        return {"side": size}
    if shape in {"circle", "triangle", "star"}:
        return {"radius_ratio": size / float(min(grid))}
    if shape == "annular":
        outer = size / 2.0
        return {"outer_radius": outer, "inner_radius": ANNULAR_INNER_RATIO * outer}
    if shape == "cross":
        arm_half = 0.5 * CROSS_ARM_WIDTH_FRAC * size
        return {"thickness": arm_half / (float(min(grid)) / 2.0)}
    raise ValueError(f"未支持的目标形状: {shape!r}")


def _bbox_inside(centre: tuple[float, float], size: float) -> np.ndarray:
    """以 ``centre`` 为中心、边长 ``size`` 的包围盒（bool, 面板网格）。"""
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    half = 0.5 * float(size)
    return (np.abs(xx - float(centre[0])) <= half) & (np.abs(yy - float(centre[1])) <= half)


def build_shape_mask(
    shape: str,
    centre: tuple[float, float] = SHAPE_CENTER_PANEL,
    size_px: float = SHAPE_SIZE_PX,
) -> np.ndarray:
    """0/1 硬边掩膜（float64, 面板形状 (PANEL_H, PANEL_W)）。"""
    from ao_shaping.utils.image.target.patterns import create_target_shape

    raster = create_target_shape(
        shape,  # type: ignore[arg-type]
        (PANEL_H, PANEL_W),
        center=(float(centre[0]), float(centre[1])),
        **shape_kwargs(shape, size_px),
    )
    mask = (np.asarray(raster) > 0).astype(np.float64)
    if shape == "cross":
        # _pat_cross 的臂贯穿整块面板，没有长度参数；外接尺寸由包围盒钉住
        mask = mask * _bbox_inside(centre, size_px)
    if not mask.any():
        raise ValueError(f"{shape} 掩膜为空（centre={centre}, size={size_px}）")
    return mask


def build_phase(mask: np.ndarray, amplitude_rad: float) -> np.ndarray:
    """``phase_rad = A * mask``（float64 弧度），掩膜外不额外加门控。"""
    return np.asarray(mask, dtype=np.float64) * np.float64(amplitude_rad)


def array_sha256(array: np.ndarray) -> str:
    """面板数组 C 序原始字节的 sha256（仓库唯一实现）。"""
    from ao_shaping.tools.slm.transfer.capture import panel_array_sha256

    return panel_array_sha256(array)


def frame_plan() -> list[dict[str, Any]]:
    """48 帧的确定性顺序：shape 主序，shape 内按幅度升序。"""
    plan: list[dict[str, Any]] = []
    for shape in SHAPES:
        for index, amp in enumerate(AMPLITUDES_RAD, start=1):
            stem = f"{shape}__A{index:02d}"
            plan.append(
                {
                    "shape": shape,
                    "amplitude_index": index,
                    "A_rad": float(amp),
                    "held_out": shape in HELD_OUT_SHAPES,
                    "stem": stem,
                    "frame_path": f"frames/{stem}.npy",
                    "phase_path": f"phases/{stem}.npy",
                    "mask_path": f"masks/{shape}.npy",
                }
            )
    return plan


def matrix_summary(plan: list[dict[str, Any]]) -> dict[str, Any]:
    """按形状 / 幅度的计数与 held-out 划分。"""
    per_shape = {shape: 0 for shape in SHAPES}
    per_amp = {f"{amp:.2f}": 0 for amp in AMPLITUDES_RAD}
    for item in plan:
        per_shape[item["shape"]] += 1
        per_amp[f"{item['A_rad']:.2f}"] += 1
    held = [item for item in plan if item["held_out"]]
    return {
        "n_frames": len(plan),
        "per_shape": per_shape,
        "per_amplitude": per_amp,
        "held_out_shapes": list(HELD_OUT_SHAPES),
        "held_out_frames": len(held),
        "fit_frames": len(plan) - len(held),
        "order": "shape-major, then amplitude ascending",
    }


def phase_encoding_record(masks: dict[str, np.ndarray]) -> dict[str, Any]:
    max_abs = float(max(AMPLITUDES_RAD))
    return {
        "formula": PHASE_ENCODING_FORMULA,
        "unit": "rad",
        "phase_dtype": "float64",
        "panel_wh": [PANEL_W, PANEL_H],
        "amplitudes_rad": [float(a) for a in AMPLITUDES_RAD],
        "n_amplitudes": len(AMPLITUDES_RAD),
        "size_px": SHAPE_SIZE_PX,
        "size_semantics": "outer dimension (square side / circle-triangle-star circumdiameter / annular outer diameter / cross arm span)",
        "centre_panel_xy": [float(SHAPE_CENTER_PANEL[0]), float(SHAPE_CENTER_PANEL[1])],
        "shape_kwargs": {shape: shape_kwargs(shape) for shape in SHAPES},
        "annular_inner_ratio": ANNULAR_INNER_RATIO,
        "cross_arm_width_frac": CROSS_ARM_WIDTH_FRAC,
        "cross_clip": "cross arm length clipped to a size x size bbox around centre (create_target_shape has no arm-length parameter)",
        "mask_area_px": {shape: int(masks[shape].sum()) for shape in SHAPES},
        "max_abs_phase_rad": max_abs,
        "wrap_required": bool(max_abs >= 2.0 * np.pi),
        "gating": "none beyond the mask itself: no tilt, defocus, or outer zeroing is added",
    }


# --------------------------------------------------------------------------- #
# --self-test（不碰硬件）
# --------------------------------------------------------------------------- #
def _self_test(args: argparse.Namespace) -> int:
    centre = (float(args.centre_panel[0]), float(args.centre_panel[1]))
    plan = frame_plan()
    masks = {shape: build_shape_mask(shape, centre) for shape in SHAPES}
    mask_sha = {shape: array_sha256(masks[shape]) for shape in SHAPES}

    checks: dict[str, Any] = {}
    keys = [(item["shape"], item["A_rad"]) for item in plan]
    checks["n_frames_is_48"] = len(plan) == 48
    checks["frames_unique"] = len(set(keys)) == len(plan)
    checks["shapes_exact"] = tuple(dict.fromkeys(k[0] for k in keys)) == SHAPES
    checks["amplitudes_exact"] = tuple(sorted({k[1] for k in keys})) == tuple(AMPLITUDES_RAD)
    checks["amplitudes_below_2pi"] = max(AMPLITUDES_RAD) < 2.0 * np.pi
    checked_held = {item["shape"] for item in plan if item["held_out"]}
    checks["held_out_is_3_shapes"] = checked_held == set(HELD_OUT_SHAPES)
    checks["held_out_frame_count_24"] = sum(item["held_out"] for item in plan) == 24
    checks["mask_nonempty"] = all(mask.any() for mask in masks.values())
    checks["mask_sha_stable"] = all(
        array_sha256(masks[shape]) == mask_sha[shape] for shape in SHAPES
    )

    phase_hashes: list[str] = []
    max_abs = 0.0
    phase_eq_ok = True
    phase_sha_stable = True
    for item in plan:
        mask = masks[item["shape"]]
        phase = build_phase(mask, item["A_rad"])
        phase_eq_ok = phase_eq_ok and bool(np.array_equal(phase, item["A_rad"] * mask))
        max_abs = max(max_abs, float(np.abs(phase).max()))
        digest = array_sha256(phase)
        phase_sha_stable = phase_sha_stable and digest == array_sha256(phase)
        phase_hashes.append(digest)

    checks["phase_equals_A_times_mask"] = phase_eq_ok
    checks["phase_sha_stable"] = phase_sha_stable
    checks["max_abs_phase_leq_2"] = max_abs <= 2.0
    checks["phase_dtype_float64"] = build_phase(masks["square"], 1.0).dtype == np.float64

    summary = {
        "ok": all(checks.values()),
        "schema": SCHEMA,
        "n_frames": len(plan),
        "shapes": list(SHAPES),
        "amplitudes_rad": [float(a) for a in AMPLITUDES_RAD],
        "held_out_shapes": list(HELD_OUT_SHAPES),
        "held_out_frames": int(sum(item["held_out"] for item in plan)),
        "size_px": SHAPE_SIZE_PX,
        "centre_panel_xy": [float(centre[0]), float(centre[1])],
        "shape_kwargs": {shape: shape_kwargs(shape) for shape in SHAPES},
        "mask_area_px": {shape: int(masks[shape].sum()) for shape in SHAPES},
        "mask_sha256": mask_sha,
        "max_abs_phase_rad": round(max_abs, 12),
        "combined_phase_sha256": array_sha256(np.array(phase_hashes, dtype="U64")),
        "matrix": matrix_summary(plan),
        "checks": checks,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["ok"] else 1


# --------------------------------------------------------------------------- #
# 采集（真设备）
# --------------------------------------------------------------------------- #
def _run(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.bench_kernels import ramp_panel
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    started = time.perf_counter()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    _logger.remove()
    _logger.add(sys.stderr, level="INFO")
    _logger.add(out_root / "stage3_run.log", level="INFO", enqueue=False)

    centre = (float(args.centre_panel[0]), float(args.centre_panel[1]))
    plan = frame_plan()
    masks = {shape: build_shape_mask(shape, centre) for shape in SHAPES}
    mask_sha = {shape: array_sha256(masks[shape]) for shape in SHAPES}
    for shape in SHAPES:
        _save_npy(out_root / "masks" / f"{shape}.npy", masks[shape])

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "started": _iso(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "phase_encoding": phase_encoding_record(masks),
        "held_out_shapes": list(HELD_OUT_SHAPES),
        "held_out_excluded_from": list(HELD_OUT_EXCLUDED_FROM),
        "frames": [],
        "references": {},
        "matrix": matrix_summary(plan),
        "sat": {
            "hard_rule": "saturated_px == 0 for every saved frame",
            "max_retakes_per_frame": MAX_FRAME_RETAKES,
            "total_saturated_px": 0,
            "total_retakes": 0,
            "frames_with_retakes": 0,
            "aborted": None,
        },
        "exposure": {},
    }
    manifest_path = out_root / "stage3_manifest.json"
    _write_json(manifest_path, payload)

    verdict = wait_until_idle(
        args.wait_until_idle,
        lock=DeviceLock.default(),
        own_paths=[Path(__file__).resolve()],
        slm_number=int(args.slm_number),
        cam_id=int(args.cam_id),
        cam_type=str(args.cam_type),
        exposure_ms=float(args.exposure_ms),
    )
    if not verdict.ok or verdict.lock is None:
        diag = _device_unavailable(RuntimeError(f"设备未空闲: {verdict.headline()}"))
        payload["device_unavailable"] = diag
        payload["finished"] = _iso()
        _write_json(manifest_path, payload)
        _write_json(
            out_root / "device_release.json",
            {
                "schema": "device-release/1",
                "bench_lock": None,
                "released": None,
                "note": "no lock acquired; device absent at wait_until_idle; Windows enumeration recorded in manifest",
            },
        )
        raise RuntimeError(f"设备未空闲: {verdict.headline()}")
    lock = verdict.lock
    lock_record: dict[str, Any] = {
        "acquired_utc": _utc_now(),
        "path": str(getattr(lock, "path", "")),
        "wait_until_idle_s": float(args.wait_until_idle),
        "post_acquire_delay_s": float(args.post_acquire_delay_s),
        "released": None,
        "released_utc": None,
    }
    payload["lock"] = lock_record
    _write_json(manifest_path, payload)

    if args.post_acquire_delay_s > 0:
        _logger.info("持锁空等 {:.0f}s（避免 SLM open 间隔 <200s）", args.post_acquire_delay_s)
        time.sleep(float(args.post_acquire_delay_s))

    slm = None
    cam = None
    exit_code = 0
    try:
        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=float(args.exposure_ms),
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        try:
            slm = Santec(
                slm_number=int(args.slm_number),
                wavelength=int(args.slm_wavelength),
                video_mode=0,
            )
            slm.open()
        except Exception as exc:
            diag = _device_unavailable(exc)
            payload["device_unavailable"] = diag
            _write_json(manifest_path, payload)
            _logger.error("SLM 打开失败，按纪律停手（不重试 open）: {}", diag)
            raise RuntimeError("SLM open failed; stop per hardware discipline") from exc

        try:
            cam.reset_window(center=(0, 0), size=(0, 0))
        except Exception as exc:  # policy: 复位失败也记录真实窗口
            _logger.warning("reset_window 失败: {}", exc)
        (win_w, win_h), (win_cx, win_cy) = cam.get_window()
        exp_range = [float(v) for v in cam.get_exposure_range()]
        scale = int(slm.encoding_max_grayscale())
        phys_2pi = int(getattr(slm, "_max_gray", -1) or -1)
        # docs/dev/agent_rules.md §1: radian->gray 编码标度是 encoding_max_grayscale()
        # (硬件满量程 1023); 设备读数 _max_gray (993 @1064nm) 只作诊断, 不参与编码。
        enc_scale = int(scale)
        payload["devices"] = {
            "camera": {
                "serial_number": str(cam.serial_number),
                "window": [int(win_w), int(win_h)],
                "window_centre": [int(win_cx), int(win_cy)],
                "binning": [int(cam.cam.BinningHorizontal.get()), int(cam.cam.BinningVertical.get())],
                "width_max": int(cam.cam.WidthMax.get()),
                "height_max": int(cam.cam.HeightMax.get()),
                "exposure_range_ms": exp_range,
                "bit_depth": 12,
                "full_scale": FULL_SCALE,
            },
            "slm": {
                "slm_number": int(args.slm_number),
                "serial_number": str(getattr(slm, "serial_number", "")),
                "wavelength_nm": int(args.slm_wavelength),
                "video_mode": int(getattr(slm, "video_mode", -1)),
                "panel_res_wh": [int(v) for v in getattr(slm, "Panel_Res", (0, 0))],
                "encoding_max_grayscale": scale,
                "physical_2pi_grayscale": phys_2pi,
                "encoding_scale_used": enc_scale,
                "encoding_scale_source": "encoding_max_grayscale (hardware full scale); _max_gray is diagnostic only (docs/dev/agent_rules.md §1)",
                "phase_overlay_active": getattr(slm, "_phase_overlay", None) is not None,
                "lut_active": getattr(slm, "_lut", None) is not None,
                "readback_after_open": S2B._slm_readback(slm),
            },
        }
        _write_json(manifest_path, payload)
        _logger.info(
            "设备就绪: cam serial={} win={}x{}; SLM 2pi 灰度={} (物理 {})",
            payload["devices"]["camera"]["serial_number"], win_w, win_h, enc_scale, phys_2pi,
        )

        flat0 = np.zeros((PANEL_H, PANEL_W), dtype=np.float64)
        _display(slm, flat0, enc_scale)
        time.sleep(DWELL_S)
        exp_ms, flat_start, tune = _tune_exposure(cam, float(args.exposure_ms))
        flat_peak = _peak_xy(flat_start)
        flat_stats = _frame_stats(flat_start, FULL_SCALE)
        payload["references"]["flat_start"] = {
            "frame": "references/flat_start.npy",
            "peak_xy_cam": [flat_peak[0], flat_peak[1]],
            "peak": flat_peak[2],
            "exposure_ms": exp_ms,
            **flat_stats,
        }
        _save_npy(out_root / "references" / "flat_start.npy", flat_start.astype(np.uint16))
        _write_json(manifest_path, payload)
        _logger.info("曝光 {:.4f} ms; 平场峰 {:.0f} @ ({:.0f},{:.0f})",
                     exp_ms, flat_peak[2], flat_peak[0], flat_peak[1])

        blaze = ramp_panel(BLAZE_PERIOD, axis=1, panel_shape=(PANEL_H, PANEL_W))
        blaze_start, exp_ms, retakes_blz = _grab_with_retake(cam, slm, blaze, enc_scale, exp_ms)
        fo = _first_order_peak(blaze_start, (flat_peak[0], flat_peak[1]))
        payload["references"]["blaze_start"] = {
            "frame": "references/blaze_start.npy",
            "exposure_ms": exp_ms,
            "retakes": retakes_blz,
            "first_order": fo,
            "first_order_window": {
                "cam_xy": [int(round(fo["peak_cam"][0])), int(round(fo["peak_cam"][1]))],
                "half": FIRST_ORDER_HALF,
            },
            **_frame_stats(blaze_start, FULL_SCALE),
        }
        _save_npy(out_root / "references" / "blaze_start.npy", blaze_start.astype(np.uint16))
        _write_json(manifest_path, payload)
        _logger.info("一级窗 @ ({:.0f},{:.0f})，位移 {:.1f} px（预期 {:.1f}）",
                     fo["peak_cam"][0], fo["peak_cam"][1],
                     fo["shift_from_zero_cam"], fo["expected_shift_cam"])

        per_frame_exposure: list[float] = []
        for index, item in enumerate(plan):
            mask = masks[item["shape"]]
            phase = build_phase(mask, item["A_rad"])
            phase_sha = array_sha256(phase)
            exp_before = float(cam.get_exposure_time_ms())
            retakes: list[dict[str, Any]] = []
            try:
                frame, exp_ms, retakes = _grab_with_retake(
                    cam, slm, phase, enc_scale, exp_ms, max_retakes=MAX_FRAME_RETAKES
                )
            except RuntimeError as exc:
                payload["frames"].append(
                    {
                        "index": index + 1,
                        "shape": item["shape"],
                        "amplitude_index": item["amplitude_index"],
                        "A_rad": item["A_rad"],
                        "held_out": item["held_out"],
                        "status": "saturated_abort",
                        "exposure_ms_before": exp_before,
                        "error": str(exc),
                        "saved": False,
                    }
                )
                payload["sat"]["aborted"] = {
                    "index": index + 1,
                    "shape": item["shape"],
                    "amplitude_index": item["amplitude_index"],
                    "A_rad": item["A_rad"],
                    "exposure_ms_before": exp_before,
                    "error": str(exc),
                    "utc": _utc_now(),
                }
                _write_json(manifest_path, payload)
                _logger.error("第 {} 帧仍饱和（{}），按硬约束停手，不落饱和帧",
                              index + 1, exc)
                exit_code = ABORT_SATURATED_EXIT
                break

            _save_npy(out_root / item["frame_path"], frame.astype(np.uint16))
            _save_npy(out_root / item["phase_path"], phase)
            stats = _frame_stats(frame, FULL_SCALE)
            per_frame_exposure.append(float(exp_ms))
            payload["sat"]["total_saturated_px"] += int(stats["saturated_px"])
            payload["sat"]["total_retakes"] += len(retakes)
            if retakes:
                payload["sat"]["frames_with_retakes"] += 1
            payload["frames"].append(
                {
                    "index": index + 1,
                    "shape": item["shape"],
                    "amplitude_index": item["amplitude_index"],
                    "A_rad": item["A_rad"],
                    "held_out": item["held_out"],
                    "status": "ok",
                    "saved": True,
                    "frame_path": item["frame_path"],
                    "phase_path": item["phase_path"],
                    "mask_path": item["mask_path"],
                    "frame_dtype": "uint16",
                    "phase_dtype": "float64",
                    "phase_sha256": phase_sha,
                    "mask_sha256": mask_sha[item["shape"]],
                    "phase_max_abs": float(np.abs(phase).max()),
                    "exposure_ms": float(exp_ms),
                    "exposure_ms_before": exp_before,
                    "dwell_s": DWELL_S,
                    "retake_count": len(retakes),
                    "retakes": retakes,
                    "frame_stats": stats,
                    "utc": _utc_now(),
                }
            )
            _write_json(manifest_path, payload)
            _logger.info(
                "帧 {}/{} {} A={:.2f} rad exp={:.4f} ms peak={:.0f} sat={} retakes={}",
                index + 1, len(plan), item["shape"], item["A_rad"], exp_ms,
                stats["peak"], stats["saturated_px"], len(retakes),
            )

        if exit_code == 0:
            blaze_end, exp_ms, retakes_blz_end = _grab_with_retake(
                cam, slm, blaze, enc_scale, exp_ms
            )
            fo_end = _first_order_peak(blaze_end, (flat_peak[0], flat_peak[1]))
            payload["references"]["blaze_end"] = {
                "frame": "references/blaze_end.npy",
                "exposure_ms": exp_ms,
                "retakes": retakes_blz_end,
                "first_order": fo_end,
                **_frame_stats(blaze_end, FULL_SCALE),
            }
            _save_npy(out_root / "references" / "blaze_end.npy", blaze_end.astype(np.uint16))

            _display(slm, flat0, enc_scale)
            time.sleep(DWELL_S)
            flat_end, exp_ms, retakes_flt_end = _grab_with_retake(
                cam, slm, flat0, enc_scale, exp_ms
            )
            fp_end = _peak_xy(flat_end)
            flat_end_stats = _frame_stats(flat_end, FULL_SCALE)
            payload["references"]["flat_end"] = {
                "frame": "references/flat_end.npy",
                "exposure_ms": exp_ms,
                "retakes": retakes_flt_end,
                "peak_xy_cam": [fp_end[0], fp_end[1]],
                "peak": fp_end[2],
                **flat_end_stats,
            }
            _save_npy(out_root / "references" / "flat_end.npy", flat_end.astype(np.uint16))
            payload["reference_drift"] = {
                "flat_peak_shift_cam": [
                    float(fp_end[0] - flat_peak[0]),
                    float(fp_end[1] - flat_peak[1]),
                ],
                "blaze_first_order_shift_cam": [
                    float(fo_end["peak_cam"][0] - fo["peak_cam"][0]),
                    float(fo_end["peak_cam"][1] - fo["peak_cam"][1]),
                ],
                "flat_total_energy_ratio": float(
                    flat_end_stats["total_bgsub"] / max(flat_stats["total_bgsub"], 1.0)
                ),
                "dark_background_median_counts": {
                    "flat_start": float(flat_stats["median_bg"]),
                    "flat_end": float(flat_end_stats["median_bg"]),
                },
                "exposure_ms": {"flat_start": payload["references"]["flat_start"]["exposure_ms"],
                                "blaze_start": payload["references"]["blaze_start"]["exposure_ms"],
                                "blaze_end": exp_ms, "flat_end": exp_ms},
            }
            per_frame_exposure.append(float(exp_ms))
            _write_json(manifest_path, payload)
            _logger.info("尾参考完成: flat 漂移 {} px, 平场总能比 {:.3f}",
                         payload["reference_drift"]["flat_peak_shift_cam"],
                         payload["reference_drift"]["flat_total_energy_ratio"])

        payload["exposure"] = {
            "requested_start_ms": float(args.exposure_ms),
            "tuned_ms": float(payload["references"]["flat_start"]["exposure_ms"]),
            "final_ms": float(exp_ms),
            "tune": tune,
            "per_frame_range_ms": (
                [min(per_frame_exposure), max(per_frame_exposure)]
                if per_frame_exposure
                else []
            ),
            "retake_ladder_factor": 0.7,
        }
        payload["status"] = "complete" if exit_code == 0 else "aborted_saturated"
        payload["end_references_done"] = exit_code == 0
    finally:
        _release_lock(lock, lock_record)
        payload["lock"] = lock_record
        payload.setdefault("finished", _iso())
        payload["elapsed_s"] = round(time.perf_counter() - started, 3)
        _write_json(manifest_path, payload)
        _write_json(
            out_root / "device_release.json",
            {
                "schema": "device-release/1",
                "bench_lock": lock_record,
                "released": lock_record.get("released"),
                "released_utc": lock_record.get("released_utc"),
                "utc": _utc_now(),
            },
        )
    return exit_code


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _centre_pair(text: str) -> tuple[float, float]:
    parts = [p for p in text.replace(" ", ",").split(",") if p]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"需要 'x,y' 形式, 收到 {text!r}")
    return float(parts[0]), float(parts[1])


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data/capture/multishape_20261210")
    ap.add_argument("--wait-until-idle", type=float, default=600.0)
    ap.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    ap.add_argument("--exposure-ms", type=float, default=0.1, help="起始曝光（ms）")
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--cam-type", default="daheng")
    ap.add_argument(
        "--centre-panel",
        type=_centre_pair,
        default=SHAPE_CENTER_PANEL,
        help="掩膜中心（面板 px 'x,y'）；默认取受照光瞳候选 (1050, 712.5)",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="只构造掩膜/相位并校验（不碰硬件）",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.self_test:
        return _self_test(args)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
