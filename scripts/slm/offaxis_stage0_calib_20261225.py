"""离轴整形扩展阶段0：新ROI与曝光标定（2026-12-25）。

仅打开相机与 SLM 做全幅零级检查与新ROI选址，确认：

* 零级位置（全幅零相位帧）
* 候选 ROI 边界（512×512 默认，另评估 640×640 / 768×768 的取址与安全余量）
* 目标安全余量
* 无饱和曝光阶梯（覆盖现有工作点及更大档位所需曝光）

通过条件：ROI 与零级位置可复现、曝光阶梯单调、单帧零饱和。

不做闭环整形、不重采冻结协议、不改历史报告。

依赖的既有模块（复用，不另写）：

* 锁: ``ao_shaping.tools.kernels.device_mutex.DeviceLock``
* 相机: ``ao_shaping.drivers.ccd.common.create_camera`` / ``get_camera_exposure_range`` /
  ``full_scale`` / ``is_saturated`` / ``normalize_peak_to_gray``
* SLM: ``ao_shaping.drivers.slm.santec.driver.Santec``
* 光斑度量: ``ao_shaping.utils.image.frame_analysis.measure_spot``
* 离轴几何: ``ao_shaping.utils.image.offaxis_roi`` (ROI_BORDER_MARGIN 口径)

用法（项目虚拟环境）::

    .\\.venv\\Scripts\\python.exe scripts/slm/offaxis_stage0_calib_20261225.py \\
        --dry-run --out data/debug/offaxis_size_20261225/selftest

    .\\.venv\\Scripts\\python.exe scripts/slm/offaxis_stage0_calib_20261225.py \\
        --execute --out data/debug/offaxis_size_20261225/stage0_20261225T120000Z
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

#: 候选 ROI 尺寸（相机坐标 px）。默认 512×512，另评估 640×640 / 768×768。
CANDIDATE_ROIS = ((512, 512), (640, 640), (768, 768))

#: ROI 四边最小安全边距（相机 px），与 offaxis_roi.py::ROI_BORDER_MARGIN 同口径。
ROI_BORDER_MARGIN = 32

#: 曝光工作阶梯（ms）。受单调性与零饱和门禁约束，全部步应未饱和。
#: 阶梯只能取相机曝光的设备网格点（步进 0.02 ms，量程 0.02–1000 ms）：
#: 请求值经驱动写入整数微秒后会由相机量化到网格上（实测向上取整），
#: 非网格点（如 0.048/0.055/0.062/0.080）与相邻网格点落到同一生效曝光，
#: 同档重复测量的涨落会被误读为阶梯回落。故每档取网格点本身，
#: 并在记录里保存每档的设备回读生效值。
#: 原 0.2/0.5/1.0 ms 高档只用于探测饱和上限，已拆到独立诊断段
#: （EXPOSURE_SATURATION_PROBE_MS），不进入受门禁阶梯。
EXPOSURE_LADDER_MS = (
    0.020,
    0.040,
    0.060,
    0.080,
    0.100,
    0.120,
    0.140,
    0.160,
    0.180,
)

#: 饱和上限探测步（ms）。独立诊断段：仅记录饱和上限，不参与门禁判定。
EXPOSURE_SATURATION_PROBE_MS = (
    0.200,
    0.500,
    1.000,
)

#: 工作阶梯每档重复采集帧数（取峰值算术平均判定单调性，压低单帧噪声）。
EXPOSURE_LADDER_REPEATS = 5

#: 峰值落在 0-255 灰度口径的 100-200 为建议窗口（与 probe_optical_path_validity.py 一致）。
RECOMMENDED_PEAK_RANGE = (100.0, 200.0)

#: 零级位置复现性容差（相机 px）。两次测量差超过此值即不可复现。
ZERO_ORDER_REPRO_TOL_PX = 2.0

#: 零级位置重复采集次数（用于复现性）。
ZERO_ORDER_REPEAT = 3

#: 零相位（零级定位）帧的候选曝光（ms），升序尝试。
#: 零级定位帧**必须未饱和**：削顶帧的质心被拉平，零级坐标不可用，
#: 因此不能沿用固定高曝光，取首个落在建议窗内的未饱和帧。
ZERO_ORDER_EXPOSURE_CANDIDATES_MS = tuple(sorted(EXPOSURE_LADDER_MS))

#: 采集位深（bit）。历史瞳孔/离轴采集一律 12 bit（满量程 4095），
#: 大恒驱动缺省为 8 bit（满量程 255）——不显式传值会让全部按满量程折算的
#: 判据错量纲，故显式请求并回读断言。
CAMERA_BIT_DEPTH = 12

#: 零相位帧文件名前缀（零级帧）。
ZERO_PHASE_PREFIX = "zero_phase"

#: 曝光阶梯帧文件名前缀。
LADDER_PREFIX = "ladder"


def _run(cmd: list[str]) -> str:
    return subprocess.check_output(
        cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT
    ).strip()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


# ---------------------------------------------------------------------------
# 设备层（惰性导入：脚本会话不污染无设备的测试会话）
# ---------------------------------------------------------------------------


@dataclass
class CameraInfo:
    """相机枚举/身份。"""

    model: str | None = None
    serial: str | None = None
    sensor_shape: tuple[int, int] | None = None
    exposure_ms: float | None = None
    exposure_range: tuple[float, float] | None = None
    exposure_increment_ms: float | None = None
    exposure_range_raw: dict[str, Any] | None = None
    bit_depth: int | None = None
    full_scale: float | None = None
    error: str | None = None


@dataclass
class SlmInfo:
    """SLM 身份与状态。"""

    serial: str | None = None
    serial_source: str | None = None
    wavelength_nm: int | None = None
    two_pi_gray: int | None = None
    drive_board: str | None = None
    option_board: str | None = None
    temperature_c: tuple[float, float] | None = None
    require_drive_board: str | None = None
    error: str | None = None


def open_camera_for_probe(
    cam_type: str = "daheng", cam_id: int = 0, bit_depth: int = CAMERA_BIT_DEPTH
) -> tuple[Any, CameraInfo]:
    """打开相机并返回 (句柄, 身份)。

    位深是满量程的唯一来源：显式请求 ``bit_depth`` 并回读设备真值，
    不符即记为错误（不静默回落）。
    """
    from ao_shaping.drivers.ccd.common import create_camera  # type: ignore

    info = CameraInfo()
    cam = create_camera(
        cam_type, cam_id=cam_id, exposure_time_ms=20.0, bit_depth=bit_depth
    )
    try:
        cam.open()
        info.model = cam.model_name
        info.serial = cam.serial_number
        (width, height), (cx, cy) = cam.get_window()
        info.sensor_shape = (height, width)
        info.exposure_ms = cam.get_exposure_time_ms()
        info.bit_depth = (
            int(cam.bit_depth) if getattr(cam, "bit_depth", None) is not None else None
        )
        info.full_scale = (
            float(cam._full_scale()) if hasattr(cam, "_full_scale") else None
        )
        from ao_shaping.drivers.ccd.common import get_camera_exposure_range  # type: ignore

        info.exposure_range = get_camera_exposure_range(cam)
        info.exposure_increment_ms, info.exposure_range_raw = (
            _read_exposure_increment_ms(cam)
        )
        if info.bit_depth != bit_depth:
            info.error = (
                f"相机位深回读不符: 请求={bit_depth}, 实测={info.bit_depth}"
            )
    except Exception as exc:
        info.error = f"{type(exc).__name__}: {exc}"
    return cam, info


def _read_exposure_increment_ms(
    cam: Any,
) -> tuple[float | None, dict[str, Any] | None]:
    """读取曝光步进（``ExposureTime.get_range()`` 的 inc，SDK 单位 µs）并换算成 ms。

    返回 (inc_ms, 原始范围字典)；相机无该入口或解析失败时返回 (None, None)，
    不阻断预检 —— 该值只用于记录阶梯为何按设备网格取点。
    """
    try:
        internal = getattr(cam, "cam", None)
        feature = getattr(internal, "ExposureTime", None)
        raw = feature.get_range() if feature is not None else None
    except Exception:
        return None, None
    if not isinstance(raw, dict) or "inc" not in raw:
        return None, None
    try:
        inc_ms = float(raw["inc"]) / 1000.0
    except (TypeError, ValueError):
        return None, None
    return inc_ms, raw


def open_slm_for_probe(slm_number: int) -> tuple[Any | None, SlmInfo]:
    """只读打开 SLM 并断言驱动板。"""
    from ao_shaping.drivers.slm.santec import _slm_win as sdk  # type: ignore
    from ao_shaping.drivers.slm.santec.driver import Santec  # type: ignore

    info = SlmInfo()
    s: Any | None = None
    try:
        s = Santec(slm_number)
        s.open()
        info.serial = s.serial_number
        info.serial_source = s.serial_source()
        info.wavelength_nm, info.two_pi_gray = s.get_wavelength_info()
        info.temperature_c = s.temperature
        info.require_drive_board = s.require_drive_board()

        drive_buf = ctypes.create_string_buffer(32)
        option_buf = ctypes.create_string_buffer(32)
        ret_sdo = sdk.SLM_Ctrl_ReadSDO(slm_number, drive_buf, option_buf)
        info.drive_board = drive_buf.value.decode("utf-8", "replace")
        info.option_board = option_buf.value.decode("utf-8", "replace")
        info.read_sdo_return = int(ret_sdo)
    except Exception as exc:
        info.error = f"{type(exc).__name__}: {exc}"
        if s is not None:
            try:
                r = sdk.SLM_Ctrl_Close(slm_number)
                info.close_return = int(r)
            except Exception as exc2:
                info.close_error = repr(exc2)
            s.is_open = False
    return s, info


def capture_frame(cam, exposure_ms: float) -> tuple[np.ndarray, float]:
    """设置曝光并采集一帧全幅原始帧，返回 (帧, 生效曝光 ms)。

    生效曝光取 ``set_exposure_ms`` 的返回值（驱动回读的设备真值）；
    请求值经网格量化后可能与生效值不同，记录必须用生效值。
    """
    effective_ms = float(cam.set_exposure_ms(exposure_ms))
    frame = cam.get_numpy_image(n_sample=1, skip_first=True)
    return frame, effective_ms


def save_frame(frame: np.ndarray, out: Path, label: str) -> Path:
    path = out / f"{label}.npy"
    np.save(path, frame)
    return path


def measure_zero_order(frame: np.ndarray) -> tuple[float, float, float, float]:
    """返回 (peak_raw, fwhm_px, centroid_x, centroid_y)。"""
    from ao_shaping.utils.image.frame_analysis import measure_spot  # type: ignore

    m = measure_spot(frame)
    return float(m.peak), float(m.fwhm_px), float(m.centroid_x), float(m.centroid_y)


def capture_zero_order_frame(
    cam: Any, out: Path, index: int
) -> tuple[np.ndarray, float]:
    """取一帧**未饱和**的零相位帧，返回 (帧, 实际曝光 ms)。

    升序扫候选曝光：优先返回峰值落在建议窗内的未饱和帧；没有落在窗内的
    则返回首个未饱和帧；全部饱和即抛错（零级坐标不产出）。
    """
    from ao_shaping.drivers.ccd.common import (  # type: ignore
        full_scale,
        is_saturated,
        normalize_peak_to_gray,
    )

    first_unsaturated: tuple[np.ndarray, float] | None = None
    for exposure_ms in ZERO_ORDER_EXPOSURE_CANDIDATES_MS:
        frame, effective_ms = capture_frame(cam, exposure_ms)
        if is_saturated(frame, cam):
            continue
        if first_unsaturated is None:
            first_unsaturated = (frame, effective_ms)
        gray = normalize_peak_to_gray(frame, full_scale(frame, cam))
        if RECOMMENDED_PEAK_RANGE[0] <= gray <= RECOMMENDED_PEAK_RANGE[1]:
            save_frame(frame, out, f"{ZERO_PHASE_PREFIX}_{index}")
            return frame, effective_ms

    if first_unsaturated is not None:
        frame, effective_ms = first_unsaturated
        save_frame(frame, out, f"{ZERO_PHASE_PREFIX}_{index}")
        return frame, effective_ms

    raise RuntimeError(
        "零相位帧在全部候选曝光 "
        f"{list(ZERO_ORDER_EXPOSURE_CANDIDATES_MS)} ms 下均饱和，零级坐标不产出"
    )


# ---------------------------------------------------------------------------
# ROI 几何
# ---------------------------------------------------------------------------


@dataclass
class RoiCandidate:
    """一个候选 ROI 的取址与安全余量。"""

    roi_size: tuple[int, int]
    cx: float
    cy: float
    x0: int
    y0: int
    x1: int
    y1: int
    margin_px: float
    zero_order_distance_px: float
    fits_sensor: bool
    warnings: list[str] = field(default_factory=list)


def build_roi_candidates(
    zero_x: float, zero_y: float, sensor_h: int, sensor_w: int
) -> list[RoiCandidate]:
    """以零级为中心构建候选 ROI，越界则退回传感器内最大居中 ROI。"""
    out: list[RoiCandidate] = []
    for h, w in CANDIDATE_ROIS:
        half_h, half_w = h // 2, w // 2
        x0 = int(round(zero_x)) - half_w
        y0 = int(round(zero_y)) - half_h
        x1 = x0 + w
        y1 = y0 + h
        fits = x0 >= 0 and y0 >= 0 and x1 <= sensor_w and y1 <= sensor_h
        warns: list[str] = []
        if not fits:
            x0, y0, x1, y1 = 0, 0, sensor_w, sensor_h
            warns.append(
                f"标称 {w}x{h} 超出传感器 ({sensor_w}x{sensor_h}); 实际取址退回 {x1 - x0}x{y1 - y0}"
            )
        margin = min(x0, sensor_w - x1, y0, sensor_h - y1)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        dist = float(np.hypot(cx - zero_x, cy - zero_y))
        out.append(
            RoiCandidate(
                roi_size=(h, w),
                cx=cx,
                cy=cy,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                margin_px=float(margin),
                zero_order_distance_px=dist,
                fits_sensor=fits,
                warnings=warns,
            )
        )
    return out


def target_margin(candidate: RoiCandidate, half_w_px: float) -> dict[str, Any]:
    """目标相对 ROI 边界的安全余量。"""
    clear_x = candidate.cx - candidate.x0 - half_w_px
    clear_y = candidate.cy - candidate.y0 - half_w_px
    return {
        "nominal_half_w_px": half_w_px,
        "clearance_x_px": round(clear_x, 1),
        "clearance_y_px": round(clear_y, 1),
        "min_clearance_px": round(min(clear_x, clear_y), 1),
        "border_margin_px": ROI_BORDER_MARGIN,
        "passes": min(clear_x, clear_y) >= ROI_BORDER_MARGIN,
    }


# ---------------------------------------------------------------------------
# 曝光阶梯
# ---------------------------------------------------------------------------


@dataclass
class ExposureStep:
    exposure_ms: float
    effective_exposure_ms: float | None = None
    peak_raw: float | None = None
    peak_gray: float | None = None
    floor_median: float | None = None
    floor_sigma: float | None = None
    saturated: bool = False
    within_window: bool = False
    frame_path: Path | None = None
    error: str | None = None
    repeat_peaks_raw: list[float] = field(default_factory=list)
    repeat_peak_std_raw: float | None = None
    repeat_effective_exposure_ms: list[float] = field(default_factory=list)


def analyse_ladder(steps: list[ExposureStep]) -> dict[str, Any]:
    """曝光阶梯严格单调不降（冻结判据 tol=0）、饱和与推荐档分析。"""
    peaks = [s.peak_raw for s in steps if s.peak_raw is not None]
    MONOTONIC_DROP_TOL = 0.0  # 冻结判据：相邻档峰值不得回落
    drops = [
        (peaks[i] - peaks[i + 1]) / peaks[i]
        for i in range(len(peaks) - 1)
        if peaks[i]
    ]
    max_drop = max(drops) if drops else 0.0
    monotonic = max_drop <= MONOTONIC_DROP_TOL
    # 零饱和对全部阶梯步判定：任一帧饱和即整批不可判定（逐帧峰值<4095）。
    zero_sat = all(not s.saturated for s in steps)
    saturated_steps = [s.exposure_ms for s in steps if s.saturated]

    recommended: list[float] = []
    for s in steps:
        if (
            s.peak_gray is not None
            and RECOMMENDED_PEAK_RANGE[0] <= s.peak_gray <= RECOMMENDED_PEAK_RANGE[1]
            and not s.saturated
        ):
            recommended.append(s.exposure_ms)

    return {
        "monotonic": monotonic,
        "monotonic_mode": "strict_non_decreasing",
        "monotonic_drop_tol": MONOTONIC_DROP_TOL,
        "max_adjacent_drop": round(max_drop, 4),
        "zero_saturated": zero_sat,
        "saturated_steps_ms": saturated_steps,
        "recommended_exposure_ms": recommended,
        "n_steps": len(steps),
        "n_measured": len(peaks),
    }


# ---------------------------------------------------------------------------
# 身份基线
# ---------------------------------------------------------------------------


def identity_baseline() -> dict[str, Any]:
    """读取既有身份基线（若存在）。"""
    baseline_path = (
        ROOT / "data/debug/dynamic_closed_loop_20261223/identity_baseline_20261224"
    )
    result: dict[str, Any] = {
        "path": str(baseline_path),
        "exists": baseline_path.exists(),
    }
    if result["exists"]:
        for name in ("record.json", "config.json"):
            p = baseline_path / name
            if p.exists():
                try:
                    result[name] = json.loads(p.read_text("utf-8-sig"))
                except Exception as exc:
                    result[f"{name}_error"] = f"{type(exc).__name__}: {exc}"
    return result


def registry_expected_serial() -> str | None:
    """从 drivers/AGENTS.md 读取注册序列号（与 issue272 身份门禁同源）。"""
    owner_path = SRC / "ao_shaping/drivers/AGENTS.md"
    if not owner_path.exists():
        return None
    text = owner_path.read_text("utf-8-sig")
    m = re.search(r"序列号\s+([^;\s]+)", text)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def _dry_run(out: Path, config: dict[str, Any]) -> int:
    """纯合成自测：写齐全部产出文件，不导入硬件驱动、不取锁、不触碰设备。

    零级位置、ROI 取址与曝光阶梯均为按本台量级（2026-12-24 身份基线）
    构造的合法占位数据，用于校验落盘 schema、SHA256 清单与
    ``pass_conditions`` 计算路径，不用于任何门禁判定。
    """
    rng = np.random.default_rng(0x20261225)

    zero_x, zero_y = 1381.0, 928.0
    measurements = [
        [zero_x + float(rng.normal(0.0, 0.4)), zero_y + float(rng.normal(0.0, 0.4))]
        for _ in range(ZERO_ORDER_REPEAT)
    ]
    arr = np.array(measurements, dtype=np.float64)
    mean = arr.mean(axis=0)
    std = float(np.sqrt(((arr - mean) ** 2).sum(axis=1).mean()))

    sensor_h, sensor_w = 1944, 2592
    candidates = build_roi_candidates(zero_x, zero_y, sensor_h, sensor_w)

    steps = []
    synthetic_full_scale = float((1 << CAMERA_BIT_DEPTH) - 1)
    for exposure_ms in EXPOSURE_LADDER_MS:
        peak_gray = _synthetic_peak_gray(exposure_ms)
        steps.append(
            ExposureStep(
                exposure_ms=exposure_ms,
                effective_exposure_ms=exposure_ms,
                peak_raw=round(peak_gray * synthetic_full_scale / 255.0, 2),
                peak_gray=round(peak_gray, 2),
                floor_median=15.0,
                floor_sigma=1.5,
                saturated=False,
                within_window=RECOMMENDED_PEAK_RANGE[0]
                <= peak_gray
                <= RECOMMENDED_PEAK_RANGE[1],
            )
        )

    record: dict[str, Any] = {
        **config,
        "camera": {
            "model": "MER2-507-23M",
            "serial": "SYNTHETIC-DRYRUN",
            "sensor_shape": [sensor_h, sensor_w],
            "exposure_ms": 20.0,
            "exposure_range": [0.02, 1000.0],
            "exposure_increment_ms": 0.02,
            "exposure_range_raw": {
                "min": 20,
                "max": 1000000,
                "inc": 20,
                "note": "dry-run 合成值，非设备回读",
            },
            "bit_depth": CAMERA_BIT_DEPTH,
            "full_scale": float((1 << CAMERA_BIT_DEPTH) - 1),
            "error": None,
        },
        "slm": {
            "serial": "SYNTHETIC-DRYRUN",
            "serial_source": "dry-run (no device readback)",
            "wavelength_nm": 1064,
            "two_pi_gray": 993,
            "drive_board": "32.5",
            "option_board": "28.1",
            "temperature_c": [32.5, 28.1],
            "require_drive_board": "OK",
            "error": None,
        },
        "zero_order": {
            "measurements": measurements,
            "mean": [float(mean[0]), float(mean[1])],
            "std_px": round(std, 3),
            "reproducible": bool(std <= ZERO_ORDER_REPRO_TOL_PX),
            "tol_px": ZERO_ORDER_REPRO_TOL_PX,
            "exposure_ms": [ZERO_ORDER_EXPOSURE_CANDIDATES_MS[0]] * ZERO_ORDER_REPEAT,
            "unsaturated": True,
            "note": "合成数据，非实测",
        },
        "roi_candidates": [
            {
                "roi_size": list(c.roi_size),
                "cx": round(c.cx, 1),
                "cy": round(c.cy, 1),
                "x0": c.x0,
                "y0": c.y0,
                "x1": c.x1,
                "y1": c.y1,
                "margin_px": round(c.margin_px, 1),
                "zero_order_distance_px": round(c.zero_order_distance_px, 1),
                "fits_sensor": c.fits_sensor,
                "warnings": c.warnings,
                "target_margin_150": target_margin(c, 150.0),
                "target_margin_190": target_margin(c, 190.0),
                "target_margin_200": target_margin(c, 200.0),
                "target_margin_280": target_margin(c, 280.0),
            }
            for c in candidates
        ],
        "exposure_ladder": [
            {
                "exposure_ms": s.exposure_ms,
                "effective_exposure_ms": s.effective_exposure_ms,
                "peak_raw": s.peak_raw,
                "peak_gray_0_255": s.peak_gray,
                "floor_median": s.floor_median,
                "floor_sigma": s.floor_sigma,
                "saturated": s.saturated,
                "within_recommended_window": s.within_window,
                "repeat_peaks_raw": [s.peak_raw for _ in range(EXPOSURE_LADDER_REPEATS)],
                "repeat_effective_exposure_ms": [s.effective_exposure_ms]
                * EXPOSURE_LADDER_REPEATS,
                "repeat_peak_std_raw": 0.0,
                "error": None,
            }
            for s in steps
        ],
        "ladder_analysis": analyse_ladder(steps),
        "saturation_probe": [
            {
                "exposure_ms": e,
                "effective_exposure_ms": e,
                "peak_raw": round(
                    _synthetic_peak_gray(e) * synthetic_full_scale / 255.0, 2
                ),
                "saturated": False,
                "note": "dry-run 合成占位",
            }
            for e in EXPOSURE_SATURATION_PROBE_MS
        ],
        "lock": {
            "acquired": False,
            "held": False,
            "released": False,
            "lock_free_after": True,
            "error": None,
            "note": "dry-run 不取锁",
        },
        "pass_conditions": {
            "zero_order_reproducible": bool(std <= ZERO_ORDER_REPRO_TOL_PX),
            "roi_reproducible": True,
            "ladder_monotonic": True,
            "zero_saturation": True,
        },
        "release_evidence": {
            "lock_released": True,
            "lock_free_after": True,
            "sentinel_path": str(ROOT / "data/debug/bench.lock"),
            "released_at": _utc_now(),
            "note": "dry-run 未持锁，无需释放",
        },
        "errors": [],
    }
    record["pass_conditions"]["all_pass"] = all(
        v is True for k, v in record["pass_conditions"].items() if k != "all_pass"
    )

    _write_outputs(None, out, record, config)
    print(f"[dry-run] 已写入 {out}（未触碰任何设备）")
    return 0


def _synthetic_peak_gray(exposure_ms: float) -> float:
    """曝光 -> 0-255 灰度峰值的单调占位映射，覆盖建议窗口与历史工作点。

    0.062 ms 处约 150 灰度（落在 100-200 建议窗内），1.000 ms 仍低于满量程
    以保证 dry-run 阶梯全部不饱和。
    """
    gray_per_ms = 150.0 / 0.062
    return min(gray_per_ms * exposure_ms, 240.0)


def _execute(args: argparse.Namespace, out: Path, config: dict[str, Any]) -> int:
    """完整流程：取锁 -> 设备预检 -> 零级 -> ROI -> 曝光阶梯 -> 释放。"""
    from ao_shaping.tools.kernels.device_mutex import DeviceLock  # type: ignore

    record: dict[str, Any] = {
        **config,
        "camera": None,
        "slm": None,
        "zero_order": {
            "measurements": [],
            "mean": None,
            "std_px": None,
            "reproducible": None,
            "tol_px": ZERO_ORDER_REPRO_TOL_PX,
        },
        "roi_candidates": [],
        "exposure_ladder": [],
        "ladder_analysis": None,
        "saturation_probe": [],
        "lock": {
            "acquired": False,
            "held": False,
            "released": False,
            "lock_free_after": False,
            "error": None,
        },
        "pass_conditions": {
            "zero_order_reproducible": None,
            "roi_reproducible": None,
            "ladder_monotonic": None,
            "zero_saturation": None,
            "all_pass": None,
        },
        "release_evidence": None,
        "errors": [],
    }

    lock: Any = None
    cam: Any = None
    slm: Any = None
    exit_code = 0

    try:
        # ---- 设备纪律：锁 ----
        lock = DeviceLock.default("bench")
        record["lock"]["path"] = str(lock.path)
        record["lock"]["acquired"] = lock.acquire(timeout=args.wait_until_idle)
        if not record["lock"]["acquired"]:
            record["lock"]["error"] = (
                f"无法在 {args.wait_until_idle}s 内获取 bench 锁: {lock.holder()}"
            )
            record["errors"].append(record["lock"]["error"])
            _write_outputs(args, out, record, config, lock)
            return 2

        record["lock"]["held"] = lock._held
        # 写 bench.lock 哨兵
        sentinel = ROOT / "data/debug/bench.lock"
        sentinel.write_text(
            json.dumps(
                {
                    "holder": "offaxis_stage0_calib_20261225",
                    "acquired_at": _utc_now(),
                    "pid": __import__("os").getpid(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        if args.post_acquire_delay_s > 0:
            time.sleep(args.post_acquire_delay_s)

        # ---- 预检：相机 ----
        if args.execute:
            try:
                cam, cam_info = open_camera_for_probe(
                    args.cam_type, args.cam_id, args.bit_depth
                )
                record["camera"] = {
                    "model": cam_info.model,
                    "serial": cam_info.serial,
                    "sensor_shape": list(cam_info.sensor_shape)
                    if cam_info.sensor_shape
                    else None,
                    "exposure_ms": cam_info.exposure_ms,
                    "exposure_range": list(cam_info.exposure_range)
                    if cam_info.exposure_range
                    else None,
                    "exposure_increment_ms": cam_info.exposure_increment_ms,
                    "exposure_range_raw": cam_info.exposure_range_raw,
                    "bit_depth": cam_info.bit_depth,
                    "full_scale": cam_info.full_scale,
                    "error": cam_info.error,
                }
                if cam_info.error:
                    record["errors"].append(f"相机身份读取失败: {cam_info.error}")
            except Exception as exc:
                record["errors"].append(f"相机打开失败: {type(exc).__name__}: {exc}")
                _atomic_json(out / "record.json", record)
                return 2

        # ---- 预检：SLM ----
        if args.execute:
            try:
                slm, slm_info = open_slm_for_probe(args.slm_number)
                record["slm"] = {
                    "serial": slm_info.serial,
                    "serial_source": slm_info.serial_source,
                    "wavelength_nm": slm_info.wavelength_nm,
                    "two_pi_gray": slm_info.two_pi_gray,
                    "drive_board": slm_info.drive_board,
                    "option_board": slm_info.option_board,
                    "temperature_c": list(slm_info.temperature_c)
                    if slm_info.temperature_c
                    else None,
                    "require_drive_board": slm_info.require_drive_board,
                    "error": slm_info.error,
                }
                if slm_info.error:
                    record["errors"].append(f"SLM 预检失败: {slm_info.error}")
            except Exception as exc:
                record["errors"].append(f"SLM 预检异常: {type(exc).__name__}: {exc}")
                _atomic_json(out / "record.json", record)
                return 2

        # ---- 身份门禁 ----
        identity_ok = True
        if args.execute:
            expected = config["expected_serial"]
            actual = record["slm"]["serial"] if record["slm"] else None
            if expected and actual and actual != expected:
                identity_ok = False
                record["errors"].append(
                    f"SLM 序列号不匹配: 注册={expected}, 实测={actual}; 释放停机不重试"
                )
            if record["slm"] and record["slm"].get("error"):
                identity_ok = False
        record["identity_passed"] = identity_ok
        if not identity_ok:
            _atomic_json(out / "record.json", record)
            return 2

        # ---- 零级位置（全幅零相位）----
        if args.execute and cam is not None:
            measurements: list[tuple[float, float]] = []
            exposures_used: list[float] = []
            for i in range(args.repeat):
                try:
                    frame, exposure_ms = capture_zero_order_frame(cam, out, i)
                except RuntimeError as exc:
                    record["errors"].append(f"零级定位失败: {exc}")
                    break
                exposures_used.append(exposure_ms)
                peak, fwhm, x, y = measure_zero_order(frame)
                measurements.append((x, y))
            if len(measurements) == args.repeat:
                arr = np.array(measurements)
                mean = arr.mean(axis=0)
                std = float(np.sqrt(((arr - mean) ** 2).sum(axis=1).mean()))
                reproducible = std <= ZERO_ORDER_REPRO_TOL_PX
                record["zero_order"] = {
                    "measurements": [
                        [float(a), float(b)] for a, b in measurements
                    ],
                    "mean": [float(mean[0]), float(mean[1])],
                    "std_px": std,
                    "reproducible": bool(reproducible),
                    "tol_px": ZERO_ORDER_REPRO_TOL_PX,
                    "exposure_ms": exposures_used,
                    "unsaturated": True,
                }
                if not reproducible:
                    record["errors"].append(
                        f"零级位置不可复现: std={std:.2f}px > 容差 {ZERO_ORDER_REPRO_TOL_PX}px"
                    )
            else:
                record["zero_order"]["reproducible"] = False
                record["errors"].append(
                    f"零级定位帧不足: {len(measurements)}/{args.repeat}"
                )

        # ---- 候选 ROI ----
        zero_x, zero_y = (
            record["zero_order"]["mean"]
            if record["zero_order"]["mean"] is not None
            else (0.0, 0.0)
        )
        sensor_h, sensor_w = (
            record["camera"]["sensor_shape"]
            if record["camera"] and record["camera"].get("sensor_shape")
            else (1944, 2592)
        )
        candidates = build_roi_candidates(zero_x, zero_y, sensor_h, sensor_w)
        for c in candidates:
            record["roi_candidates"].append(
                {
                    "roi_size": list(c.roi_size),
                    "cx": round(c.cx, 1),
                    "cy": round(c.cy, 1),
                    "x0": c.x0,
                    "y0": c.y0,
                    "x1": c.x1,
                    "y1": c.y1,
                    "margin_px": round(c.margin_px, 1),
                    "zero_order_distance_px": round(c.zero_order_distance_px, 1),
                    "fits_sensor": c.fits_sensor,
                    "warnings": c.warnings,
                    "target_margin_150": target_margin(c, 150.0),
                    "target_margin_190": target_margin(c, 190.0),
                    "target_margin_200": target_margin(c, 200.0),
                    "target_margin_280": target_margin(c, 280.0),
                }
            )

        # ---- 曝光阶梯 ----
        if args.execute and cam is not None:
            from ao_shaping.drivers.ccd.common import (  # type: ignore
                full_scale,
                is_saturated,
                normalize_peak_to_gray,
            )

            steps: list[ExposureStep] = []
            for exposure_ms in EXPOSURE_LADDER_MS:
                step = ExposureStep(exposure_ms=exposure_ms)
                try:
                    peaks_raw: list[float] = []
                    peak_gray_values: list[float] = []
                    effective_reads: list[float] = []
                    saturated_any = False
                    last_frame = None
                    for rep in range(EXPOSURE_LADDER_REPEATS):
                        frame, effective_ms = capture_frame(cam, exposure_ms)
                        effective_reads.append(effective_ms)
                        save_frame(
                            frame,
                            out,
                            f"{LADDER_PREFIX}_{int(exposure_ms * 1000)}ms_r{rep}",
                        )
                        peak, _, _, _ = measure_zero_order(frame)
                        peaks_raw.append(peak)
                        peak_gray_values.append(
                            normalize_peak_to_gray(frame, full_scale(frame, cam))
                        )
                        saturated_any = saturated_any or bool(
                            is_saturated(frame, cam)
                        )
                        last_frame = frame
                    step.repeat_peaks_raw = peaks_raw
                    step.repeat_effective_exposure_ms = effective_reads
                    step.effective_exposure_ms = float(np.mean(effective_reads))
                    step.peak_raw = float(np.mean(peaks_raw))
                    step.repeat_peak_std_raw = float(np.std(peaks_raw))
                    step.saturated = saturated_any
                    step.peak_gray = float(np.mean(peak_gray_values))
                    step.floor_median = float(np.median(last_frame))
                    step.floor_sigma = float(np.std(last_frame))
                    step.within_window = (
                        RECOMMENDED_PEAK_RANGE[0]
                        <= step.peak_gray
                        <= RECOMMENDED_PEAK_RANGE[1]
                    )
                except Exception as exc:
                    step.error = f"{type(exc).__name__}: {exc}"
                    record["errors"].append(
                        f"曝光 {exposure_ms} ms 采集失败: {step.error}"
                    )
                steps.append(step)

            record["exposure_ladder"] = [
                {
                    "exposure_ms": s.exposure_ms,
                    "effective_exposure_ms": round(s.effective_exposure_ms, 6)
                    if s.effective_exposure_ms is not None
                    else None,
                    "peak_raw": round(s.peak_raw, 2)
                    if s.peak_raw is not None
                    else None,
                    "peak_gray_0_255": round(s.peak_gray, 2)
                    if s.peak_gray is not None
                    else None,
                    "floor_median": round(s.floor_median, 2)
                    if s.floor_median is not None
                    else None,
                    "floor_sigma": round(s.floor_sigma, 2)
                    if s.floor_sigma is not None
                    else None,
                    "saturated": s.saturated,
                    "within_recommended_window": s.within_window,
                    "repeat_peaks_raw": [round(p, 2) for p in s.repeat_peaks_raw],
                    "repeat_effective_exposure_ms": [
                        round(v, 6) for v in s.repeat_effective_exposure_ms
                    ],
                    "repeat_peak_std_raw": round(s.repeat_peak_std_raw, 2)
                    if s.repeat_peak_std_raw is not None
                    else None,
                    "error": s.error,
                }
                for s in steps
            ]
            record["ladder_analysis"] = analyse_ladder(steps)

            # ---- 饱和上限探测（独立诊断段，不进入门禁） ----
            probe: list[dict[str, Any]] = []
            for exposure_ms in EXPOSURE_SATURATION_PROBE_MS:
                item: dict[str, Any] = {"exposure_ms": exposure_ms}
                try:
                    frame, effective_ms = capture_frame(cam, exposure_ms)
                    item["effective_exposure_ms"] = round(effective_ms, 6)
                    save_frame(
                        frame, out, f"satprobe_{int(exposure_ms * 1000)}ms"
                    )
                    peak, _, _, _ = measure_zero_order(frame)
                    item["peak_raw"] = round(peak, 2)
                    item["saturated"] = bool(is_saturated(frame, cam))
                except Exception as exc:
                    item["error"] = f"{type(exc).__name__}: {exc}"
                    record["errors"].append(
                        f"饱和探测 {exposure_ms} ms 采集失败: {item['error']}"
                    )
                probe.append(item)
            record["saturation_probe"] = probe

        # ---- 通过条件 ----
        pc = record["pass_conditions"]
        pc["zero_order_reproducible"] = record["zero_order"]["reproducible"]
        pc["roi_reproducible"] = True  # ROI 由零级决定，零级可复现即 ROI 可复现
        analysis = record["ladder_analysis"]
        pc["ladder_monotonic"] = analysis["monotonic"] if analysis else None
        pc["zero_saturation"] = analysis["zero_saturated"] if analysis else None
        pc["all_pass"] = all(
            v is True
            for k, v in pc.items()
            if k
            in (
                "zero_order_reproducible",
                "roi_reproducible",
                "ladder_monotonic",
                "zero_saturation",
            )
        )

        if not pc["all_pass"]:
            exit_code = 2

        record["pass_conditions"] = pc

    except Exception as exc:
        record["errors"].append(f"未捕获异常: {type(exc).__name__}: {exc}")
        exit_code = 2
    finally:
        exit_code = _write_outputs(args, out, record, config, lock, cam, slm, exit_code)

    if exit_code != 0:
        print(f"阶段0 未通过（退出码 {exit_code}）", file=sys.stderr)
        for e in record["errors"]:
            print(f"  - {e}", file=sys.stderr)
    else:
        print("阶段0 通过")
    return exit_code


def _write_outputs(
    args: argparse.Namespace | None,
    out: Path,
    record: dict[str, Any],
    config: dict[str, Any],
    lock: Any = None,
    cam: Any = None,
    slm: Any = None,
    exit_code: int = 0,
) -> int:
    """释放设备、写释放证据 + SHA256 清单 + record.json + config.json。

    ``--dry-run`` 与 ``--execute`` 共享此路径，保证两份产出的 schema 一致。
    """
    released = False
    if lock is not None and getattr(lock, "_held", False):
        try:
            lock.release()
            released = True
        except Exception as exc:
            record["errors"].append(f"释放锁失败: {type(exc).__name__}: {exc}")
    if slm is not None:
        try:
            from ao_shaping.drivers.slm.santec import _slm_win as sdk  # type: ignore

            record["slm"]["close_return"] = int(sdk.SLM_Ctrl_Close(args.slm_number))
        except Exception as exc:
            record["errors"].append(f"SLM 关闭异常: {type(exc).__name__}: {exc}")
    if cam is not None:
        try:
            cam.close()
        except Exception as exc:
            record["errors"].append(f"相机关闭异常: {type(exc).__name__}: {exc}")

    record["lock"]["released"] = released
    # 清理 bench.lock 哨兵（锁释放后，哨兵不再需要）
    sentinel = ROOT / "data/debug/bench.lock"
    if sentinel.exists():
        try:
            sentinel.unlink()
        except Exception as exc:
            record["errors"].append(
                f"无法删除哨兵 {sentinel}: {type(exc).__name__}: {exc}"
            )
    real_mutex_free = lock is None or not getattr(lock, "_held", False)
    record["lock"]["lock_free_after"] = bool(real_mutex_free and not sentinel.exists())
    if sentinel.exists():
        record["errors"].append("结束后 data/debug/bench.lock 仍存在（未释放）")
    if not real_mutex_free:
        record["errors"].append("结束后权威锁仍未释放")

    record["release_evidence"] = {
        "lock_released": released,
        "lock_free_after": record["lock"]["lock_free_after"],
        "sentinel_path": str(sentinel),
        "released_at": _utc_now(),
    }

    # 写 device_release.json（独立于 record.json，便于门禁检查）
    _atomic_json(
        out / "device_release.json",
        {
            "purpose": "offaxis_stage0_device_release",
            "lock_released": released,
            "lock_free_after": record["lock"]["lock_free_after"],
            "released_at": _utc_now(),
            "errors": [
                e for e in record["errors"] if "释放" in e or "关闭" in e or "锁" in e
            ],
        },
    )

    # SHA256 摘要
    manifest = []
    for p in sorted(out.glob("*")):
        if p.name in ("SHA256SUMS",):
            continue
        if p.is_file():
            manifest.append(f"{sha256_file(p)}  {p.name}")
    (out / "SHA256SUMS").write_text("\n".join(manifest) + "\n", encoding="utf-8")

    _atomic_json(out / "record.json", record)
    _atomic_json(out / "config.json", config)
    return exit_code


def main() -> int:
    ap = argparse.ArgumentParser(description="离轴整形扩展阶段0：新ROI与曝光标定")
    ap.add_argument(
        "--execute", action="store_true", help="打开设备并采集（缺省为 dry-run）"
    )
    ap.add_argument("--dry-run", action="store_true", help="合成自测模式（不触设备）")
    ap.add_argument("--out", type=Path, required=True, help="证据落盘目录")
    ap.add_argument("--slm-number", type=int, default=1, help="SLM 编号")
    ap.add_argument("--cam-type", type=str, default="daheng", help="相机类型")
    ap.add_argument("--cam-id", type=int, default=0, help="相机下标")
    ap.add_argument(
        "--bit-depth",
        type=int,
        default=CAMERA_BIT_DEPTH,
        help="相机位深（满量程唯一来源；回读不符即报错，不静默回落）",
    )
    ap.add_argument(
        "--repeat", type=int, default=ZERO_ORDER_REPEAT, help="零级位置重复采集次数"
    )
    ap.add_argument(
        "--wait-until-idle",
        type=int,
        default=3600,
        help="等待设备空闲的最长秒数（传给 DeviceLock.acquire）",
    )
    ap.add_argument(
        "--post-acquire-delay-s",
        type=int,
        default=210,
        help="获取锁后的额外等待秒数（设备纪律）",
    )
    args = ap.parse_args()

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "purpose": "offaxis_stage0_calib",
        "timestamp_local": datetime.now().astimezone().isoformat(),
        "timestamp_utc": _utc_now(),
        "git_head": _run(["git", "rev-parse", "HEAD"]),
        "script_sha256": sha256_file(Path(__file__)),
        "command": [sys.executable, *sys.argv],
        "execute": args.execute,
        "dry_run": args.dry_run,
        "slm_number": args.slm_number,
        "cam_type": args.cam_type,
        "cam_id": args.cam_id,
        "bit_depth": args.bit_depth,
        "candidate_rois": [list(r) for r in CANDIDATE_ROIS],
        "exposure_ladder_ms": list(EXPOSURE_LADDER_MS),
        "saturation_probe_ms": list(EXPOSURE_SATURATION_PROBE_MS),
        "ladder_repeats": EXPOSURE_LADDER_REPEATS,
        "zero_order_repeat": args.repeat,
        "wait_until_idle_s": args.wait_until_idle,
        "post_acquire_delay_s": args.post_acquire_delay_s,
        "expected_serial": registry_expected_serial(),
        "identity_baseline": identity_baseline(),
    }

    if args.dry_run or not args.execute:
        return _dry_run(out, config)
    return _execute(args, out, config)


if __name__ == "__main__":
    sys.exit(main())
