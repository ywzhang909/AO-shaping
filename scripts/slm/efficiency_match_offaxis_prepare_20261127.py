"""离线生成离轴载频整形相位并预注册（2026-11-27）。

为什么要有这个脚本
------------------
``efficiency_match_capture_20261123.py`` 只能按冻结矩阵采在轴目标；要判断
「离轴后整形效率是否仍与 blaze 匹配」，必须先把基相位搬到一个可分辨的载频
级次上，并在实验前把相位文件、位移预测、泄漏门与采集口径一起冻结。本脚本
就是这一步的离线准备端：

* 读取 ``data/debug/efficiency_match/shaping_target_panel_20261123.npy``
  （SHA256 必须仍是 ``f749c394...8116f``）；
* 在配套 JSON 的圆盘支撑域（中心 (600, 960)，半径 480 panel px）内叠加
  ``2π*(col-960)/P`` 的 raw 弧度载频（不 wrap），圆盘外保持基相位不变；
  ``P`` 默认 84.0（P=84 历史拒绝记录），正式方案用 32.0；
* 用几何 ``delta_row = -k_mean/P`` 预测 +1 级在 CCD 上的落点；
* 用现有有效采集 ``20261127_effmatch_unified_0p04`` 的 flat 帧与同曝光
  camera-library 暗帧，实测预测离轴方窗里的平相位泄漏；
* 写出派生 ``.npy``、sidecar JSON 与 ``efficiency-match-offaxis-prereg/v1``
  预注册 JSON。泄漏门不通过时**显式拒绝**（退出码 2），不静默放行。

口径与禁用
----------
纯离线：只读项目数据，不打开 SLM / CCD / 激光，不 import 任何设备驱动。
默认输出路径固定；已有文件且字节一致时幂等，内容不同则硬失败。

用法::

    python scripts/slm/efficiency_match_offaxis_prepare_20261127.py --self-test
    python scripts/slm/efficiency_match_offaxis_prepare_20261127.py --prepare
    python scripts/slm/efficiency_match_offaxis_prepare_20261127.py --self-test --period-panel-px 32
    python scripts/slm/efficiency_match_offaxis_prepare_20261127.py --prepare --period-panel-px 32
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "debug" / "efficiency_match"

BASE_PHASE_PATH = DATA_ROOT / "shaping_target_panel_20261123.npy"
BASE_META_PATH = DATA_ROOT / "shaping_target_panel_20261123.json"
DERIVED_PHASE_PATH = (
    DATA_ROOT / "shaping_target_offaxis_carrier_P84_20261127.npy"
)
DERIVED_SIDECAR_PATH = (
    DATA_ROOT / "shaping_target_offaxis_carrier_P84_20261127.json"
)
PREREG_DIR = DATA_ROOT / "offaxis_20261127_prep"
PREREG_PATH = PREREG_DIR / "preregistration.json"

# P=32 正式方案（2026-11-27 追加）。P=84 的拒绝记录必须原样保留，因此这套
# 产物使用独立路径，绝不复用/覆盖 P84 文件。
FORMAL_PERIOD_PANEL_PX = 32.0
P32_DERIVED_PHASE_PATH = (
    DATA_ROOT / "shaping_target_offaxis_carrier_P32_20261127.npy"
)
P32_DERIVED_SIDECAR_PATH = (
    DATA_ROOT / "shaping_target_offaxis_carrier_P32_20261127.json"
)
P32_PREREG_DIR = DATA_ROOT / "offaxis_20261127_prep_P32"
P32_PREREG_PATH = P32_PREREG_DIR / "preregistration.json"

LEAKAGE_RUN_DIR = DATA_ROOT / "20261127_effmatch_unified_0p04"
LEAKAGE_DARK_PATH = LEAKAGE_RUN_DIR / "raw" / "dark_library_0.04ms.npy"
LEAKAGE_ANALYSIS_PATH = LEAKAGE_RUN_DIR / "analysis.json"

BASE_SHA256 = "f749c3940de902b02d4fa8af6ba708f9834d98741b32fcfed66241a80248116f"
PANEL_SHAPE = (1200, 1920)
SUPPORT_CENTER_ROW_COL = (600.0, 960.0)
SUPPORT_RADIUS_PANEL_PX = 480.0
CARRIER_PERIOD_PANEL_PX = 84.0
CARRIER_AXIS = "panel_x"
CARRIER_SIGN = 1
K_MEAN = 7563.905366390207
ROTATION_DEG = 0.16752399978553
DELTA_ROW = -K_MEAN / CARRIER_PERIOD_PANEL_PX
DELTA_COL = 0.0
DELTA_RC = (DELTA_ROW, DELTA_COL)


def delta_rc_for_period(period: float) -> tuple[float, float]:
    """``delta_row = -k_mean/P``、``delta_col = 0`` 的 CCD 落点。"""
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError(f"载频周期必须为正有限值: {period}")
    return (-K_MEAN / float(period), DELTA_COL)


def default_paths_for_period(
    period: float,
) -> tuple[Path, Path, Path]:
    """按周期给出默认 (派生相位, sidecar, 预注册) 路径。

    P=84 严格保持历史路径；其它周期使用带 ``P<period>`` 后缀的独立路径，
    避免覆盖已冻结的 P84 证据。
    """
    if float(period) == CARRIER_PERIOD_PANEL_PX:
        return DERIVED_PHASE_PATH, DERIVED_SIDECAR_PATH, PREREG_PATH
    label = f"P{float(period):g}"
    stem = f"shaping_target_offaxis_carrier_{label}_20261127"
    derived = DATA_ROOT / f"{stem}.npy"
    sidecar = DATA_ROOT / f"{stem}.json"
    prereg = DATA_ROOT / f"offaxis_20261127_prep_{label}" / "preregistration.json"
    return derived, sidecar, prereg

R0_PX = 48.0
SIDE_PX = 61.2
PER_FRAME_RECENTER = False

LEAKAGE_GATE = 0.005
ETA_SD_MAX = 0.03
DRIFT_ROUNDS_MAX = 1
MATCH_ABS_D = 0.05
MATCH_CI95_HIGH = 0.08
SATURATION_FRACTION = 0.9

#: Santec SLM 系列稳定时间 ≤200 ms；实验命令统一传 ``--settle-s 0.2``。
SETTLE_S = 0.2
SETTLE_S_BASIS = "Santec SLM 系列稳定时间 ≤200 ms"

PREREG_SCHEMA = "efficiency-match-offaxis-prereg/v1"
SIDECAR_SCHEMA = "efficiency-match-offaxis-carrier/v1"

FORBIDDEN_MODULE_PREFIXES = (
    "gxipy",
    "santec",
    "daheng",
    "ao_shaping.drivers",
    "ao_shaping.hardware",
)


class LeakageGateError(RuntimeError):
    """平相位off-axis方窗泄漏超过预注册上限。"""


def _sha256_array(array: np.ndarray) -> str:
    """数组 ``tobytes()`` 的 SHA256（与相位采集哈希口径一致）。"""
    return hashlib.sha256(array.tobytes()).hexdigest()


def _relative(path: Path) -> str:
    """仓库内相对路径，统一用 ``/``；仓库外退回绝对 POSIX 路径。"""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def load_base_phase(path: Path = BASE_PHASE_PATH) -> np.ndarray:
    """读取并校验基相位 shape / dtype / SHA256。"""
    if not path.exists():
        raise FileNotFoundError(f"基相位不存在: {path}")
    base = np.load(path)
    if base.shape != PANEL_SHAPE:
        raise ValueError(f"基相位 shape={base.shape}，期望 {PANEL_SHAPE}")
    if base.dtype != np.float32:
        raise ValueError(f"基相位 dtype={base.dtype}，期望 float32")
    actual = _sha256_array(base)
    if actual != BASE_SHA256:
        raise ValueError(
            f"基相位 SHA256 变化: {actual} != {BASE_SHA256}"
        )
    return base


def support_mask(
    shape: tuple[int, int] = PANEL_SHAPE,
    center_row_col: tuple[float, float] = SUPPORT_CENTER_ROW_COL,
    radius: float = SUPPORT_RADIUS_PANEL_PX,
) -> np.ndarray:
    """几何圆盘支撑域（``radius`` 含边界）。"""
    rows = np.arange(shape[0], dtype=np.float64)[:, None]
    cols = np.arange(shape[1], dtype=np.float64)[None, :]
    dist2 = (rows - center_row_col[0]) ** 2 + (cols - center_row_col[1]) ** 2
    return dist2 <= radius * radius


def carrier_ramp(
    shape: tuple[int, int] = PANEL_SHAPE,
    period: float = CARRIER_PERIOD_PANEL_PX,
    center_col: float = SUPPORT_CENTER_ROW_COL[1],
    sign: int = CARRIER_SIGN,
) -> np.ndarray:
    """``2π*sign*(col-center_col)/period`` 的 raw 弧度（未 wrap）。"""
    cols = np.arange(shape[1], dtype=np.float64)
    ramp_1d = sign * 2.0 * np.pi * (cols - center_col) / period
    return np.broadcast_to(ramp_1d[None, :], shape).copy()


def build_derived_phase(
    base: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    ramp: np.ndarray | None = None,
    period: float = CARRIER_PERIOD_PANEL_PX,
) -> np.ndarray:
    """圆盘内叠加载频、圆盘外保持基相位；输出 float32 panel 相位。"""
    mask = support_mask(base.shape) if mask is None else mask
    ramp = carrier_ramp(base.shape, period=period) if ramp is None else ramp
    derived = np.array(base, dtype=np.float32, copy=True)
    derived[mask] = base[mask] + ramp[mask]
    return derived.astype(np.float32, copy=False)


def base_domain_crosscheck(base: np.ndarray) -> dict[str, Any]:
    """基相位非零域与几何支撑域交叉校验（只诊断，不改相位）。"""
    nonzero = base != 0
    rows, cols = np.nonzero(nonzero)
    if rows.size == 0:
        raise ValueError("基相位非零域为空")
    radius = np.hypot(
        rows - SUPPORT_CENTER_ROW_COL[0],
        cols - SUPPORT_CENTER_ROW_COL[1],
    )
    inside = radius <= SUPPORT_RADIUS_PANEL_PX
    bbox = {
        "row_min": int(rows.min()),
        "row_max": int(rows.max()),
        "col_min": int(cols.min()),
        "col_max": int(cols.max()),
    }
    half_row = 0.5 * (bbox["row_max"] - bbox["row_min"])
    half_col = 0.5 * (bbox["col_max"] - bbox["col_min"])
    return {
        "nonzero_pixels": int(rows.size),
        "inside_disk_pixels": int(np.count_nonzero(inside)),
        "outside_disk_pixels": int(np.count_nonzero(~inside)),
        "max_radius_panel_px": float(radius.max()),
        "bbox_row_col": bbox,
        "half_extent_panel_px": [float(half_row), float(half_col)],
        "bbox_within_half_span_480": bool(
            half_row <= SUPPORT_RADIUS_PANEL_PX
            and half_col <= SUPPORT_RADIUS_PANEL_PX
        ),
        "rule": (
            "载频只加在半径 <= 480 的圆盘内；基相位在非零域方形角上"
            "（半径 > 480）保留原值，因此支撑域外 derived-base 严格为 0。"
        ),
    }


def _square_mask(
    shape: tuple[int, int], center: tuple[float, float], side: float
) -> np.ndarray:
    """轴对齐方窗（与 analysis 端 ``square_mask`` 同口径）。"""
    rows = np.arange(shape[0], dtype=np.float64)[:, None]
    cols = np.arange(shape[1], dtype=np.float64)[None, :]
    half = side / 2.0
    return (np.abs(rows - center[0]) <= half) & (
        np.abs(cols - center[1]) <= half
    )


def _disk_mask(
    shape: tuple[int, int], center: tuple[float, float], radius: float
) -> np.ndarray:
    """圆盘掩膜（F0 积分子域）。"""
    rows = np.arange(shape[0], dtype=np.float64)[:, None]
    cols = np.arange(shape[1], dtype=np.float64)[None, :]
    return (
        (rows - center[0]) ** 2 + (cols - center[1]) ** 2
        <= radius * radius
    )


def compute_flat_window_leakage(
    run_dir: Path = LEAKAGE_RUN_DIR,
    *,
    period: float = CARRIER_PERIOD_PANEL_PX,
) -> dict[str, Any]:
    """用真实 flat 帧＋同曝光暗帧实测预测离轴方窗内的平相位泄漏。

    窗口中心固定为 ``mean(flat centers) + delta_rc(period)``
    （``per_frame_recenter`` 为 false）；F0 仍按每帧自身中心的 r0 圆盘、
    暗减后积分。默认 ``period=84`` 保持历史口径与输出结构不变。
    """
    delta_rc = delta_rc_for_period(period)
    if not run_dir.exists():
        raise FileNotFoundError(f"泄漏检查采集目录不存在: {run_dir}")
    if not LEAKAGE_ANALYSIS_PATH.exists():
        raise FileNotFoundError(f"缺少 analysis.json: {LEAKAGE_ANALYSIS_PATH}")
    if not LEAKAGE_DARK_PATH.exists():
        raise FileNotFoundError(f"缺少同曝光暗帧库: {LEAKAGE_DARK_PATH}")

    analysis = json.loads(LEAKAGE_ANALYSIS_PATH.read_text(encoding="utf-8"))
    frames = analysis.get("frames", [])
    flats = [row for row in frames if str(row.get("role", "")).startswith("flat")]
    if not flats:
        raise ValueError(f"{LEAKAGE_ANALYSIS_PATH} 中没有 flat 帧")

    dark = np.load(LEAKAGE_DARK_PATH).astype(np.float64)
    centers = np.array([row["center"] for row in flats], dtype=np.float64)
    flat_center_mean = centers.mean(axis=0)
    target_center = flat_center_mean + np.array(delta_rc, dtype=np.float64)
    box = _square_mask(dark.shape, tuple(target_center), SIDE_PX)

    per_frame: list[dict[str, Any]] = []
    f0_values: list[float] = []
    ratios: list[float] = []
    for row in flats:
        file_name = str(row["file"])
        image = np.clip(
            np.load(run_dir / "raw" / file_name).astype(np.float64) - dark,
            0.0,
            None,
        )
        frame_center = tuple(float(v) for v in row["center"])
        f0 = float(image[_disk_mask(image.shape, frame_center, R0_PX)].sum())
        leak = float(image[box].sum())
        if f0 <= 0.0:
            raise ValueError(f"{file_name} 的 F0 非正: {f0}")
        ratio = leak / f0
        f0_values.append(f0)
        ratios.append(ratio)
        per_frame.append(
            {
                "file": file_name,
                "frame_center_rc": list(frame_center),
                "f0": f0,
                "window_integral": leak,
                "ratio_to_own_f0": ratio,
            }
        )

    f0_mean = float(np.mean(f0_values))
    analysis_f0_mean = float(analysis["photometry"]["f0_mean"])
    if not np.isclose(f0_mean, analysis_f0_mean, rtol=1e-4, atol=0.0):
        raise ValueError(
            "复算 F0 均值与 analysis.json 不一致: "
            f"{f0_mean} vs {analysis_f0_mean}"
        )

    mean_ratio = float(np.mean(ratios))
    max_ratio = float(np.max(ratios))
    median_ratio = float(np.median(ratios))
    total_window_integral = float(
        sum(row["window_integral"] for row in per_frame)
    )
    aggregate_ratio = total_window_integral / (
        len(per_frame) * f0_mean
    )
    passed = bool(
        mean_ratio <= LEAKAGE_GATE
        and aggregate_ratio <= LEAKAGE_GATE
        and max_ratio <= LEAKAGE_GATE
    )
    return {
        "source_run": _relative(run_dir),
        "analysis_path": _relative(LEAKAGE_ANALYSIS_PATH),
        "dark_path": _relative(LEAKAGE_DARK_PATH),
        "flat_files": [str(row["file"]) for row in flats],
        "flat_center_mean_rc": flat_center_mean.tolist(),
        "target_center_rc": target_center.tolist(),
        "target_center_rule": "pass_flat_center_mean + delta_rc",
        "per_frame_recenter": PER_FRAME_RECENTER,
        "side_px": SIDE_PX,
        "r0_px": R0_PX,
        "window_pixels": int(np.count_nonzero(box)),
        "f0_mean": f0_mean,
        "analysis_f0_mean": analysis_f0_mean,
        "mean_ratio": mean_ratio,
        "max_ratio": max_ratio,
        "median_ratio": median_ratio,
        "total_window_integral": total_window_integral,
        "aggregate_ratio": aggregate_ratio,
        "threshold": LEAKAGE_GATE,
        "criterion": (
            "mean(flat_window_integral / own_f0) <= threshold, "
            "total_window_integral / (n * f0_mean) <= threshold, "
            "and max(frame ratio) <= threshold"
        ),
        "per_frame": per_frame,
        "passed": passed,
    }


def require_leakage_gate(
    mean_ratio: float,
    max_ratio: float | None = None,
    aggregate_ratio: float | None = None,
) -> None:
    """泄漏门硬断言；超限抛 ``LeakageGateError``。"""
    if mean_ratio > LEAKAGE_GATE:
        raise LeakageGateError(
            f"平相位离轴方窗泄漏 mean_ratio={mean_ratio:.6f} "
            f"> {LEAKAGE_GATE}"
        )
    if aggregate_ratio is not None and aggregate_ratio > LEAKAGE_GATE:
        raise LeakageGateError(
            f"平相位离轴方窗泄漏 aggregate_ratio={aggregate_ratio:.6f} "
            f"> {LEAKAGE_GATE}"
        )
    if max_ratio is not None and max_ratio > LEAKAGE_GATE:
        raise LeakageGateError(
            f"平相位离轴方窗泄漏 max_ratio={max_ratio:.6f} "
            f"> {LEAKAGE_GATE}"
        )


def _fft_shift_error_px(
    base: np.ndarray,
    derived: np.ndarray,
    *,
    pad: int = 2,
    period: float = CARRIER_PERIOD_PANEL_PX,
) -> tuple[float, list[float], list[float]]:
    """FFT 互相关量出载频位移，与几何预测 ``delta_rc`` 比误差。

    面板 ``col`` 方向载频在 FFT 的 col 频率上平移；按既有几何映射，
    面板 x 对应 CCD row，因此 FFT 坐标 ``[row, col]`` 对应的 CCD 位移为
    ``[delta_col, delta_row]``。返回 ``(max_abs_error_px, measured, expected)``。
    搜索窗按周期预测的 bin 数自适应，保证大位移（如 P=32 的约 60 bin）
    不会被 40-bin 固定窗口截掉。
    """
    delta_rc = delta_rc_for_period(period)
    radius = SUPPORT_RADIUS_PANEL_PX
    center_row, center_col = SUPPORT_CENTER_ROW_COL
    half = int(radius)
    r0 = int(center_row) - half
    c0 = int(center_col) - half
    r1 = r0 + 2 * half
    c1 = c0 + 2 * half
    mask = support_mask(base.shape)[r0:r1, c0:c1]

    n_fft = int(2 * half) * pad
    field_base = np.zeros((n_fft, n_fft), dtype=np.complex128)
    field_derived = np.zeros_like(field_base)
    field_base[: 2 * half, : 2 * half] = np.exp(
        1j * base[r0:r1, c0:c1]
    ) * mask
    field_derived[: 2 * half, : 2 * half] = np.exp(
        1j * derived[r0:r1, c0:c1]
    ) * mask

    spectrum_base = np.fft.fftshift(np.fft.fft2(field_base))
    spectrum_derived = np.fft.fftshift(np.fft.fft2(field_derived))
    cross = np.fft.fftshift(
        np.fft.ifft2(
            np.fft.fft2(np.abs(spectrum_base) ** 2)
            * np.conj(np.fft.fft2(np.abs(spectrum_derived) ** 2))
        ).real
    )

    center_bin = n_fft // 2
    scale_ccd_px_per_bin = K_MEAN / float(n_fft)
    predicted_bins = max(
        abs(delta_rc[0]), abs(delta_rc[1])
    ) / scale_ccd_px_per_bin
    search = min(
        center_bin - 1,
        max(40, int(np.ceil(predicted_bins)) + 20),
    )
    window = cross[
        center_bin - search : center_bin + search + 1,
        center_bin - search : center_bin + search + 1,
    ]
    peak_local = np.unravel_index(int(np.argmax(window)), window.shape)
    peak = (
        int(peak_local[0]) + center_bin - search,
        int(peak_local[1]) + center_bin - search,
    )

    def parabolic(values: np.ndarray) -> float:
        denom = float(values[0] - 2.0 * values[1] + values[2])
        if abs(denom) < 1e-12:
            return 0.0
        return 0.5 * float(values[0] - values[2]) / denom

    offset_row = parabolic(cross[peak[0] - 1 : peak[0] + 2, peak[1]])
    offset_col = parabolic(cross[peak[0], peak[1] - 1 : peak[1] + 2])
    shift_bins = np.array(
        [peak[0] - center_bin + offset_row, peak[1] - center_bin + offset_col],
        dtype=np.float64,
    )
    measured_axes = shift_bins * scale_ccd_px_per_bin
    expected_axes = np.array([delta_rc[1], delta_rc[0]], dtype=np.float64)
    error = float(np.max(np.abs(measured_axes - expected_axes)))
    return error, measured_axes.tolist(), expected_axes.tolist()


def _canonical_json(payload: dict[str, Any]) -> bytes:
    """确定性 JSON 字节（UTF-8、无 BOM、LF、末尾换行）。"""
    text = json.dumps(
        payload, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"
    return text.encode("utf-8")


def _existing_created_utc(path: Path) -> str | None:
    """只在文件存在且 JSON 合法时复用其 ``created_utc``。"""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("created_utc")
    return value if isinstance(value, str) else None


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_idempotent_bytes(path: Path, data: bytes, label: str) -> str:
    """字节一致则不动；不同则硬失败。"""
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"{label} 已存在且内容不同，拒绝覆盖: {path}")
        return "unchanged"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return "written"


def write_idempotent_json(
    path: Path, payload_without_time: dict[str, Any], label: str
) -> tuple[str, str]:
    """写入确定性 JSON，复用已有 ``created_utc`` 以保证幂等。"""
    created_utc = _existing_created_utc(path) or _utc_now()
    payload = dict(payload_without_time)
    payload["created_utc"] = created_utc
    data = _canonical_json(payload)
    return write_idempotent_bytes(path, data, label), created_utc


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def prepare(
    *,
    base_path: Path = BASE_PHASE_PATH,
    period: float = CARRIER_PERIOD_PANEL_PX,
    derived_path: Path | None = None,
    sidecar_path: Path | None = None,
    prereg_path: Path | None = None,
) -> int:
    """生成派生相位、sidecar 与预注册；泄漏门不通过返回 2。

    ``period`` 默认 84.0，保持历史行为与路径；传 32.0 时按
    :func:`default_paths_for_period` 落到独立的 P32 路径。显式路径参数优先。
    """
    delta_row, delta_col = delta_rc_for_period(period)
    (default_derived, default_sidecar, default_prereg) = (
        default_paths_for_period(period)
    )
    derived_path = default_derived if derived_path is None else derived_path
    sidecar_path = default_sidecar if sidecar_path is None else sidecar_path
    prereg_path = default_prereg if prereg_path is None else prereg_path
    base = load_base_phase(base_path)
    base_before_sha = _sha256_array(base)
    mask = support_mask(base.shape)
    ramp = carrier_ramp(base.shape, period=period)
    derived = build_derived_phase(base, mask=mask, ramp=ramp, period=period)

    crosscheck = base_domain_crosscheck(base)
    derived_sha = _sha256_array(derived)
    base_after_sha = _sha256_array(base)
    if base_after_sha != BASE_SHA256:
        raise RuntimeError("生成派生相位时改变了基相位 SHA256")

    npy_status = write_idempotent_bytes(
        derived_path, _npy_bytes(derived), "派生相位"
    )

    sidecar = {
        "schema": SIDECAR_SCHEMA,
        "source_base": {
            "path": _relative(base_path),
            "sha256": base_before_sha,
            "shape": list(base.shape),
            "dtype": str(base.dtype),
        },
        "derived_phase": {
            "path": _relative(derived_path),
            "sha256": derived_sha,
            "shape": list(derived.shape),
            "dtype": str(derived.dtype),
        },
        "carrier": {
            "period_panel_px": period,
            "axis": CARRIER_AXIS,
            "sign": CARRIER_SIGN,
            "formula": (
                f"2*pi*(col-960)/{period} panel-x raw radians inside the "
                "radius-480 disk; base phase kept outside"
            ),
            "unwrap_before_gray": False,
            "support": {
                "shape": "disk",
                "center_row_col": list(SUPPORT_CENTER_ROW_COL),
                "radius_panel_px": SUPPORT_RADIUS_PANEL_PX,
            },
        },
        "prediction": {
            "delta_rc": [delta_row, delta_col],
            "delta_row": delta_row,
            "delta_col": delta_col,
            "k_mean": K_MEAN,
            "rotation_deg_diagnostic_only": ROTATION_DEG,
            "target_center_rule": "pass_flat_center_mean + delta_rc",
            "side_px": SIDE_PX,
            "r0_px": R0_PX,
            "per_frame_recenter": PER_FRAME_RECENTER,
        },
        "base_domain_crosscheck": crosscheck,
    }
    sidecar_status, _ = write_idempotent_json(
        sidecar_path, sidecar, "派生相位 sidecar"
    )

    leakage = compute_flat_window_leakage(period=period)
    approved = bool(leakage["passed"])
    status = "ready_for_capture" if approved else "rejected_flat_window_leakage"

    capture = {
        "exposure_ms": 0.04,
        "dark_source": "camera_library",
        "matrix": "frozen16",
        "wait_until_idle_s": 1800,
    }
    # P=84 的冻结拒绝记录保持原字节（不重跑）；新周期产物显式冻结
    # Santec SLM 稳定时间，实验命令须传 --settle-s 0.2。
    if period != CARRIER_PERIOD_PANEL_PX:
        capture["settle_s"] = SETTLE_S
        capture["settle_s_basis"] = SETTLE_S_BASIS

    prereg = {
        "schema": PREREG_SCHEMA,
        "status": status,
        "base_phase": {
            "path": _relative(base_path),
            "sha256": base_before_sha,
            "shape": list(base.shape),
        },
        "derived_phase": {
            "path": _relative(derived_path),
            "sha256": derived_sha,
            "shape": list(derived.shape),
        },
        "carrier": {
            "period_panel_px": period,
            "axis": CARRIER_AXIS,
            "sign": CARRIER_SIGN,
            "formula": (
                f"2*pi*(col-960)/{period} panel-x raw radians inside the "
                "radius-480 disk; base phase kept outside"
            ),
            "unwrap_before_gray": False,
        },
        "prediction": {
            "delta_rc": [delta_row, delta_col],
            "k_mean": K_MEAN,
            "rotation_deg_diagnostic_only": ROTATION_DEG,
            "target_center_rule": "pass_flat_center_mean + delta_rc",
            "flat_center_mean_rc": leakage["flat_center_mean_rc"],
            "predicted_center_rc": leakage["target_center_rc"],
            "side_px": SIDE_PX,
            "r0_px": R0_PX,
            "per_frame_recenter": PER_FRAME_RECENTER,
            "flat_window_leakage": leakage,
        },
        "capture": capture,
        "gates": {
            "s0_background_max": LEAKAGE_GATE,
            "eta_sd_max": ETA_SD_MAX,
            "drift_rounds_max": DRIFT_ROUNDS_MAX,
            "match_abs_d": MATCH_ABS_D,
            "match_ci95_high": MATCH_CI95_HIGH,
            "saturation_fraction": SATURATION_FRACTION,
        },
        "provenance": {
            "new_experiment": True,
            "historical_v1_untouched": True,
            "device_occupancy": "none (offline preparation only)",
            "generated_by": _relative(Path(__file__)),
            "leakage_source_run": leakage["source_run"],
        },
    }
    if not approved:
        prereg["rejection_reason"] = (
            "flat_window_leakage mean_ratio="
            f"{leakage['mean_ratio']:.6f}, max_ratio="
            f"{leakage['max_ratio']:.6f} > gate "
            f"{LEAKAGE_GATE}; capture must not start"
        )

    prereg_status, _ = write_idempotent_json(
        prereg_path, prereg, "预注册"
    )

    print(
        f"[prepare] period={period} derived {npy_status}: "
        f"{derived_path} sha256={derived_sha}"
    )
    print(f"[prepare] sidecar {sidecar_status}: {sidecar_path}")
    print(f"[prepare] prereg {prereg_status}: {prereg_path} ({status})")
    print(
        "[prepare] leakage mean_ratio="
        f"{leakage['mean_ratio']:.6f} max_ratio={leakage['max_ratio']:.6f} "
        f"aggregate_ratio={leakage['aggregate_ratio']:.6f} "
        f"gate={LEAKAGE_GATE} passed={approved}"
    )
    print(
        f"[prepare] delta_rc=({delta_row:.6f}, {delta_col:.6f}) "
        f"predicted_center_rc={leakage['target_center_rc']}"
    )
    if not approved:
        print(
            "ERROR: flat-window leakage gate failed; preregistration is "
            "rejected and hardware capture is not authorized.",
            file=sys.stderr,
        )
        return 2
    return 0


def _check_no_device_imports() -> list[str]:
    """self-test 前提：本次进程没有加载任何设备驱动。"""
    found = [
        name
        for name in sys.modules
        if any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in FORBIDDEN_MODULE_PREFIXES
        )
    ]
    if found:
        raise AssertionError(f"self-test 加载了设备模块: {found}")
    return found


def run_self_test(
    *, period: float = CARRIER_PERIOD_PANEL_PX
) -> dict[str, Any]:
    """离线自检：不写项目、不 import 设备、验证哈希/支撑域/FFT/泄漏门。"""
    device_modules = _check_no_device_imports()

    base = load_base_phase()
    mask = support_mask(base.shape)
    ramp = carrier_ramp(base.shape, period=period)
    derived = build_derived_phase(base, mask=mask, ramp=ramp, period=period)

    if derived.shape != PANEL_SHAPE:
        raise AssertionError(f"派生相位 shape={derived.shape}")
    if not np.all(np.isfinite(derived)):
        raise AssertionError("派生相位含非有限值")

    inside = np.abs(derived[mask] - base[mask] - ramp[mask])
    outside = np.abs(derived[~mask] - base[~mask])
    if float(inside.max()) > 2e-5:
        raise AssertionError(f"支撑域内差偏离 ramp: max={inside.max()}")
    if float(outside.max()) != 0.0:
        raise AssertionError(f"支撑域外差非 0: max={outside.max()}")

    bytes_a = _npy_bytes(derived)
    bytes_b = _npy_bytes(
        build_derived_phase(base, mask=mask, ramp=ramp, period=period)
    )
    if bytes_a != bytes_b:
        raise AssertionError("派生相位字节不确定")
    derived_sha = _sha256_array(derived)

    error_px, measured, expected = _fft_shift_error_px(
        base, derived, period=period
    )
    if error_px > 1.0:
        raise AssertionError(
            "FFT 位移预测误差超 1 px: "
            f"error={error_px:.3f} measured={measured} expected={expected}"
        )

    if _sha256_array(base) != BASE_SHA256:
        raise AssertionError("自检过程中基相位 SHA256 发生变化")

    leakage = compute_flat_window_leakage(period=period)
    require_leakage_gate(0.004)
    try:
        require_leakage_gate(0.006)
    except LeakageGateError:
        pass
    else:
        raise AssertionError("泄漏门未拒绝 0.006")
    try:
        require_leakage_gate(
            leakage["mean_ratio"],
            leakage["max_ratio"],
            leakage["aggregate_ratio"],
        )
    except LeakageGateError:
        real_gate = "rejected"
    else:
        real_gate = "approved"
    expected_gate = "approved" if leakage["passed"] else "rejected"
    if real_gate != expected_gate:
        raise AssertionError(
            f"实际泄漏门结果 {real_gate} != 记录的 {expected_gate}"
        )

    return {
        "period_panel_px": period,
        "delta_rc": list(delta_rc_for_period(period)),
        "device_modules_loaded": device_modules,
        "base_sha256": BASE_SHA256,
        "derived_sha256": derived_sha,
        "shape": list(derived.shape),
        "dtype": str(derived.dtype),
        "support_inside_max_abs_diff": float(inside.max()),
        "support_outside_max_abs_diff": float(outside.max()),
        "fft_shift_error_px": error_px,
        "fft_measured_ccd_axes": measured,
        "fft_expected_ccd_axes": expected,
        "flat_window_leakage_mean_ratio": leakage["mean_ratio"],
        "flat_window_leakage_max_ratio": leakage["max_ratio"],
        "flat_window_leakage_aggregate_ratio": leakage["aggregate_ratio"],
        "flat_window_leakage_passed": leakage["passed"],
        "leakage_gate": LEAKAGE_GATE,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="离线生成离轴载频整形相位并预注册（不操作设备）"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--self-test", action="store_true", help="离线自检，不写项目文件"
    )
    group.add_argument(
        "--prepare", action="store_true", help="生成派生相位/sidecar/预注册"
    )
    parser.add_argument(
        "--period-panel-px",
        type=float,
        default=CARRIER_PERIOD_PANEL_PX,
        help=(
            "载频周期（panel px）。默认 84.0，保持历史 P84 行为与路径；"
            "正式方案用 32.0。"
        ),
    )
    parser.add_argument(
        "--derived-phase",
        type=Path,
        default=None,
        help="派生相位输出路径；省略时按周期选默认独立路径",
    )
    parser.add_argument(
        "--sidecar",
        type=Path,
        default=None,
        help="sidecar JSON 输出路径；省略时按周期选默认独立路径",
    )
    parser.add_argument(
        "--prereg-out",
        type=Path,
        default=None,
        help="预注册 JSON 输出路径；省略时按周期选默认独立路径",
    )
    args = parser.parse_args(argv)

    try:
        delta_rc_for_period(args.period_panel_px)
    except ValueError as exc:
        parser.error(str(exc))

    if args.self_test:
        report = run_self_test(period=args.period_panel_px)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    return prepare(
        period=args.period_panel_px,
        derived_path=args.derived_phase,
        sidecar_path=args.sidecar,
        prereg_path=args.prereg_out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
