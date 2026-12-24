"""当前帧分析结果导出 (JSON / 单行 CSV, 纯 python + numpy)。

复用趋势缓冲的 CSV 落盘机制, 把当前帧的标量、半高包围椭圆、剖面高斯拟合
与口径/曝光/时间戳一次性导出。字段以 ``_px`` / ``_gray`` / ``_um`` 后缀
标明单位, 椭圆与高斯口径在专用列/对象中写明, 不混写 D4σ 或绝对功率。
NaN/Inf 在 JSON 中写 ``null``, 在 CSV 中写空单元格。
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from ao_shaping.gui.ccd.beam_quality.analyzer import FrameMetrics

ELLIPSE_CONVENTION = "半高阈值包围椭圆 (二阶矩, 非 ISO 11146 D4σ)"
GAUSSIAN_CONVENTION = "过中心剖面一维高斯拟合 a*exp(-(x-c)^2/(2σ^2))+b"
LENGTH_UNIT = "px 为主; 配置像元节距时并列 μm"

#: 单行 CSV 的列序 (每列自带单位或口径后缀)
RESULT_CSV_HEADER: tuple[str, ...] = (
    "timestamp_iso",
    "exposure_ms",
    "source",
    "background_source",
    "pixel_pitch_um",
    "ellipse_convention",
    "gaussian_convention",
    "length_unit",
    "max_gray",
    "mean_gray",
    "std_gray",
    "sat_ratio",
    "cx_px",
    "cy_px",
    "semi_major_px",
    "semi_minor_px",
    "angle_deg",
    "ellipticity",
    "fwhm_major_px",
    "fwhm_minor_px",
    "x_sigma_px",
    "x_center_px",
    "x_amplitude_gray",
    "x_offset_gray",
    "x_r_squared",
    "x_fwhm_px",
    "y_sigma_px",
    "y_center_px",
    "y_amplitude_gray",
    "y_offset_gray",
    "y_r_squared",
    "y_fwhm_px",
    "semi_major_um",
    "semi_minor_um",
    "fwhm_major_um",
    "fwhm_minor_um",
)


def _finite(value: Any) -> float | None:
    """转 float; NaN/Inf/不可转值一律返回 ``None``。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fit_fields(fit: Any) -> dict[str, float | None]:
    if fit is None:
        return {
            "sigma_px": None,
            "center_px": None,
            "amplitude_gray": None,
            "offset_gray": None,
            "r_squared": None,
            "fwhm_px": None,
        }
    return {
        "sigma_px": _finite(fit.sigma),
        "center_px": _finite(fit.center),
        "amplitude_gray": _finite(fit.amplitude),
        "offset_gray": _finite(fit.offset),
        "r_squared": _finite(fit.r_squared),
        "fwhm_px": _finite(fit.fwhm),
    }


def build_result_record(
    metrics: FrameMetrics,
    *,
    exposure_ms: float | None = None,
    source: str = "",
    background_source: str = "",
    pixel_pitch_um: float | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """组装带口径、曝光与时间戳的当前帧结果记录。"""
    ellipse = metrics.ellipse
    pitch = _finite(pixel_pitch_um)
    if pitch is not None and pitch <= 0.0:
        pitch = None

    ellipse_px = {
        "semi_major_px": _finite(ellipse.semi_major) if ellipse else None,
        "semi_minor_px": _finite(ellipse.semi_minor) if ellipse else None,
        "angle_deg": _finite(ellipse.angle_deg) if ellipse else None,
        "ellipticity": (
            _finite(ellipse.semi_minor / ellipse.semi_major)
            if ellipse and ellipse.semi_major > 0.0
            else None
        ),
        "fwhm_major_px": _finite(ellipse.fwhm_major) if ellipse else None,
        "fwhm_minor_px": _finite(ellipse.fwhm_minor) if ellipse else None,
    }
    record: dict[str, Any] = {
        "timestamp_iso": (timestamp or datetime.now()).isoformat(
            timespec="milliseconds"
        ),
        "exposure_ms": _finite(exposure_ms),
        "source": str(source),
        "background_source": str(background_source),
        "pixel_pitch_um": pitch,
        "conventions": {
            "ellipse": ELLIPSE_CONVENTION,
            "gaussian_fit": GAUSSIAN_CONVENTION,
            "length_unit": LENGTH_UNIT,
        },
        "scalar": {
            "max_gray": _finite(metrics.max_value),
            "mean_gray": _finite(metrics.mean_value),
            "std_gray": _finite(metrics.std_value),
            "sat_ratio": _finite(metrics.sat_ratio),
            "cx_px": _finite(metrics.cx),
            "cy_px": _finite(metrics.cy),
        },
        "ellipse_px": ellipse_px,
        "gaussian_fit_px": {
            "x": _fit_fields(metrics.x_fit),
            "y": _fit_fields(metrics.y_fit),
        },
    }
    if pitch is not None:
        record["ellipse_um"] = {
            "semi_major_um": (
                None
                if ellipse_px["semi_major_px"] is None
                else ellipse_px["semi_major_px"] * pitch
            ),
            "semi_minor_um": (
                None
                if ellipse_px["semi_minor_px"] is None
                else ellipse_px["semi_minor_px"] * pitch
            ),
            "fwhm_major_um": (
                None
                if ellipse_px["fwhm_major_px"] is None
                else ellipse_px["fwhm_major_px"] * pitch
            ),
            "fwhm_minor_um": (
                None
                if ellipse_px["fwhm_minor_px"] is None
                else ellipse_px["fwhm_minor_px"] * pitch
            ),
        }
    return record


def result_record_to_csv_row(record: dict[str, Any]) -> list[Any]:
    """把结果记录摊平成 :data:`RESULT_CSV_HEADER` 对应的一行。"""
    scalar = record.get("scalar", {})
    ellipse = record.get("ellipse_px", {})
    um = record.get("ellipse_um", {})
    x_fit = record.get("gaussian_fit_px", {}).get("x", {})
    y_fit = record.get("gaussian_fit_px", {}).get("y", {})
    conventions = record.get("conventions", {})
    row: dict[str, Any] = {
        "timestamp_iso": record.get("timestamp_iso"),
        "exposure_ms": record.get("exposure_ms"),
        "source": record.get("source"),
        "background_source": record.get("background_source"),
        "pixel_pitch_um": record.get("pixel_pitch_um"),
        "ellipse_convention": conventions.get("ellipse"),
        "gaussian_convention": conventions.get("gaussian_fit"),
        "length_unit": conventions.get("length_unit"),
        **scalar,
        **ellipse,
        **{f"x_{key}": value for key, value in x_fit.items()},
        **{f"y_{key}": value for key, value in y_fit.items()},
        **um,
    }
    return ["" if row.get(key) is None else row[key] for key in RESULT_CSV_HEADER]


def export_result_json(record: dict[str, Any], path: str | Path) -> Path:
    """导出 JSON; 全部非有限浮点数写 ``null``。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    target.write_text(payload, encoding="utf-8")
    return target


def export_result_csv(record: dict[str, Any], path: str | Path) -> Path:
    """导出单行 CSV; 表头即 :data:`RESULT_CSV_HEADER`, 非有限值写空单元格。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(RESULT_CSV_HEADER)
        writer.writerow(result_record_to_csv_row(record))
    return target
