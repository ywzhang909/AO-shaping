"""离线测量的暗帧减除、物理标尺与只读配置 (纯 numpy, 不碰相机生命周期)。

默认配置与既有分析完全等价: 不减暗帧、不给节距、``background=None`` 仍由
:func:`analyze_frame` 走帧内中值背景估算。暗场与物理标尺仅用于文件加载的离线
图像, 不改变实时相机采集链路。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.gui.ccd.beam_quality.analyzer import FrameMetrics

#: 只读测量配置的环境变量名 (指向 JSON 文件)
MEASUREMENT_CONFIG_ENV = "AO_BEAM_QUALITY_MEASUREMENT_CONFIG"

#: 离线图像读取后缀 (numpy 数组与 Qt 支持的常见位图格式)
IMAGE_SUFFIXES = (".npy", ".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg")


@dataclass(frozen=True, slots=True)
class MeasurementConfig:
    """只读测量配置。

    ``pixel_pitch_um`` 为相机像元节距 (μm/px); ``use_dark`` 与 ``dark_frame``
    只在离线文件加载路径生效。配置对象创建后不可变, 界面不提供写入入口。
    """

    pixel_pitch_um: float | None = None
    use_dark: bool = False
    dark_frame: np.ndarray | None = None
    dark_source: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedFrame:
    """离线分析前的帧及其背景口径。"""

    frame: np.ndarray
    background: float | None
    background_source: str


def _as_gray_array(img: Any) -> np.ndarray:
    """转为 2D 灰度数组并保留原 dtype, 校验非空且全有限。

    保留 dtype 是为了让调用方能用 ``full_scale(raw)`` 恢复原始满量程
    (uint16 → 65535), 而不是被 float 回退值 255 覆盖。
    """
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("离线图像必须是非空的二维灰度帧")
    if not np.all(np.isfinite(arr)):
        raise ValueError("离线图像含 NaN/Inf, 无法分析")
    return arr


def _as_gray_2d(img: Any) -> np.ndarray:
    """把输入转为 2D float64 灰度帧, 校验非空且全有限。"""
    return _as_gray_array(img).astype(np.float64)


def read_image_file(path: str | Path) -> np.ndarray:
    """读取离线图像: ``.npy`` 直接读数组, 其余格式经 Qt 转灰度 (惰性导入)。"""
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"离线图像不存在: {target}")
    suffix = target.suffix.lower()
    if suffix == ".npy":
        with target.open("rb") as fh:
            arr = np.load(fh, allow_pickle=False)
        return _as_gray_array(arr)
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError(f"不支持的离线图像格式: {suffix or '(无后缀)'}")

    from PySide6.QtGui import QImage

    image = QImage(str(target))
    if image.isNull():
        raise ValueError(f"无法解析离线图像: {target}")
    eight_bit = image.format() in (
        QImage.Format.Format_Grayscale8,
        QImage.Format.Format_Indexed8,
        QImage.Format.Format_Mono,
        QImage.Format.Format_MonoLSB,
    )
    if eight_bit:
        gray = image.convertToFormat(QImage.Format.Format_Grayscale8)
        row_bytes = gray.bytesPerLine()
        raw = np.frombuffer(gray.constBits(), dtype=np.uint8).reshape(
            gray.height(), row_bytes
        )[:, : gray.width()]
    else:
        gray = image.convertToFormat(QImage.Format.Format_Grayscale16)
        row_bytes = gray.bytesPerLine()
        raw = np.frombuffer(gray.constBits(), dtype=np.uint16).reshape(
            gray.height(), row_bytes // 2
        )[:, : gray.width()]
    return _as_gray_array(raw)


def apply_dark_frame(frame: Any, dark_frame: Any) -> np.ndarray:
    """逐像素减暗帧, 不做负值裁剪, 以保持与显式 background 的解析等价。"""
    arr = _as_gray_2d(frame)
    dark = _as_gray_2d(dark_frame)
    if arr.shape != dark.shape:
        raise ValueError("暗帧尺寸必须与分析帧一致")
    return arr - dark


def background_source_label(config: MeasurementConfig) -> str:
    """并列显示两种背景来源及其启用状态 (界面与导出共用)。"""
    dark_desc = config.dark_source or "未指定暗帧"
    if config.use_dark:
        return f"启用: 暗帧减除 ({dark_desc}, background=0.0) | 未启用: 帧内中值估算"
    return f"启用: 帧内中值估算 | 未启用: 暗帧减除 ({dark_desc})"


def prepare_measurement_frame(frame: Any, config: MeasurementConfig) -> PreparedFrame:
    """按只读配置准备离线帧。

    启用暗场时先减暗帧再交给 ``analyze_frame(..., background=0.0)``; 默认配置
    原样返回帧并让 ``background=None`` 走既有帧内中值估算。
    """
    if config.use_dark:
        if config.dark_frame is None:
            raise ValueError("已启用暗场但没有可用暗帧")
        return PreparedFrame(
            frame=apply_dark_frame(frame, config.dark_frame),
            background=0.0,
            background_source=background_source_label(config),
        )
    return PreparedFrame(
        frame=_as_gray_2d(frame),
        background=None,
        background_source=background_source_label(config),
    )


def load_measurement_config(path: str | Path | None = None) -> MeasurementConfig:
    """从只读 JSON 文件加载离线测量配置; 未配置时返回默认值。

    JSON 字段: ``pixel_pitch_um`` (正数)、``use_dark`` (布尔)、
    ``dark_frame`` (暗帧文件路径, 相对路径相对配置文件所在目录)。
    """
    config_path = (
        Path(path) if path is not None else os.environ.get(MEASUREMENT_CONFIG_ENV, "")
    )
    if not str(config_path):
        return MeasurementConfig()
    target = Path(config_path)
    if not target.is_file():
        raise ValueError(f"测量配置文件不存在: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("测量配置必须是 JSON 对象")

    pitch = raw.get("pixel_pitch_um")
    if pitch is not None:
        try:
            pitch = float(pitch)
        except (TypeError, ValueError) as exc:
            raise ValueError("pixel_pitch_um 必须是有限正数") from exc
        if not (math.isfinite(pitch) and pitch > 0.0):
            raise ValueError("pixel_pitch_um 必须是有限正数")

    use_dark = bool(raw.get("use_dark", False))
    dark_source = raw.get("dark_frame")
    dark_frame: np.ndarray | None = None
    if dark_source is not None:
        dark_path = Path(str(dark_source))
        if not dark_path.is_absolute():
            dark_path = target.parent / dark_path
        dark_source = str(dark_path)
        if use_dark:
            dark_frame = read_image_file(dark_path)
    if use_dark and dark_frame is None:
        raise ValueError("use_dark 已启用但未提供 dark_frame")

    return MeasurementConfig(
        pixel_pitch_um=pitch,
        use_dark=use_dark,
        dark_frame=dark_frame,
        dark_source=dark_source,
    )


def format_scale_text(
    metrics: FrameMetrics, pixel_pitch_um: float | None = None
) -> str:
    """以 px 为主展示尺度; 有节距时并列给出 μm 换算。"""
    ellipse = metrics.ellipse
    if ellipse is None:
        return "尺度: — (px)"
    pitch = pixel_pitch_um
    text = (
        f"半轴 a={ellipse.semi_major:.1f} px, b={ellipse.semi_minor:.1f} px "
        f"| 全宽 {ellipse.fwhm_major:.1f} × {ellipse.fwhm_minor:.1f} px"
    )
    if pitch is not None and math.isfinite(pitch) and pitch > 0.0:
        text += (
            f" | a={ellipse.semi_major * pitch:.1f} μm, "
            f"b={ellipse.semi_minor * pitch:.1f} μm"
        )
    return text
