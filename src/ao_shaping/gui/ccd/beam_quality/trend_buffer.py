"""光束质量趋势的环形缓冲 (纯 python + deque, 无 Qt 依赖)。

记录每次采样时刻与 :meth:`FrameMetrics.as_scalars` 给出的标量字段,
供趋势折线图与 CSV 导出使用; 采样与绘图完全解耦, 因此可以离线单测。
"""

from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from loguru import logger

# 与 analyzer.FrameMetrics.as_scalars() 的键一致; 前 10 列为历史列, 顺序不变
LEGACY_SCALAR_KEYS: tuple[str, ...] = (
    "max",
    "mean",
    "std",
    "cx",
    "cy",
    "sat_ratio",
    "semi_major",
    "semi_minor",
    # 一维高斯拟合 σ (px), 半径的高斯口径 (FWHM / 1-e²) 由它派生
    "sigma_x",
    "sigma_y",
)
#: 新增列一律追加在历史列之后, 保证旧 CSV 的列序与既有数值断言不变。
#: angle_deg / ellipticity 为半高包围椭圆口径 (非 D4σ), 属于 FrameMetrics.as_scalars()。
OPTIONAL_SCALAR_KEYS: tuple[str, ...] = (
    "angle_deg",
    "ellipticity",
)
SCALAR_KEYS: tuple[str, ...] = LEGACY_SCALAR_KEYS + OPTIONAL_SCALAR_KEYS
#: 应用层按原始帧独立统计的瞬时饱和事件 (与平均后 sat_ratio 并列, 不互相替代)。
EVENT_KEYS: tuple[str, ...] = ("sat_max", "sat_events")
#: 趋势缓冲与 CSV 的完整列集合 (标量字段 + 饱和事件字段)。
TREND_KEYS: tuple[str, ...] = SCALAR_KEYS + EVENT_KEYS
OPTIONAL_DEFAULTS: dict[str, float] = {
    "angle_deg": float("nan"),
    "ellipticity": float("nan"),
    "sat_max": float("nan"),
    "sat_events": 0.0,
}

CSV_HEADER: tuple[str, ...] = ("t_iso", "t_rel_s", *TREND_KEYS)

#: 趋势 CSV 各列口径说明 (写入导出文件的注释头, 明确半轴/全宽/瞬时饱和口径)
CSV_COLUMN_NOTES: tuple[str, ...] = (
    "t_iso=采样时刻 (ISO8601 本地时间)",
    "t_rel_s=相对首样本的秒数",
    "max/mean/std=灰度 (px 计数, 无绝对功率标定)",
    "cx/cy=定心坐标 (px, 默认椭圆拟合中心)",
    "sat_ratio=平均后画面的饱和占比 (无量纲)",
    "semi_major/semi_minor=半高包围椭圆半轴 (px, 二阶矩口径, 非 D4σ)",
    "sigma_x/sigma_y=过中心剖面一维高斯拟合 σ (px)",
    "angle_deg=半高包围椭圆方位角 (°, 瞬时值, 跨 ±90° 不做均值)",
    "ellipticity=半高包围椭圆度 semi_minor/semi_major (无量纲, 非 D4σ)",
    "sat_max=最近窗口内单帧最大饱和占比 (无量纲, 瞬时事件统计)",
    "sat_events=最近窗口内单帧饱和事件累计次数",
    "趋势图 fwhm=高斯全宽均值 2.3548σ; e2=高斯 1/e² 半宽均值 2σ (旧键公式不变);",
    "新增 fwhm_half=高斯半高半宽均值 1.1774σ; e2_full=高斯 1/e² 全宽均值 4σ",
)


@dataclass(frozen=True, slots=True)
class TrendSample:
    """一次采样的标量快照。``timestamp`` 为 monotonic 或 epoch 秒, 只要求单调。"""

    timestamp: float
    max: float
    mean: float
    std: float
    cx: float
    cy: float
    sat_ratio: float
    semi_major: float
    semi_minor: float
    sigma_x: float
    sigma_y: float
    # 新增可选列: 缺省值见 OPTIONAL_DEFAULTS, 兼容旧 CSV/旧调用方
    angle_deg: float = float("nan")
    ellipticity: float = float("nan")
    sat_max: float = float("nan")
    sat_events: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {key: float(getattr(self, key)) for key in TREND_KEYS}


def _coerce_scalars(values: Any) -> dict[str, float]:
    """接受 dict 或带 ``as_scalars()`` 的对象 (如 FrameMetrics)。

    历史 10 列必填; 新增列缺省时补 ``OPTIONAL_DEFAULTS``, 因此旧 CSV 解析
    与旧调用方 (只给历史列) 仍可直接使用。
    """
    source = values.as_scalars() if hasattr(values, "as_scalars") else values
    missing = [key for key in LEGACY_SCALAR_KEYS if key not in source]
    if missing:
        raise KeyError(f"趋势采样缺少字段: {missing}")
    result = {
        key: float(source.get(key, OPTIONAL_DEFAULTS.get(key, float("nan"))))
        for key in TREND_KEYS
    }
    return result


class TrendBuffer:
    """定长环形缓冲, 记录时间戳 + 标量指标。

    典型用法 (UI 线程)::

        buffer.append(time.monotonic(), metrics)
        recent = buffer.records(window_s=30.0)

    暂停 (``paused = True``) 时 :meth:`append` 直接丢弃新样本, 已有数据保留,
    因此图表继续显示历史曲线, 只是不再增长。
    """

    def __init__(self, maxlen: int = 3600) -> None:
        if maxlen <= 0:
            raise ValueError(f"maxlen 必须为正, 实际 {maxlen}")
        self._samples: deque[TrendSample] = deque(maxlen=maxlen)
        self._paused = False
        self._t0: float | None = None

    # ------------------------------------------------------------------ 状态
    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        self._paused = bool(value)

    def set_paused(self, paused: bool) -> bool:
        """设置暂停状态并返回设置后的值。"""
        self.paused = paused
        return self._paused

    @property
    def t0(self) -> float | None:
        """首样本时间戳 (相对时间的原点)。"""
        return self._t0

    @property
    def latest(self) -> TrendSample | None:
        return self._samples[-1] if self._samples else None

    @property
    def maxlen(self) -> int:
        return self._samples.maxlen or 0

    def __len__(self) -> int:
        return len(self._samples)

    # ---------------------------------------------------------------- 写入
    def append(self, timestamp: float, values: Any) -> TrendSample | None:
        """追加一条采样; 暂停时返回 ``None`` 且不记录。

        ``values`` 可以是 ``FrameMetrics`` 或含 :data:`SCALAR_KEYS` 全部键的映射
        (椭圆半轴缺失时传 ``float("nan")``)。
        """
        if self._paused:
            return None
        scalars = _coerce_scalars(values)
        sample = TrendSample(timestamp=float(timestamp), **scalars)
        if self._t0 is None:
            self._t0 = sample.timestamp
        self._samples.append(sample)
        return sample

    def clear(self) -> None:
        """清空全部样本, 相对时间原点一并复位。"""
        self._samples.clear()
        self._t0 = None

    # ---------------------------------------------------------------- 读取
    def records(self, window_s: float | None = None) -> list[TrendSample]:
        """按时间窗取样本, 时间原点为**最新**样本 (只看最近 window_s 秒)。

        ``window_s=None`` 表示全部。从尾部倒着收集, 命中窗口边界即停止,
        因此代价与返回条数成正比。
        """
        if window_s is None or not self._samples:
            return list(self._samples)
        if window_s <= 0:
            return []
        last = self._samples[-1].timestamp
        cut = last - float(window_s)
        picked: list[TrendSample] = []
        for sample in reversed(self._samples):
            if sample.timestamp < cut:
                break
            picked.append(sample)
        picked.reverse()
        return picked

    def relative_time(self, sample: TrendSample) -> float:
        """样本相对首个样本的秒数。"""
        if self._t0 is None:
            return 0.0
        return sample.timestamp - self._t0

    def iter_scalars(self, key: str) -> Iterable[float]:
        """按字段迭代全部样本 (方便画图前做统计)。"""
        if key not in TREND_KEYS:
            raise KeyError(f"未知字段 {key!r}, 可选: {TREND_KEYS}")
        return (float(getattr(sample, key)) for sample in self._samples)

    # ---------------------------------------------------------------- 导出
    def export_csv(self, path: str | Path) -> Path:
        """导出为 CSV (列见 :data:`CSV_HEADER`, 含椭圆方位角/椭圆度与饱和事件)。

        NaN 写成空单元格 (便于表格软件识别为缺失值), 历史列格式与列序保持不变。
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(CSV_HEADER)
            for sample in self._samples:
                data = sample.as_dict()
                writer.writerow(
                    [
                        datetime.fromtimestamp(sample.timestamp).isoformat(
                            timespec="milliseconds"
                        ),
                        f"{self.relative_time(sample):.3f}",
                        *(format_csv_scalar(key, data[key]) for key in TREND_KEYS),
                    ]
                )
        logger.info("趋势 CSV 已导出: {} ({} 条)", target, len(self._samples))
        return target


def format_csv_scalar(key: str, value: float) -> str:
    """按列格式化标量; NaN/Inf 输出空单元格, 其余沿用既有精度。"""
    number = float(value)
    if not math.isfinite(number):
        return ""
    if key in ("cx", "cy"):
        return f"{number:.2f}"
    if key == "sat_ratio":
        return f"{number:.6f}"
    if key == "sat_events":
        return f"{number:.0f}"
    return f"{number:.3f}"


def prepend_csv_notes(path: str | Path) -> None:
    """在已导出的趋势 CSV 顶部补写列口径说明注释行 (以 ``# `` 开头)。"""
    target = Path(path)
    content = target.read_text(encoding="utf-8")
    header = "\n".join(f"# {note}" for note in CSV_COLUMN_NOTES) + "\n"
    target.write_text(header + content, encoding="utf-8")
