"""持续整形（矩形过渡）：INITIAL → TRANSITION → HOLD 的会话级编排。

本模块是契约 ``report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md``（2026-12-31 `5002e934` 起由 ``docs/dev/`` 迁入归档）的「核心车道」：
纯 Python + NumPy，**不 import Qt、不 import 任何驱动**（SLM / CCD 只在
:mod:`ao_shaping.gui.slm.continuous_shaping_bench` 里按需惰性导入）。

为什么需要这一层
----------------
「实测闭环动态整形」页的 :class:`~ao_shaping.gui.slm.closed_loop_shaping.ClosedLoopRunner` 是**一次**
闭环：``run()`` 的开头 ``bench.open()``、结尾 ``bench.close()``。持续整形要在一场
会话里串起 N 个路径点 + 无限保持，若每个路径点都背对背 open/close，Santec 驱动板
会假死（历史事故，见 ``libs/skills/ao-device-handbook``）。因此这里做两件事：

1. :class:`SessionBench` 包住真实设备：``open()`` 幂等、``close()`` 在会话中不真关、
   每次下发附加「停留」（不短于像素翻转估时）并落盘、每次采集落盘；
2. :class:`ContinuousShapingSession` 每个路径点新建一个 runner，把暂停/停止/确认
   请求转发给**当前** runner，并在路径点之间、保持阶段里做温度/状态门禁。

不可妥协的规矩
--------------
* **一次下发必配一帧一记录**：相位与帧都由 :class:`SessionBench` 落盘；采集失败
  （门禁不过）的轮次不会被记为完成。
* **未达标不自动跳过**：跑满 ``max_rounds_per_waypoint`` 后进入 ``waypoint_blocked``，
  等用户选 重试 / 跳过 / 中止。跳过会被显式记录为未达标。
* **达标只看实测**：取该路径点 ``summary.best_score`` 对应轮的 ``relative_l2`` /
  ``correlation``，预测分数只入记录、不进判据。
* **温度/状态**：相邻温度读数任一通道变化 > ``max_temperature_step_c``，或状态读取
  异常/非 ok → FAULT 并停止；不设绝对温度上限（项目无定义）。
* **不控制激光**：异常时沿用 runner 的既有行为，把 SLM 留在最后一个已确认相位。

线程约定
--------
:meth:`ContinuousShapingSession.run` 在 worker 线程里一次性调用；``request_*`` 从
GUI 线程调用，内部只操作 ``threading.Event`` / 互斥量，绝不跨线程碰设备句柄。
runner 的暂停只在**轮次边界**生效，这一点由契约承认，这里不另造同步协议。
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.utils.io.replay_archive import ReplayArchiveWriter

from ao_shaping.gui.slm.closed_loop_shaping import (
    CapturedFrame,
    ClosedLoopConfig,
    ClosedLoopRunner,
    FrameGate,
    GateThresholds,
    LoopEvent,
    LoopState,
    LoopSummary,
    RoundRecord,
    check_frame,
    compare_to_target,
    describe_gate,
    forward_bias,
    measured_frame_bias,
    sample_on_grid,
    score_from_metrics,
    target_field,
)
from ao_shaping.utils.slm.transition_timeline import pixel_flip_wait_s

__all__ = [
    "AcceptancePolicy",
    "ContinuousShapingSession",
    "RectangleSpec",
    "SessionBench",
    "SessionEvent",
    "SessionRecorder",
    "SessionSummary",
    "Stage",
    "TrajectoryPlan",
    "build_target",
    "check_target_against_psf",
    "frame_thumbnail",
    "predict_psf_fwhm",
    "psf_probe_grid",
]

#: SLM 编码标度：rad → gray 的整数周期（与 :mod:`transition_timeline` 同一口径）。
_MAX_GRAY_CODE = 1023
_TWO_PI = 2.0 * math.pi


class Stage(str, Enum):
    """会话阶段。顺序固定：INITIAL → TRANSITION → HOLD。"""

    INITIAL = "initial"
    TRANSITION = "transition"
    HOLD = "hold"


# --------------------------------------------------------------------------- #
# 轨迹与目标
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RectangleSpec:
    """相机像素坐标系（与 ``analysis_grid`` 同系）下的矩形。

    ``half_width`` / ``half_height`` 是**半边长**，不是直径；与
    :func:`~ao_shaping.gui.slm.closed_loop_shaping.target_field` 的
    ``half_width`` / ``half_height`` 同义。
    """

    centre_x: float
    centre_y: float
    half_width: float
    half_height: float

    def validate(self) -> None:
        """半宽/半高必须为正、四个坐标必须有限。"""
        values = {
            "centre_x": self.centre_x,
            "centre_y": self.centre_y,
            "half_width": self.half_width,
            "half_height": self.half_height,
        }
        for name, value in values.items():
            number = float(value)
            if not np.isfinite(number):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if float(self.half_width) <= 0.0:
            raise ValueError(f"half_width must be > 0, got {self.half_width!r}")
        if float(self.half_height) <= 0.0:
            raise ValueError(f"half_height must be > 0, got {self.half_height!r}")

    def lerp(self, other: "RectangleSpec", t: float) -> "RectangleSpec":
        """线性插值：``t=0`` 为本矩形，``t=1`` 为 ``other``。"""
        other.validate()
        self.validate()
        weight = float(t)
        if not np.isfinite(weight) or weight < 0.0 or weight > 1.0:
            raise ValueError(f"t must be finite and in [0, 1], got {t!r}")
        return RectangleSpec(
            centre_x=float(self.centre_x) + (float(other.centre_x) - float(self.centre_x)) * weight,
            centre_y=float(self.centre_y) + (float(other.centre_y) - float(self.centre_y)) * weight,
            half_width=float(self.half_width) + (float(other.half_width) - float(self.half_width)) * weight,
            half_height=float(self.half_height) + (float(other.half_height) - float(self.half_height)) * weight,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "centre_x": float(self.centre_x),
            "centre_y": float(self.centre_y),
            "half_width": float(self.half_width),
            "half_height": float(self.half_height),
        }


@dataclass(frozen=True)
class TrajectoryPlan:
    """路径点序列（含起点与终点，``len >= 2``）。

    步数口径：**逐参数**变化量 ``max(|Δcentre_x|, |Δcentre_y|, |Δhalf_width|,
    |Δhalf_height|) / max_step_px`` 向上取整。也就是说单步里参数各自不会走超过
    ``max_step_px`` 个 CCD 像素；矩形角点的位移上界是这部分量之和，因此角点每步
    最多走 2×``max_step_px``（中心 + 一条半边长）。这一口径写死在这里，客户端
    不各自重算。
    """

    waypoints: tuple[RectangleSpec, ...]
    max_step_px: float | None = None
    steps: int | None = None

    def __post_init__(self) -> None:
        points = tuple(self.waypoints)
        if len(points) < 2:
            raise ValueError("a trajectory needs at least the start and the final waypoint")
        for point in points:
            if not isinstance(point, RectangleSpec):
                raise TypeError(f"waypoints must be RectangleSpec, got {type(point)!r}")
            point.validate()
        if self.steps is not None:
            count = int(self.steps)
            if count < 1:
                raise ValueError("steps must be >= 1")
            if count != len(points) - 1:
                raise ValueError(
                    f"steps={count} disagrees with {len(points)} waypoints "
                    f"({len(points) - 1} steps)"
                )
        if self.max_step_px is not None:
            step_px = float(self.max_step_px)
            if not np.isfinite(step_px) or step_px <= 0.0:
                raise ValueError(f"max_step_px must be finite and positive, got {self.max_step_px!r}")

    @classmethod
    def between(
        cls,
        start: RectangleSpec,
        final: RectangleSpec,
        *,
        max_step_px: float = 4.0,
        steps: int | None = None,
    ) -> "TrajectoryPlan":
        """在 ``start`` 与 ``final`` 之间按最大单步几何变化自动估算步数。"""
        start.validate()
        final.validate()
        step_px = float(max_step_px)
        if not np.isfinite(step_px) or step_px <= 0.0:
            raise ValueError(f"max_step_px must be finite and positive, got {max_step_px!r}")
        if steps is None:
            delta = max(
                abs(float(final.centre_x) - float(start.centre_x)),
                abs(float(final.centre_y) - float(start.centre_y)),
                abs(float(final.half_width) - float(start.half_width)),
                abs(float(final.half_height) - float(start.half_height)),
            )
            count = max(1, int(math.ceil(delta / step_px - 1e-12)))
        else:
            count = int(steps)
            if count < 1:
                raise ValueError("steps must be >= 1")
        points = tuple(start.lerp(final, index / count) for index in range(count + 1))
        return cls(waypoints=points, max_step_px=step_px, steps=count)

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.waypoints),
            "steps": len(self.waypoints) - 1,
            "max_step_px": None if self.max_step_px is None else float(self.max_step_px),
            "waypoints": [point.as_dict() for point in self.waypoints],
        }


@dataclass(frozen=True)
class AcceptancePolicy:
    """一场会话的判据与节奏。开跑后不可变。

    默认值与契约逐项一致；``dwell_s`` 是用户指定的 200 ms 停留。
    """

    max_relative_l2: float = 0.5
    min_correlation: float = 0.90
    hold_degradation: float = 0.05
    dwell_s: float = 0.2
    max_rounds_per_waypoint: int = 8
    max_consecutive_gate_failures: int = 3
    hold_interval_s: float = 1.0
    hold_correction_rounds: int = 3
    #: 目标矩形边缘线性软化宽度（CCD px）。契约 §2 要求默认开启：分析网格步长
    #: 2 px，硬边缘把一个 4 px 的目标压到 1 个采样点上，形状判据只剩"运气"。
    #: 1 px 过渡 = 边界两侧各半个采样点，仍是目标矩形而不是模糊一团。
    soften_edge_px: float = 1.0
    #: 归一化场 ``cv_field`` 的下限（AND 判据）。挡掉"平场骗过 corr ≥ 0.90"：
    #: 实测平场 CV 6e-5，现场真实场 0.19–0.27；0.05 只拦平场，不拦低对比度真整形。
    min_cv_field: float = 0.05
    normalize_target_amplitude: bool = True
    #: 每步相位改动的信赖域半径（rad）。2026-11-28 探针（`probe_budget_sweep.py`，
    #: half 6 / span 12）显示这是**唯一有效**的旋钮：0.35 → corr 0.53、0.6 → 0.69、
    #: 1.0 → 0.83、2.0 → 0.90/0.93（过线）；`phase_rms_cap` 在 1.2/2.0/None 下
    #: 逐位相同，迭代 60 与 150 差异很小。0.35 让优化器几乎不动，首轮 9 轮未达标
    #: 的直接原因之一。
    max_step_rad: float = 2.0
    max_temperature_step_c: float = 2.0

    def __post_init__(self) -> None:
        finite_positive = {
            "max_relative_l2": self.max_relative_l2,
            "dwell_s": self.dwell_s,
            "hold_interval_s": self.hold_interval_s,
            "max_step_rad": self.max_step_rad,
            "max_temperature_step_c": self.max_temperature_step_c,
        }
        for name, value in finite_positive.items():
            number = float(value)
            if not np.isfinite(number) or number <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        correlation = float(self.min_correlation)
        if not np.isfinite(correlation) or correlation < -1.0 or correlation > 1.0:
            raise ValueError(f"min_correlation must be in [-1, 1], got {self.min_correlation!r}")
        degradation = float(self.hold_degradation)
        if not np.isfinite(degradation) or degradation < 0.0:
            raise ValueError(f"hold_degradation must be finite and nonnegative, got {self.hold_degradation!r}")
        soften = float(self.soften_edge_px)
        if not np.isfinite(soften) or soften < 0.0:
            raise ValueError(f"soften_edge_px must be finite and nonnegative, got {self.soften_edge_px!r}")
        min_cv_field = float(self.min_cv_field)
        if not np.isfinite(min_cv_field) or min_cv_field < 0.0:
            raise ValueError(f"min_cv_field must be finite and nonnegative, got {self.min_cv_field!r}")
        if int(self.max_rounds_per_waypoint) < 1:
            raise ValueError("max_rounds_per_waypoint must be >= 1")
        if int(self.max_consecutive_gate_failures) < 1:
            raise ValueError("max_consecutive_gate_failures must be >= 1")
        if int(self.hold_correction_rounds) < 1:
            raise ValueError("hold_correction_rounds must be >= 1")

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_relative_l2": float(self.max_relative_l2),
            "min_correlation": float(self.min_correlation),
            "hold_degradation": float(self.hold_degradation),
            "dwell_s": float(self.dwell_s),
            "max_rounds_per_waypoint": int(self.max_rounds_per_waypoint),
            "max_consecutive_gate_failures": int(self.max_consecutive_gate_failures),
            "hold_interval_s": float(self.hold_interval_s),
            "hold_correction_rounds": int(self.hold_correction_rounds),
            "soften_edge_px": float(self.soften_edge_px),
            "min_cv_field": float(self.min_cv_field),
            "normalize_target_amplitude": bool(self.normalize_target_amplitude),
            "max_step_rad": float(self.max_step_rad),
            "max_temperature_step_c": float(self.max_temperature_step_c),
        }


def build_target(
    xy: np.ndarray,
    spec: RectangleSpec,
    *,
    soften_edge_px: float = 0.0,
    normalize_amplitude: bool = True,
) -> np.ndarray:
    """在分析网格上生成目标强度场。

    ``soften_edge_px == 0`` 时逐元素等于
    ``target_field(xy, centre_xy=(centre_x, centre_y), half_width=..., half_height=...,
    shape="rect")`` —— 这是契约锁定的等价关系（有测试钉住），不是"差不多"。
    ``> 0`` 时按矩形符号距离做线性过渡：内部 1、边界 0.5、外面 ``soften_edge_px``
    之外 0，避免硬台阶在相机网格上造成采样锯齿。

    ``normalize_amplitude=True`` 把目标场均值归一为 1：面积不同的路径点之间亮度
    不再跳变（``compare_to_target`` 自身仍各自均值归一，形状判据不受影响）。
    """
    spec.validate()
    grid = np.asarray(xy, dtype=np.float64)
    if grid.ndim != 3 or grid.shape[-1] != 2:
        raise ValueError(f"xy must be (H, W, 2), got {grid.shape}")
    soften = float(soften_edge_px)
    if not np.isfinite(soften) or soften < 0.0:
        raise ValueError(f"soften_edge_px must be finite and nonnegative, got {soften_edge_px!r}")

    if soften == 0.0:
        field = target_field(
            grid,
            centre_xy=(float(spec.centre_x), float(spec.centre_y)),
            half_width=float(spec.half_width),
            half_height=float(spec.half_height),
            shape="rect",
        )
    else:
        gx = grid[..., 0] - float(spec.centre_x)
        gy = grid[..., 1] - float(spec.centre_y)
        dx = np.abs(gx) - float(spec.half_width)
        dy = np.abs(gy) - float(spec.half_height)
        # 矩形符号距离：外部为正（到角点的欧氏距离），内部为负。
        outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        signed = outside + inside
        field = np.clip(0.5 - signed / soften, 0.0, 1.0)

    field = np.asarray(field, dtype=np.float64)
    total = float(field.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("target covers no analysis-grid sample; widen the target or check the centre")
    if normalize_amplitude:
        field = field / float(field.mean())
    return field


# --------------------------------------------------------------------------- #
# PSF 预检：目标矩形不能小于物理分辨率极限
# --------------------------------------------------------------------------- #

#: ``analysis_grid`` 的采样步长（CCD px）。``analysis_grid`` 用
#: ``np.mgrid[-span:span+1:2]``，模型网格上的一个采样点等于相机上的 2 px；
#: 目标 ``half_width`` / ``half_height`` 用的是相机 px，两者换算必须乘这个步长。
ANALYSIS_GRID_STEP_PX = 2.0

#: 目标最小边长与 PSF FWHM 的允许比值。这是**告警门**，不是物理极限：低于它说明
#: 起点零相位 PSF 比目标宽，实验上不该再指望闭环把它整形成这个尺寸。但模型在宽
#: 信任域下确实能做到 —— 2026-11-28 实测模型对 12×12 px 目标（零相位 PSF 横向
#: 10.76 px / 纵向 15.34 px）给出 corr 0.90，即相位结构可以比零相位 PSF 更窄，
#: 只是这个区制不向硬件迁移。因此保留 0.5 作告警阈值，实验建议 ≥ 1.0。
MIN_EDGE_TO_PSF_RATIO = 0.5


def psf_probe_grid(
    centre_xy: tuple[float, float],
    *,
    span_px: float = 32.0,
    step_px: float = 1.0,
) -> np.ndarray:
    """PSF 预检专用采样网格：1 px 步长、以检查点 ``origin_xy`` 为中心。

    ``analysis_grid`` 的步长是 2 px，会把半高交点挤到窗口边缘之外（2026-11-28：
    span 4 / 步长 2 的 5×5 网格上 FWHM 报 4.17 px 且 ``censored=1``，而 1 px 网格
    给 10.76 px / 15.34 px）。预检需要真实分辨率，所以单独造一块细网格。

    ``centre_xy`` 是相机坐标 ``(x, y)``；返回 ``(H, W, 2)`` 的 float64 坐标数组，
    覆盖 ``centre ± span_px``、步长 ``step_px``（不超出总量时两端对称，点数
    ``floor(2 * span_px / step_px) + 1``）。
    """
    span = float(span_px)
    if not np.isfinite(span) or span <= 0.0:
        raise ValueError(f"span_px must be finite and positive, got {span_px!r}")
    step = float(step_px)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"step_px must be finite and positive, got {step_px!r}")
    count = int(np.floor(2.0 * span / step)) + 1
    offsets = (np.arange(count, dtype=np.float64) - (count - 1) / 2.0) * step
    centre_x = float(centre_xy[0])
    centre_y = float(centre_xy[1])
    grid_x, grid_y = np.meshgrid(centre_x + offsets, centre_y + offsets)
    return np.stack((grid_x, grid_y), axis=-1).astype(np.float64, copy=False)


class TargetBelowPsfError(ValueError):
    """目标矩形小于物理点扩散函数：起点相位不可能把它整形成这个尺寸。"""


def _half_max_width(profile: np.ndarray, peak: int, half: float) -> tuple[float, bool]:
    """沿一维剖面向两侧找半高交点。

    返回（宽度，单位=采样点数, 是否被窗口截断）。线性插值交点位置；找不到交点时
    （窗口内没有降到半高）按窗口边缘计宽 —— 这正是"PSF 比分析窗口还宽"的情形，
    把它当 FWHM 只会低估，所以单独用 ``censored`` 标出来。
    """
    size = int(profile.size)
    left = 0.0
    left_censored = True
    for i in range(peak, 0, -1):
        if float(profile[i - 1]) < half:
            denominator = float(profile[i]) - float(profile[i - 1])
            offset = (float(profile[i]) - half) / denominator if denominator > 0.0 else 0.0
            left = float(peak) - ((i - 1) + float(offset))
            left_censored = False
            break
    if left_censored:
        left = float(peak) + 0.5
    right = 0.0
    right_censored = True
    for i in range(peak, size - 1):
        if float(profile[i + 1]) < half:
            denominator = float(profile[i]) - float(profile[i + 1])
            offset = (float(profile[i]) - half) / denominator if denominator > 0.0 else 0.0
            right = (i + float(offset)) - float(peak)
            right_censored = False
            break
    if right_censored:
        right = (size - 1 - float(peak)) + 0.5
    return left + right, bool(left_censored or right_censored)


def predict_psf_fwhm(
    forward: Any,
    *,
    exposure_ms: float | None = None,
    step_px: float = ANALYSIS_GRID_STEP_PX,
) -> dict[str, Any]:
    """用冻结 forward 预测**零相位 PSF**，量出两个轴向的 FWHM（相机 px）。

    这是 plan-only 就能做的分辨率检查：不需要开 SLM/CCD。先减掉与形状无关的
    ``forward_bias``（否则背景平台会把半高位置整体抬高，FWHM 被低估），再取峰值
    所在行/列的剖面量半高宽。

    ``step_px`` **必须**是 ``forward`` 构造时所用采样网格的像素步长（相机 px）。
    网格过粗或过小会把半高交点截在窗口内之外，此时 ``censored=1`` 且 FWHM 被
    低估：2026-11-28 的 session 网格为 span 4 / 步长 2 px，量到 4.17 px，而同一
    PSF 在 1 px 网格上是 10.76 px（横向）/ 15.34 px（纵向）。预检请用
    :func:`psf_probe_grid` 造网格。

    返回 ``{"fwhm_px", "fwhm_px_x", "fwhm_px_y", "peak_row", "peak_col",
    "censored", "step_px", "grid_size", "probed_points", "bias"}``；``fwhm_px`` 取
    两轴较小者（判据用保守值），``probed_points`` 是实际采样网格的 ``(H, W)``。
    零相位预测在偏置之上没有信号时抛 ``ValueError``。
    """
    params = getattr(forward, "params", None)
    grid = int(getattr(params, "grid_size", 0) or 0)
    if grid <= 0:
        raise ValueError("forward has no params.grid_size; cannot predict a PSF")
    step = float(step_px)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"step_px must be finite and positive, got {step_px!r}")
    import torch

    device = getattr(forward, "device", None)
    phase = torch.zeros((grid, grid), dtype=torch.float32, device=device)
    prediction = (
        forward.predict(phase, exposure_ms=exposure_ms)
        if exposure_ms is not None
        else forward.predict(phase)
    )
    if hasattr(prediction, "detach"):
        surface = prediction.detach().to("cpu").numpy()
    else:
        surface = np.asarray(prediction)
    surface = np.asarray(surface, dtype=np.float64)
    while surface.ndim > 2:
        surface = surface[0]
    if surface.ndim != 2:
        raise ValueError(f"PSF prediction must be 2-D, got {surface.shape}")
    bias = forward_bias(forward, exposure_ms)
    field = np.clip(surface - float(bias), 0.0, None)
    peak_value = float(field.max()) if field.size else 0.0
    if not np.isfinite(peak_value) or peak_value <= 0.0:
        raise ValueError("zero-phase PSF has no signal above the forward bias")
    peak_row, peak_col = np.unravel_index(int(np.argmax(field)), field.shape)
    half = 0.5 * peak_value
    width_x, censored_x = _half_max_width(field[int(peak_row), :], int(peak_col), half)
    width_y, censored_y = _half_max_width(field[:, int(peak_col)], int(peak_row), half)
    fwhm_x = float(width_x) * step
    fwhm_y = float(width_y) * step
    return {
        "fwhm_px": float(min(fwhm_x, fwhm_y)),
        "fwhm_px_x": fwhm_x,
        "fwhm_px_y": fwhm_y,
        "peak_row": int(peak_row),
        "peak_col": int(peak_col),
        "censored": bool(censored_x or censored_y),
        "step_px": step,
        "grid_size": int(grid),
        "probed_points": (int(field.shape[0]), int(field.shape[1])),
        "bias": float(bias),
    }


def check_target_against_psf(spec: RectangleSpec, psf: Mapping[str, Any]) -> str | None:
    """目标是否小于 PSF 允许的极限：返回中文拒绝理由，合格返回 ``None``。

    判据 ``min(half_width, half_height) * 2 < MIN_EDGE_TO_PSF_RATIO * FWHM``：
    目标最小边长连半个 FWHM 都不到时，起点零相位 PSF 已经比目标宽，闭环没有
    形成目标所需的带宽（2026-11-28 的 4×4 px 目标 vs 1 px 探针网格上的
    ``FWHM_x = 15.53 px`` / ``FWHM_y = 9.86 px``）。这是**告警门**：模型侧在
    放宽信任域后能让 corr 到 0.90，但该解不迁移到实验系统，因此比例门限保持 0.5、
    实验建议 ≥1.0。
    """
    fwhm = float(psf["fwhm_px"])
    edge = 2.0 * min(float(spec.half_width), float(spec.half_height))
    if not np.isfinite(fwhm) or fwhm <= 0.0:
        return f"PSF FWHM 不可用（{psf.get('fwhm_px')!r}），无法判定目标是否可分辨"
    if edge < MIN_EDGE_TO_PSF_RATIO * fwhm:
        ratio = edge / fwhm
        return (
            f"目标最小边长 {edge:.2f} px < {MIN_EDGE_TO_PSF_RATIO:g} × PSF FWHM "
            f"{fwhm:.2f} px（边长/FWHM = {ratio:.2f}；"
            f"横向 {float(psf['fwhm_px_x']):.2f} px，纵向 {float(psf['fwhm_px_y']):.2f} px）。"
            "起点零相位 PSF 本身已比目标宽：模型侧即使靠放宽信任域把 corr 抬到 0.90，"
            "该解也不迁移到实验系统（2026-11-28 实测）。"
        )
    return None


def frame_thumbnail(frame: np.ndarray, *, max_side: int = 160) -> np.ndarray:
    """把一帧压成 ``uint8`` 缩略图，供 GUI 直接渲染（纯 NumPy，不做插值）。

    归一化**只为显示**：峰值映射到 255。指标从原始帧计算，绝不看缩略图 —— 这条
    分开写在这里，避免以后有人"顺手"用缩略图算相关。
    """
    data = np.asarray(frame)
    if data.ndim != 2 or data.size == 0:
        raise ValueError(f"frame must be a non-empty 2-D array, got {data.shape}")
    limit = max(1, int(max_side))
    values = np.nan_to_num(data.astype(np.float64), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    height, width = values.shape
    step = max(1, int(math.ceil(max(height, width) / float(limit))))
    trim_h = (height // step) * step
    trim_w = (width // step) * step
    if trim_h == 0 or trim_w == 0:
        block = values.reshape(-1, 1, -1, 1).mean(axis=(1, 3))
    else:
        block = values[:trim_h, :trim_w].reshape(trim_h // step, step, trim_w // step, step).mean(axis=(1, 3))
    peak = float(block.max()) if block.size else 0.0
    if peak > 0.0:
        block = block / peak * 255.0
    return np.clip(np.rint(block), 0.0, 255.0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 落盘
# --------------------------------------------------------------------------- #


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _jsonable(value: Any) -> Any:
    """把记录里的 numpy / Path / Enum 收敛成 JSON 可写形态。"""
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _safe_name(name: str) -> str:
    cleaned = str(name).replace("\\", "_").replace("/", "_").replace("..", "_").strip()
    return cleaned or "unnamed"


class SessionRecorder:
    """会话目录的落盘器：``config.json`` / ``records.jsonl`` / ``slm_state.jsonl`` /
    ``frames/`` / ``phases/`` / ``summary.json``。

    写入是**同步追加**，不是后台线程：落盘失败必须立刻暴露成会话故障，而不是被
    队列吞掉后留下「有下发没记录」的空洞。
    """

    def __init__(self, root: Path, *, config: Mapping[str, Any] | None = None) -> None:
        self._root = Path(root)
        self._archive = ReplayArchiveWriter(self._root, "continuous_shaping", config=_jsonable(dict(config or {})))
        self._frames = self._archive.frames
        self._phases = self._archive.phases
        self._records = self._archive.records
        self._active_phase: str | None = None
        self._slm_state = self._root / "slm_state.jsonl"
        self._config_path = self._root / "config.json"
        self._summary_path = self._root / "summary.json"
        self._lock = threading.Lock()
        self._config = dict(config or {})
        self._config_path.write_text(
            json.dumps(_jsonable(self._config), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for path in (self._records, self._slm_state):
            if not path.exists():
                path.touch()
        self._counts: dict[str, int] = {"records": 0, "phases": 0, "frames": 0, "slm_state": 0}

    @property
    def root(self) -> Path:
        return self._root

    @property
    def paths(self) -> dict[str, str]:
        return {
            "root": str(self._root),
            "config": str(self._config_path),
            "records": str(self._records),
            "slm_state": str(self._slm_state),
            "summary": str(self._summary_path),
            "frames": str(self._frames),
            "phases": str(self._phases),
        }

    @property
    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def _append_jsonl(self, path: Path, record: Mapping[str, Any]) -> None:
        line = json.dumps(_jsonable(record), ensure_ascii=False)
        with self._lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()

    def append(self, record: Mapping[str, Any]) -> None:
        row = _jsonable(record)
        with self._lock:
            kind = row.get("kind")
            if kind in ("phase", "frame") and row.get("path"):
                path = Path(row["path"]).relative_to(self._root).as_posix()
                row["path"] = row[kind] = path
                if kind == "phase":
                    self._active_phase = path
                else:
                    row["phase"] = self._active_phase
            self._archive.append(row)
            self._counts["records"] += 1

    def save_phase(self, name: str, phase: np.ndarray) -> str:
        array = np.asarray(phase)
        if array.ndim != 2:
            raise ValueError(f"phase must be 2-D, got {array.shape}")
        path = self._root / self._archive.save_phase(f"{_safe_name(name)}.npy", array)
        with self._lock:
            self._counts["phases"] += 1
        return str(path)

    def save_frame(self, name: str, frame: np.ndarray) -> str:
        array = np.asarray(frame)
        if array.ndim != 2:
            raise ValueError(f"frame must be 2-D, got {array.shape}")
        path = self._root / self._archive.save_frame(f"{_safe_name(name)}.npy", array)
        with self._lock:
            self._counts["frames"] += 1
        return str(path)

    def append_slm_state(self, state: Mapping[str, Any]) -> None:
        self._append_jsonl(self._slm_state, state)
        with self._lock:
            self._counts["slm_state"] += 1

    def write_summary(self, summary: Mapping[str, Any]) -> None:
        self._summary_path.write_text(
            json.dumps(_jsonable(summary), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


# --------------------------------------------------------------------------- #
# 设备事务：一次会话只开一次设备
# --------------------------------------------------------------------------- #


class SessionBench:
    """把任意 :class:`~ao_shaping.gui.slm.closed_loop_shaping.Bench` 包成**会话级**事务。

    * ``open()`` 幂等：整场会话只真正打开一次（背对背 open/close 会让 Santec 驱动板
      假死）。
    * ``close()`` 在会话里只是记账，**不真关**（runner 每个路径点都会调它）；会话结束
      由 :meth:`shutdown` 真关，且只关一次。
    * ``apply_phase()`` 在底层下发之后追加「停留」``max(dwell_s, 像素翻转估时)`` ——
      下限优先于用户设定的 200 ms，并在记录里标 ``dwell_clamped``。底层
      （``HardwareBench``）自己的稳定等待是"写入确认"，与停留相加，因此实际停留
      **永远不短于**两者之和的下限。每次下发都落盘相位原始码。
    * ``capture()`` 每次采集都落盘原始帧，并把最后一帧留在 ``last_captured``。
    """

    def __init__(
        self,
        bench: Any,
        *,
        recorder: SessionRecorder | None = None,
        dwell_s: float = 0.2,
        sleep: Callable[[float], None] | None = None,
        on_push: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        dwell = float(dwell_s)
        if not np.isfinite(dwell) or dwell < 0.0:
            raise ValueError(f"dwell_s must be finite and nonnegative, got {dwell_s!r}")
        self._bench = bench
        self._recorder = recorder
        self._dwell_s = dwell
        self._sleep = sleep if sleep is not None else time.sleep
        self._on_push = on_push
        self._opened = False
        self._closed = False
        self._close_calls = 0
        self._last_phase: np.ndarray | None = None
        self._phase_seq = 0
        self._frame_seq = 0
        self._dwell_total_s = 0.0
        self._dwell_floor_hits = 0
        self._last_dwell_s = 0.0
        self._last_flip_s = 0.0
        self.last_captured: CapturedFrame | None = None
        self._stage: str | None = None
        self._waypoint_index: int | None = None

    # -- 上下文 ------------------------------------------------------------ #

    def set_context(self, *, stage: str | None, waypoint_index: int | None) -> None:
        """标记后续下发/采集属于哪个阶段与路径点（只影响记录，不影响事务）。"""
        self._stage = stage
        self._waypoint_index = waypoint_index

    # -- 只读视图 ---------------------------------------------------------- #

    @property
    def inner(self) -> Any:
        return self._bench

    @property
    def opened(self) -> bool:
        return self._opened

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def close_calls(self) -> int:
        """``close()`` 的被调用次数（会话中应为 0 次真关、多次记账调用）。"""
        return self._close_calls

    @property
    def phase_count(self) -> int:
        return self._phase_seq

    @property
    def frame_count(self) -> int:
        return self._frame_seq

    @property
    def dwell_total_s(self) -> float:
        return self._dwell_total_s

    @property
    def dwell_floor_hits(self) -> int:
        return self._dwell_floor_hits

    @property
    def last_dwell_s(self) -> float:
        return self._last_dwell_s

    @property
    def last_flip_s(self) -> float:
        return self._last_flip_s

    @property
    def exposure_ms(self) -> float | None:
        value = getattr(self._bench, "exposure_ms", None)
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) and number > 0.0 else None

    def read_slm_state(self) -> dict[str, Any]:
        """转发底层 bench 的 ``read_slm_state``（没有该方法时返回 unavailable）。"""
        reader = getattr(self._bench, "read_slm_state", None)
        if not callable(reader):
            return {"read_utc": _utc_now(), "temperature_c": None, "status": "unavailable", "error": None}
        return dict(reader())

    # -- Bench 接口 -------------------------------------------------------- #

    def open(self) -> None:
        if self._closed:
            raise RuntimeError("SessionBench is closed; a session cannot reopen the device")
        if self._opened:
            return
        self._bench.open()
        self._opened = True

    def describe(self) -> dict[str, Any]:
        info = dict(self._bench.describe())
        info["session_bench"] = {
            "dwell_s": self._dwell_s,
            "phase_pushes": self._phase_seq,
            "frames": self._frame_seq,
        }
        return info

    def apply_phase(
        self, phase: np.ndarray, *, purpose: str = "candidate"
    ) -> str:
        """写相位到 SLM 并落盘。

        ``purpose`` 区分写入意图：``"candidate"`` 是待评估候选观测（须配帧），
        ``"rollback"`` 是回滚恢复已确认相位（同样须配帧，见 :meth:`capture`）。
        字段保留在记录里供审计逐字段配对。
        """
        array = np.asarray(phase, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"phase must be a 2-D control-grid array, got {array.shape}")
        flip_s = self._estimate_flip_s(array)
        dwell = max(self._dwell_s, flip_s)
        phase_id = str(self._bench.apply_phase(array))
        self._sleep(dwell)
        self._dwell_total_s += dwell
        self._last_dwell_s = dwell
        self._last_flip_s = flip_s
        if flip_s > self._dwell_s:
            self._dwell_floor_hits += 1
            logger.info(
                f"dwell 下限生效：像素翻转估时 {flip_s * 1e3:.1f} ms > 设定 {self._dwell_s * 1e3:.1f} ms"
            )
        self._last_phase = array.copy()
        self._phase_seq += 1
        name = f"{self._phase_seq:05d}_{self._stage or 'stage'}_wp{_index_tag(self._waypoint_index)}"
        record: dict[str, Any] = {
            "kind": "phase",
            "phase_id": phase_id,
            "name": name,
            "index": self._phase_seq,
            "stage": self._stage,
            "waypoint_index": self._waypoint_index,
            "purpose": purpose,
            "dwell_s": dwell,
            "dwell_set_s": self._dwell_s,
            "dwell_floor_s": flip_s,
            "dwell_clamped": bool(flip_s > self._dwell_s),
            "utc": _utc_now(),
            "monotonic_ns": time.monotonic_ns(),
        }
        if self._recorder is not None:
            record["path"] = self._recorder.save_phase(name, array)
            self._recorder.append(record)
        if self._on_push is not None:
            self._on_push(record)
        return phase_id

    def capture(self, *, purpose: str = "candidate") -> CapturedFrame:
        captured = self._bench.capture()
        self._frame_seq += 1
        self.last_captured = captured
        data = np.asarray(captured.frame)
        record: dict[str, Any] = {
            "kind": "frame",
            "index": self._frame_seq,
            "frame_id": int(captured.frame_id),
            "exposure_ms": float(captured.exposure_ms),
            "full_scale": float(captured.full_scale),
            "peak": float(data.max()) if data.size else 0.0,
            "saturated_pixels": int(np.count_nonzero(data >= 250.0 / 255.0 * float(captured.full_scale)))
            if data.size
            else 0,
            "stage": self._stage,
            "waypoint_index": self._waypoint_index,
            "purpose": purpose,
            "utc": _utc_now(),
            "monotonic_ns": int(captured.monotonic_ns),
        }
        if self._recorder is not None:
            name = f"{self._frame_seq:05d}_{self._stage or 'stage'}_wp{_index_tag(self._waypoint_index)}"
            record["path"] = self._recorder.save_frame(name, data)
            self._recorder.append(record)
        return captured

    def close(self) -> None:
        """runner 的收尾调用：只记账，不真关（真关见 :meth:`shutdown`）。"""
        self._close_calls += 1

    def shutdown(self) -> None:
        """会话结束时真关设备；幂等。"""
        if self._closed:
            return
        self._closed = True
        if not self._opened:
            return
        self._bench.close()

    # -- 内部 -------------------------------------------------------------- #

    def _estimate_flip_s(self, phase: np.ndarray) -> float:
        """按最短环绕相位差估算像素翻转时间（秒）。

        与 :func:`pixel_flip_wait_s` 同一口径：灰度差 / 满幅 × 满幅翻转时间。
        首帧没有基准，保守取满幅翻转时间。
        """
        previous = self._last_phase
        if previous is None or previous.shape != phase.shape:
            return pixel_flip_wait_s(_MAX_GRAY_CODE)
        raw = np.abs(np.mod(phase - previous, _TWO_PI))
        wrapped = np.minimum(raw, _TWO_PI - raw)
        gray_step = float(wrapped.max()) / _TWO_PI * _MAX_GRAY_CODE if wrapped.size else 0.0
        return pixel_flip_wait_s(gray_step)


def _index_tag(index: int | None) -> str:
    return "na" if index is None else f"{int(index):02d}"


# --------------------------------------------------------------------------- #
# 会话事件与摘要
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SessionEvent:
    """会话 → 页面的事件。GUI 只渲染，不推断状态。

    ``kind`` 取值见契约 §3：session_started / stage / waypoint_started / round /
    frame / waypoint_accepted / waypoint_blocked / waypoint_skipped / hold_sample /
    hold_correcting / slm_state / paused / resumed / finished / fault / log。
    """

    kind: str
    payload: Any = None


@dataclass
class SessionSummary:
    """一场会话的结果（落盘 ``summary.json`` 的字段是它的超集）。"""

    state: str
    reason: str
    session_dir: str
    waypoints: list[dict[str, Any]]
    hold_samples: int


@dataclass
class _WaypointOutcome:
    """单个路径点的内部结论。"""

    index: int
    stage: Stage
    spec: RectangleSpec
    state: str  # accepted | skipped | aborted
    metrics: dict[str, float] | None
    best_phase: np.ndarray | None
    rounds: int
    attempts: int
    reason: str


class _SessionFault(RuntimeError):
    """会话级故障。带中文原因，直接成为 ``SessionSummary.reason``。"""


# --------------------------------------------------------------------------- #
# 会话
# --------------------------------------------------------------------------- #


class ContinuousShapingSession:
    """持续整形会话：路径点闭环推进 + 保持阶段。

    生命周期由 :meth:`run` 独占；其余 ``request_*`` 方法线程安全，可在 GUI 线程调用。
    """

    def __init__(
        self,
        bench: Any,
        *,
        xy: np.ndarray,
        plan: TrajectoryPlan,
        policy: AcceptancePolicy,
        recorder: SessionRecorder,
        start_phase: np.ndarray,
        forward: Any = None,
        adapter: Any = None,
        candidate_policy: str = "auto",
        allow_target_below_psf: bool = False,
        state_provider: Callable[[], Mapping[str, Any]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        on_event: Callable[[SessionEvent], None] | None = None,
    ) -> None:
        grid = np.asarray(xy, dtype=np.float64)
        if grid.ndim != 3 or grid.shape[-1] != 2:
            raise ValueError(f"xy must be (H, W, 2), got {grid.shape}")
        phase = np.asarray(start_phase, dtype=np.float64)
        if phase.ndim != 2:
            raise ValueError(f"start_phase must be a 2-D control-grid array, got {phase.shape}")
        if not isinstance(plan, TrajectoryPlan):
            raise TypeError(f"plan must be TrajectoryPlan, got {type(plan)!r}")
        if not isinstance(policy, AcceptancePolicy):
            raise TypeError(f"policy must be AcceptancePolicy, got {type(policy)!r}")
        if candidate_policy not in {"auto", "confirm"}:
            raise ValueError("candidate_policy must be 'auto' or 'confirm'")
        if not isinstance(recorder, SessionRecorder):
            raise TypeError(f"recorder must be SessionRecorder, got {type(recorder)!r}")

        self._xy = grid
        self._plan = plan
        self._policy = policy
        self._recorder = recorder
        self._start_phase = phase.copy()
        self._forward = forward
        self._adapter = adapter
        self._candidate_policy = str(candidate_policy)
        self._allow_target_below_psf = bool(allow_target_below_psf)
        self._sleep = sleep
        self._on_event = on_event
        self._exposure_ms: float | None = None
        self._psf: dict[str, Any] | None = None
        #: 跨路径点共享的被拒候选指纹（`sha256` 前 16 位 → 首次被拒轮号）。冻结
        #: forward + 回滚同一 best 时每轮会生成逐字节相同的候选，去重必须跨路径点，
        #: 否则换路径点后又从零开始重复下发。
        self._rejected_candidate_hashes: dict[str, int] = {}
        #: 与 ``_rejected_candidate_hashes`` 配套的相位副本：候选去重按容差判等
        #: （回滚同一 best 后重新生成的相位只差数值噪声）。跨路径点共享。
        self._rejected_candidate_phases: dict[str, np.ndarray] = {}

        self.bench = bench if isinstance(bench, SessionBench) else SessionBench(
            bench,
            recorder=recorder,
            dwell_s=policy.dwell_s,
            sleep=sleep,
        )
        provider = state_provider
        if provider is None:
            candidate = getattr(self.bench, "read_slm_state", None)
            provider = candidate if callable(candidate) else None
        self._state_provider = provider
        self._last_temperatures: tuple[float, ...] | None = None

        self._lock = threading.Lock()
        self._decision: str | None = None
        self._pause = threading.Event()
        self._pause.set()
        self._stop = threading.Event()
        self._active_runner: ClosedLoopRunner | None = None
        self._stage: Stage | None = None
        self._waypoint_index: int | None = None
        self._blocked = False
        self._set_metrics: dict[str, float] | None = None
        self._hold_samples = 0
        self._hold_corrections = 0
        self._waypoint_entries: list[dict[str, Any]] = []
        self._summary: SessionSummary | None = None
        self._started_utc = ""
        self._finished_utc = ""
        self._started_ns = 0

    # -- 只读视图（GUI 用） ------------------------------------------------ #

    @property
    def session_dir(self) -> str:
        return str(self._recorder.root)

    @property
    def summary(self) -> SessionSummary | None:
        return self._summary

    @property
    def stage(self) -> Stage | None:
        return self._stage

    @property
    def waypoint_index(self) -> int | None:
        return self._waypoint_index

    @property
    def paused(self) -> bool:
        return not self._pause.is_set()

    @property
    def blocked(self) -> bool:
        return self._blocked

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    # -- 外部控制（GUI 线程） ---------------------------------------------- #

    def request_pause(self) -> None:
        """保持当前相位、不再下发新帧；runner 的暂停在**轮次边界**生效。"""
        if self._stop.is_set():
            return
        self._pause.clear()
        runner = self._active_runner
        if runner is not None:
            runner.request_pause()
        self._emit("paused", {"stage": self._stage.value if self._stage else None})

    def request_resume(self) -> None:
        self._pause.set()
        runner = self._active_runner
        if runner is not None:
            runner.request_resume()
        self._emit("resumed", {"stage": self._stage.value if self._stage else None})

    def request_stop(self) -> None:
        """停止：停线程、等线程、正常关闭设备；面板保留最后一帧，不回零。"""
        self._stop.set()
        self._pause.set()
        self._resolve_decision("abort")
        runner = self._active_runner
        if runner is not None:
            runner.request_stop()

    def request_retry(self) -> None:
        """``waypoint_blocked`` 后重试当前路径点（以已取得的最佳相位 warm start）。"""
        self._resolve_decision("retry")

    def request_skip(self) -> None:
        """记为未达标跳过并继续下一个路径点。"""
        self._resolve_decision("skip")

    def request_abort(self) -> None:
        """等价于 :meth:`request_stop`。"""
        self.request_stop()

    def request_accept(self) -> None:
        """人工确认开关（``candidate_policy="confirm"``）时接受当前候选。

        契约 §3 未列这条（「实测闭环动态整形」页的确认流本来就是人工），这里转发给当前 runner，
        属于**新增**而不是改动既有签名。
        """
        runner = self._active_runner
        if runner is not None:
            runner.request_accept()

    def request_reject(self) -> None:
        """``candidate_policy="confirm"`` 时拒绝当前候选（补充接口，见 request_accept）。"""
        runner = self._active_runner
        if runner is not None:
            runner.request_reject()

    # -- 主流程 ------------------------------------------------------------ #

    def run(self) -> SessionSummary:
        """在 worker 线程里一次性调用；返回最终摘要。"""
        if self._summary is not None:
            return self._summary
        self._started_utc = _utc_now()
        self._started_ns = time.monotonic_ns()
        try:
            # 分辨率预检放在开设备之前：目标比 PSF 还小时直接拒绝启动，不占
            # SLM/CCD/激光，也不留半场无效采集（契约 §2；plan-only 同样做）。
            self._psf = self._preflight_psf(self._resolve_exposure())
            self.bench.open()
            self._exposure_ms = self._resolve_exposure()
            self._emit(
                "session_started",
                {
                    "session_dir": self.session_dir,
                    "bench": self.bench.describe(),
                    "waypoints": self._plan.as_dict(),
                    "policy": self._policy.as_dict(),
                    "candidate_policy": self._candidate_policy,
                    "exposure_ms": self._exposure_ms,
                    "psf": self._psf,
                    "allow_target_below_psf": self._allow_target_below_psf,
                },
            )
            self._recorder.append(
                {
                    "kind": "session_started",
                    "utc": self._started_utc,
                    "plan": self._plan.as_dict(),
                    "policy": self._policy.as_dict(),
                    "candidate_policy": self._candidate_policy,
                    "exposure_ms": self._exposure_ms,
                    "psf": self._psf,
                    "allow_target_below_psf": self._allow_target_below_psf,
                }
            )
            self._sample_state("session_start")

            phase = self._start_phase
            final_metrics: dict[str, float] | None = None
            final_spec = self._plan.waypoints[-1]
            for index, spec in enumerate(self._plan.waypoints):
                if self._stop.is_set():
                    return self._finish("stopped", f"用户在路径点 {index} 开始前停止")
                stage = Stage.INITIAL if index == 0 else Stage.TRANSITION
                outcome = self._run_waypoint(index, spec, stage, phase)
                self._waypoint_entries.append(
                    {
                        "index": index,
                        "stage": stage.value,
                        "spec": spec.as_dict(),
                        "state": outcome.state,
                        "metrics": outcome.metrics,
                        "rounds": outcome.rounds,
                        "attempts": outcome.attempts,
                        "reason": outcome.reason,
                    }
                )
                if outcome.state == "aborted":
                    return self._finish("stopped", outcome.reason)
                if outcome.best_phase is not None:
                    phase = outcome.best_phase
                final_spec = spec
                if outcome.metrics is not None:
                    final_metrics = outcome.metrics

            return self._hold_loop(final_spec, phase, final_metrics)
        except _SessionFault as fault:
            self._stop.set()
            self._pause.set()
            self._emit("fault", {"reason": str(fault)})
            return self._finish("fault", str(fault))
        except Exception as exc:  # 设备异常必须变成可报告状态
            logger.exception("持续整形会话异常终止")
            self._stop.set()
            self._pause.set()
            self._emit("fault", {"reason": f"运行异常：{exc}"})
            return self._finish("fault", f"运行异常：{exc}")
        finally:
            self._active_runner = None
            try:
                self.bench.shutdown()
            except Exception as exc:  # 关闭失败不该掩盖主结论
                logger.warning(f"持续整形会话关闭设备失败：{exc}")

    # -- 路径点 ------------------------------------------------------------ #

    def _run_waypoint(
        self,
        index: int,
        spec: RectangleSpec,
        stage: Stage,
        phase: np.ndarray,
    ) -> _WaypointOutcome:
        self._set_stage(stage, index)
        self._sample_state(f"{stage.value}_wp{index:02d}_start")
        policy = self._policy
        try:
            target = build_target(
                self._xy,
                spec,
                soften_edge_px=policy.soften_edge_px,
                normalize_amplitude=policy.normalize_target_amplitude,
            )
        except ValueError as exc:
            raise _SessionFault(f"路径点 {index} 的目标不可生成：{exc}") from exc
        self._emit(
            "waypoint_started",
            {
                "index": index,
                "stage": stage.value,
                "spec": spec.as_dict(),
                "target_mean": float(np.mean(target)),
                "target_coverage": float(np.count_nonzero(target) / target.size),
            },
        )
        self._recorder.append(
            {
                "kind": "waypoint_started",
                "utc": _utc_now(),
                "index": index,
                "stage": stage.value,
                "spec": spec.as_dict(),
                "target_mean": float(np.mean(target)),
            }
        )

        attempt = 0
        current = np.asarray(phase, dtype=np.float64)
        while True:
            attempt += 1
            self._await_resume()
            if self._stop.is_set():
                return _WaypointOutcome(
                    index, stage, spec, "aborted", None, current, 0, attempt, "用户停止"
                )
            runner = self._new_runner(target, current)
            self._active_runner = runner
            loop = runner.run()
            self._active_runner = None

            if loop.state == LoopState.FAULT:
                raise _SessionFault(f"路径点 {index} 闭环故障：{loop.reason}")
            best = self._best_round(loop)
            metrics = dict(best.metrics) if best is not None and best.metrics else None
            rounds = len(loop.rounds)
            best_phase = loop.best_phase if loop.best_phase is not None else current

            if metrics is not None and self._meets_policy(metrics):
                reason = (
                    "初始阶段：起点相位实测已达标，跳过该阶段"
                    if stage is Stage.INITIAL
                    else "路径点实测达标"
                )
                payload = {
                    "index": index,
                    "stage": stage.value,
                    "attempt": attempt,
                    "rounds": rounds,
                    "metrics": metrics,
                    "reason": reason,
                }
                self._emit("waypoint_accepted", payload)
                self._recorder.append({"kind": "waypoint_accepted", "utc": _utc_now(), **payload})
                return _WaypointOutcome(
                    index, stage, spec, "accepted", metrics, np.asarray(best_phase).copy(), rounds, attempt, reason
                )

            blocked_payload = {
                "index": index,
                "stage": stage.value,
                "attempt": attempt,
                "rounds": rounds,
                "metrics": metrics,
                "reason": loop.reason,
                "policy": {
                    "max_relative_l2": float(policy.max_relative_l2),
                    "min_correlation": float(policy.min_correlation),
                    "min_cv_field": float(policy.min_cv_field),
                },
                "spec": spec.as_dict(),
            }
            decision = self._await_blocked(blocked_payload)
            if decision == "retry":
                self._emit(
                    "log",
                    {
                        "message": f"路径点 {index} 第 {attempt} 次未达标，用户选择重试",
                        "index": index,
                        "stage": stage.value,
                    },
                )
                current = np.asarray(best_phase, dtype=np.float64).copy()
                continue
            if decision == "skip":
                reason = f"用户跳过：路径点 {index} 第 {attempt} 次未达标"
                payload = {
                    "index": index,
                    "stage": stage.value,
                    "attempt": attempt,
                    "rounds": rounds,
                    "metrics": metrics,
                    "reason": reason,
                }
                self._emit("waypoint_skipped", payload)
                self._recorder.append({"kind": "waypoint_skipped", "utc": _utc_now(), **payload})
                return _WaypointOutcome(
                    index, stage, spec, "skipped", metrics, current, rounds, attempt, reason
                )
            return _WaypointOutcome(
                index,
                stage,
                spec,
                "aborted",
                metrics,
                current,
                rounds,
                attempt,
                f"用户在路径点 {index} 选择中止",
            )

    def _new_runner(self, target: np.ndarray, phase: np.ndarray) -> ClosedLoopRunner:
        policy = self._policy
        config = ClosedLoopConfig(
            xy=self._xy,
            target=np.asarray(target, dtype=np.float64),
            start_phase=np.asarray(phase, dtype=np.float64).copy(),
            max_rounds=int(policy.max_rounds_per_waypoint),
            candidate_policy=self._candidate_policy,
            max_consecutive_gate_failures=int(policy.max_consecutive_gate_failures),
            # 跑满每步最大轮次：把"无改善"的耐心拉到与轮次上限同宽，否则
            # 连续 5 轮拒绝就会提前收束，与"未达标跑满 8 轮"矛盾。
            max_rounds_without_improvement=int(policy.max_rounds_per_waypoint),
            max_step_rad=float(policy.max_step_rad),
            adapt=self._adapter is not None,
            exposure_ms=self._exposure_ms,
            # 被拒候选去重：跨路径点共享同一张指纹表。命中不下发、不取帧，只记
            # duplicate_candidate；连续 3 次相同则结束本路径点闭环转人工决策。
            reject_duplicate_candidates=True,
            max_consecutive_duplicate_candidates=3,
            rejected_candidate_hashes=self._rejected_candidate_hashes,
            rejected_candidate_phases=self._rejected_candidate_phases,
            thresholds=GateThresholds(),
        )
        return ClosedLoopRunner(
            self.bench,
            config=config,
            forward=self._forward,
            adapter=self._adapter,
            on_event=self._on_loop_event,
        )

    # -- 保持阶段 ---------------------------------------------------------- #

    def _hold_loop(
        self,
        spec: RectangleSpec,
        phase: np.ndarray,
        best_metrics: dict[str, float] | None,
    ) -> SessionSummary:
        policy = self._policy
        self._set_stage(Stage.HOLD, len(self._plan.waypoints) - 1)
        target = build_target(
            self._xy,
            spec,
            soften_edge_px=policy.soften_edge_px,
            normalize_amplitude=policy.normalize_target_amplitude,
        )
        reference = None if best_metrics is None else float(best_metrics["relative_l2"])
        current = np.asarray(phase, dtype=np.float64)
        self._emit(
            "stage",
            {
                "stage": Stage.HOLD.value,
                "waypoint_index": self._waypoint_index,
                "reference_relative_l2": reference,
                "hold_interval_s": float(policy.hold_interval_s),
            },
        )
        self._recorder.append(
            {
                "kind": "stage",
                "utc": _utc_now(),
                "stage": Stage.HOLD.value,
                "reference_relative_l2": reference,
            }
        )
        while True:
            if self._stop.is_set():
                return self._finish("stopped", "保持阶段手动停止：相位保持，设备正常关闭")
            self._await_resume()
            if self._stop.is_set():
                return self._finish("stopped", "保持阶段手动停止：相位保持，设备正常关闭")

            self._sample_state("hold")
            captured = self.bench.capture()
            gate = self._check(captured, previous_centroid=None)
            metrics: dict[str, float] | None = None
            if gate.ok:
                try:
                    frame_bias = self._frame_bias(captured.frame)
                    metrics = compare_to_target(
                        sample_on_grid(captured.frame, self._xy),
                        target,
                        bias=frame_bias,
                    )
                    metrics["frame_bias"] = frame_bias
                    metrics["model_bias"] = self._bias()
                except ValueError as exc:
                    gate = FrameGate(
                        ok=False,
                        reasons=("grid_out_of_bounds",),
                        peak=gate.peak,
                        full_scale=gate.full_scale,
                        saturation_pixels=gate.saturation_pixels,
                        centroid_xy=gate.centroid_xy,
                        exposure_ms=gate.exposure_ms,
                    )
                    logger.warning(f"保持阶段指标不可计算：{exc}")
            degradation: float | None = None
            if metrics is not None and reference is not None:
                degradation = float(metrics["relative_l2"]) - reference
            needs_correction = degradation is not None and degradation >= float(policy.hold_degradation)
            self._hold_samples += 1
            payload = {
                "index": self._hold_samples,
                "stage": Stage.HOLD.value,
                "metrics": metrics,
                "gate_ok": gate.ok,
                "gate_text": describe_gate(gate),
                "exposure_ms": float(captured.exposure_ms),
                "reference_relative_l2": reference,
                "degradation": degradation,
                "correcting": bool(needs_correction),
                "thumbnail": frame_thumbnail(captured.frame),
            }
            self._emit("hold_sample", payload)
            self._recorder.append(
                {
                    "kind": "hold_sample",
                    "utc": _utc_now(),
                    "index": self._hold_samples,
                    "metrics": metrics,
                    "gate_ok": gate.ok,
                    "gate_text": describe_gate(gate),
                    "reference_relative_l2": reference,
                    "degradation": degradation,
                    "correcting": bool(needs_correction),
                    "frame_id": int(captured.frame_id),
                }
            )
            if needs_correction:
                self._hold_corrections += 1
                self._emit(
                    "hold_correcting",
                    {
                        "index": self._hold_samples,
                        "correction": self._hold_corrections,
                        "degradation": degradation,
                        "rounds": int(policy.hold_correction_rounds),
                    },
                )
                self._recorder.append(
                    {
                        "kind": "hold_correcting",
                        "utc": _utc_now(),
                        "index": self._hold_samples,
                        "correction": self._hold_corrections,
                        "degradation": degradation,
                    }
                )
                current, corrected, loop = self._correct_hold(target, current)
                if corrected is not None:
                    reference = min(reference, float(corrected["relative_l2"])) if reference is not None else float(
                        corrected["relative_l2"]
                    )
                self._recorder.append(
                    {
                        "kind": "hold_correction_done",
                        "utc": _utc_now(),
                        "correction": self._hold_corrections,
                        "metrics": corrected,
                        "rounds": len(loop.rounds),
                        "state": loop.state.value,
                        "reference_relative_l2": reference,
                    }
                )
            self._wait_interval(policy.hold_interval_s)

    def _correct_hold(
        self, target: np.ndarray, phase: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float] | None, LoopSummary]:
        """保持阶段的短闭环（轮次 ≤ ``hold_correction_rounds``）。"""
        policy = self._policy
        config = ClosedLoopConfig(
            xy=self._xy,
            target=np.asarray(target, dtype=np.float64),
            start_phase=np.asarray(phase, dtype=np.float64).copy(),
            max_rounds=int(policy.hold_correction_rounds),
            candidate_policy=self._candidate_policy,
            max_consecutive_gate_failures=int(policy.max_consecutive_gate_failures),
            max_rounds_without_improvement=int(policy.hold_correction_rounds),
            max_step_rad=float(policy.max_step_rad),
            adapt=self._adapter is not None,
            exposure_ms=self._exposure_ms,
            reject_duplicate_candidates=True,
            max_consecutive_duplicate_candidates=3,
            rejected_candidate_hashes=self._rejected_candidate_hashes,
            rejected_candidate_phases=self._rejected_candidate_phases,
            thresholds=GateThresholds(),
        )
        runner = ClosedLoopRunner(
            self.bench,
            config=config,
            forward=self._forward,
            adapter=self._adapter,
            on_event=self._on_loop_event,
        )
        self._active_runner = runner
        loop = runner.run()
        self._active_runner = None
        if loop.state == LoopState.FAULT:
            raise _SessionFault(f"保持阶段纠正故障：{loop.reason}")
        best = self._best_round(loop)
        metrics = dict(best.metrics) if best is not None and best.metrics else None
        new_phase = loop.best_phase if loop.best_phase is not None else np.asarray(phase).copy()
        return np.asarray(new_phase, dtype=np.float64).copy(), metrics, loop

    # -- 门禁与判据 -------------------------------------------------------- #

    def _check(self, captured: CapturedFrame, *, previous_centroid: tuple[float, float] | None) -> FrameGate:
        return check_frame(
            captured.frame,
            full_scale=captured.full_scale,
            exposure_ms=captured.exposure_ms,
            expected_exposure_ms=self._exposure_ms,
            thresholds=GateThresholds(),
            previous_centroid=previous_centroid,
        )

    def _bias(self) -> float:
        """**模型侧**的加性偏置（与候选生成同一个 ``forward`` 推导，单位 counts/ms）。

        只用于模型预测；实测帧的本底必须用 :meth:`_frame_bias` /
        :func:`measured_frame_bias`，单位是帧 counts，两者不可混用。
        """
        return forward_bias(self._forward, self._exposure_ms)

    def _frame_bias(self, frame: np.ndarray) -> float:
        """实测帧自身的本底（帧 counts，判据比较用）。"""
        return measured_frame_bias(frame)

    def _meets_policy(self, metrics: Mapping[str, float]) -> bool:
        """AND 判据：``relative_l2`` 上限、``correlation`` 下限、``cv_field`` 下限。

        ``cv_field`` 那一项挡的是"平场骗过 corr ≥ 0.90"：常数场与任何目标的
        Pearson 相关可以是正的，归一化 ``relative_l2`` 也恰好是 0.8000，但归一化
        场的 CV 是 0（实测平场 6e-5，现场真实整形场 0.19–0.27）。
        """
        try:
            relative_l2 = float(metrics["relative_l2"])
            correlation = float(metrics["correlation"])
            cv_field = float(metrics["cv_field"])
        except (KeyError, TypeError, ValueError):
            return False
        if not (np.isfinite(relative_l2) and np.isfinite(correlation) and np.isfinite(cv_field)):
            return False
        return (
            relative_l2 <= float(self._policy.max_relative_l2)
            and correlation >= float(self._policy.min_correlation)
            and cv_field >= float(self._policy.min_cv_field)
        )

    @staticmethod
    def _best_round(loop: LoopSummary) -> RoundRecord | None:
        candidates = [record for record in loop.rounds if record.gate.ok and record.metrics]
        if not candidates:
            return None
        if loop.best_score is not None:
            exact = [
                record
                for record in candidates
                if record.measured_score is not None
                and abs(float(record.measured_score) - float(loop.best_score)) <= 1e-12
            ]
            if exact:
                return exact[0]
        return min(candidates, key=lambda record: score_from_metrics(record.metrics))

    # -- 事件转发 ---------------------------------------------------------- #

    def _on_loop_event(self, event: LoopEvent) -> None:
        if event.kind == "duplicate_candidate":
            # 契约：每次下发都有帧+记录；去重候选**没有下发**，所以这里只落一条
            # duplicate_candidate，不碰 phases/ 与 frames/。
            payload = (
                dict(event.payload)
                if isinstance(event.payload, Mapping)
                else {"event": "duplicate_candidate"}
            )
            self._recorder.append(
                {"kind": "duplicate_candidate", "utc": _utc_now(), **payload}
            )
            self._emit("duplicate_candidate", payload)
            self._emit(
                "log",
                {
                    "message": (
                        "候选去重：本轮候选与被拒相位逐字节相同（sha256 "
                        f"{payload.get('phase_sha256')}，首见于第 "
                        f"{payload.get('matches_round')} 轮，连续 "
                        f"{payload.get('consecutive')} 次），不下发。"
                    )
                },
            )
            return
        if event.kind == "round":
            record = event.payload
            if not isinstance(record, RoundRecord):
                return
            payload = {
                "stage": self._stage.value if self._stage else None,
                "waypoint_index": self._waypoint_index,
                "round_index": int(record.round_index),
                "phase_id": record.phase_id,
                "frame_id": int(record.frame_id),
                "metrics": dict(record.metrics) if record.metrics else None,
                "measured_score": record.measured_score,
                "predicted_score": record.predicted_score,
                "gate_ok": bool(record.gate.ok),
                "gate_text": describe_gate(record.gate),
                "decision": record.decision,
                "note": record.note,
            }
            self._emit("round", payload)
            self._recorder.append({"kind": "round", "utc": _utc_now(), **payload})
            self._emit_frame(record)
            if record.gate.ok and record.metrics and self._meets_policy(record.metrics):
                runner = self._active_runner
                if runner is not None:
                    # 达标即收束：runner 没有"达标提前停"的钩子，用 stop 在轮次边界
                    # 收尾，相位停在已接受的最佳帧上（runner 既有语义）。
                    runner.request_stop()
            return
        if event.kind == "bench":
            self._emit("log", {"message": "设备已就绪", "bench": event.payload})
            return
        if event.kind == "state":
            state = None if event.state is None else event.state.value
            self._emit("log", {"message": f"闭环状态 {state}：{event.payload}", "loop_state": state})
            return
        self._emit("log", {"message": f"闭环事件 {event.kind}"})

    def _emit_frame(self, record: RoundRecord) -> None:
        captured = self.bench.last_captured
        if captured is None:
            return
        payload = {
            "stage": self._stage.value if self._stage else None,
            "waypoint_index": self._waypoint_index,
            "round_index": int(record.round_index),
            "metrics": dict(record.metrics) if record.metrics else None,
            "gate_ok": bool(record.gate.ok),
            "gate_text": describe_gate(record.gate),
            "exposure_ms": float(captured.exposure_ms),
            "thumbnail": frame_thumbnail(captured.frame),
        }
        self._emit("frame", payload)

    def _emit(self, kind: str, payload: Any) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(SessionEvent(kind, payload))
        except Exception as exc:  # 页面渲染炸了不该毁掉会话
            logger.warning(f"持续整形事件回调失败（{kind}）：{exc}")

    def _set_stage(self, stage: Stage, index: int) -> None:
        self._stage = stage
        self._waypoint_index = index
        self.bench.set_context(stage=stage.value, waypoint_index=index)
        payload = {
            "stage": stage.value,
            "waypoint_index": index,
            "waypoint_total": len(self._plan.waypoints),
        }
        self._emit("stage", payload)
        self._recorder.append({"kind": "stage", "utc": _utc_now(), **payload})

    # -- 状态/温度门禁 ----------------------------------------------------- #

    def _sample_state(self, tag: str) -> dict[str, Any] | None:
        """采样 SLM 状态与温度；跳变/异常即 FAULT。

        ``state_provider`` 为 None（离线 Mock）时只记录 ``status="unavailable"`` 并跳过
        检查 —— 不假装测过温度。
        """
        provider = self._state_provider
        if provider is None:
            payload = {
                "tag": tag,
                "utc": _utc_now(),
                "status": "unavailable",
                "slm_state": "unavailable",
                "temperature_c": None,
                "error": None,
                "stage": self._stage.value if self._stage else None,
                "waypoint_index": self._waypoint_index,
            }
            self._recorder.append_slm_state(payload)
            self._emit("slm_state", payload)
            return None
        try:
            raw = provider()
        except Exception as exc:
            raise _SessionFault(f"SLM 状态读取失败（{tag}）：{exc}") from exc
        if not isinstance(raw, Mapping):
            raise _SessionFault(f"SLM 状态读取返回了非映射对象（{tag}）：{type(raw)!r}")
        temperatures = _normalise_temperatures(raw.get("temperature_c"))
        if temperatures is None:
            temperatures = _normalise_temperatures(raw.get("temperature"))
        status = str(raw.get("status", "ok"))
        error = raw.get("error")
        if raw.get("ok") is False and status == "ok":
            status = "error"
        payload = {
            "tag": tag,
            "utc": _utc_now(),
            "status": status,
            "slm_state": status,
            "temperature_c": None if temperatures is None else list(temperatures),
            "error": None if error is None else str(error),
            "stage": self._stage.value if self._stage else None,
            "waypoint_index": self._waypoint_index,
        }
        self._recorder.append_slm_state(payload)
        self._emit("slm_state", payload)

        if temperatures is not None and self._last_temperatures is not None:
            shared = min(len(temperatures), len(self._last_temperatures))
            jumps = [
                abs(float(temperatures[index]) - float(self._last_temperatures[index]))
                for index in range(shared)
            ]
            worst = max(jumps) if jumps else 0.0
            if worst > float(self._policy.max_temperature_step_c):
                raise _SessionFault(
                    f"SLM 温度跳变 {worst:.1f} °C > {self._policy.max_temperature_step_c:.1f} °C"
                    f"（{tag}：{tuple(self._last_temperatures)} → {temperatures}）"
                )
        if temperatures is not None:
            self._last_temperatures = tuple(float(value) for value in temperatures)

        if status == "closed":
            raise _SessionFault(f"SLM 设备已关闭（{tag}）")
        if status not in {"ok", "unavailable"}:
            detail = payload["error"] or status
            raise _SessionFault(f"SLM 状态异常（{tag}）：{detail}")
        return payload

    # -- 等待与决策 -------------------------------------------------------- #

    def _await_resume(self) -> None:
        while not self._pause.is_set():
            if self._stop.is_set():
                return
            self._sleep(0.02)

    def _await_blocked(self, payload_base: Mapping[str, Any]) -> str:
        with self._lock:
            self._decision = None
        payload = dict(payload_base)
        payload["choices"] = ["retry", "skip", "abort"]
        self._blocked = True
        self._emit("waypoint_blocked", payload)
        self._recorder.append({"kind": "waypoint_blocked", "utc": _utc_now(), **dict(payload_base)})
        try:
            while True:
                if self._stop.is_set():
                    return "abort"
                with self._lock:
                    decision = self._decision
                    if decision is not None:
                        self._decision = None
                if decision is not None:
                    return decision
                self._sleep(0.02)
        finally:
            self._blocked = False

    def _resolve_decision(self, decision: str) -> None:
        if decision not in {"retry", "skip", "abort"}:
            raise ValueError(f"unknown decision {decision!r}")
        with self._lock:
            self._decision = decision

    def _wait_interval(self, seconds: float) -> None:
        """分片等待：停止请求的响应延迟上限是一个分片（50 ms）。"""
        remaining = float(seconds)
        while remaining > 1e-9:
            if self._stop.is_set():
                return
            chunk = min(0.05, remaining)
            self._sleep(chunk)
            remaining -= chunk

    def _probe_psf(
        self, forward: Any, exposure_ms: float | None
    ) -> tuple[dict[str, Any], bool]:
        """零相位 PSF：优先在 1 px 探针网格上量，构不出探针就回退会话分析网格。

        返回 ``(psf, probed)``。``probed`` 为 ``False`` 表示用的是会话分析网格
        （步长 ``ANALYSIS_GRID_STEP_PX`` = 2 px），此时半高交点可能被窗口截断、
        FWHM 被低估；回退是给没有可重建构造（假模型 / 纯 adapter）的 forward 用的。
        """
        try:
            params = forward.params
            centre = (float(params.origin_xy[0]), float(params.origin_xy[1]))
            probe = type(forward)(
                params,
                psf_probe_grid(centre),
                device=getattr(forward, "device", None),
            )
            return predict_psf_fwhm(probe, exposure_ms=exposure_ms, step_px=1.0), True
        except Exception as exc:  # 只有探针网格构建/测量失败才回退
            self._emit(
                "log",
                {"message": f"PSF 预检回退到分析网格：1 px 探针网格构建失败（{exc}）"},
            )
        try:
            psf = predict_psf_fwhm(
                forward, exposure_ms=exposure_ms, step_px=ANALYSIS_GRID_STEP_PX
            )
        except Exception as exc:  # 预测失败与候选生成失败同源，早报更便宜
            raise _SessionFault(f"零相位 PSF 预检失败：{exc}") from exc
        return psf, False

    def _preflight_psf(self, exposure_ms: float | None) -> dict[str, Any] | None:
        """零相位 PSF 分辨率预检（不占设备），不合格即拒绝启动。

        只对**有物理参数**的 forward（``params.grid_size``）生效：假模型/纯 adapter
        没有可比较的分辨率极限，跳过而不误拦。测量优先走 1 px 探针网格
        （:func:`psf_probe_grid`），构不出时回退会话分析网格并在事件里说明。
        ``allow_target_below_psf`` 是脚本 ``--allow-target-below-psf`` 的会话侧开关，
        放行时把原话记进事件与记录。
        """
        forward = self._forward
        if forward is None or getattr(forward, "params", None) is None:
            return None
        psf, probed = self._probe_psf(forward, exposure_ms)
        worst: tuple[float, RectangleSpec, str] | None = None
        for spec in self._plan.waypoints:
            reason = check_target_against_psf(spec, psf)
            if reason is None:
                continue
            edge = 2.0 * min(float(spec.half_width), float(spec.half_height))
            ratio = edge / float(psf["fwhm_px"])
            if worst is None or ratio < worst[0]:
                worst = (ratio, spec, reason)
        origin = "1 px 探针网格" if probed else "回退分析网格"
        summary = (
            f"PSF 预检：FWHM 横向 {psf['fwhm_px_x']:.2f} px / 纵向 {psf['fwhm_px_y']:.2f} px"
            f"（取小 {psf['fwhm_px']:.2f} px，分析步长 {psf['step_px']:g} px"
            f"，{origin} {psf['probed_points'][0]}×{psf['probed_points'][1]} 点"
            f"{'，半高宽被窗口截断' if psf['censored'] else ''}）"
        )
        self._emit("log", {"message": summary})
        if worst is None:
            return psf
        if not self._allow_target_below_psf:
            raise _SessionFault(f"PSF 预检拒绝启动：{worst[2]}")
        self._emit(
            "log",
            {
                "message": (
                    "PSF 预检：目标小于分辨率极限，已由 allow_target_below_psf 显式放行；"
                    f"结果不可达属预期。{worst[2]}"
                )
            },
        )
        return psf

    def _resolve_exposure(self) -> float | None:
        value = self.bench.exposure_ms
        if value is None:
            return None
        number = float(value)
        return number if np.isfinite(number) and number > 0.0 else None

    # -- 收尾 -------------------------------------------------------------- #

    def _finish(self, state: str, reason: str) -> SessionSummary:
        if self._summary is not None:
            return self._summary
        self._finished_utc = _utc_now()
        counts = self._recorder.counts
        summary = SessionSummary(
            state=state,
            reason=reason,
            session_dir=self.session_dir,
            waypoints=list(self._waypoint_entries),
            hold_samples=int(self._hold_samples),
        )
        duration = (time.monotonic_ns() - self._started_ns) / 1e9 if self._started_ns else 0.0
        payload = {
            "state": summary.state,
            "reason": summary.reason,
            "session_dir": summary.session_dir,
            "started_utc": self._started_utc,
            "finished_utc": self._finished_utc,
            "duration_s": duration,
            "waypoints": summary.waypoints,
            "hold_samples": summary.hold_samples,
            "hold_corrections": self._hold_corrections,
            "plan": self._plan.as_dict(),
            "policy": self._policy.as_dict(),
            "candidate_policy": self._candidate_policy,
            "exposure_ms": self._exposure_ms,
            "counts": {
                **counts,
                "phase_pushes": self.bench.phase_count,
                "captures": self.bench.frame_count,
                "bench_close_calls": self.bench.close_calls,
                "dwell_floor_hits": self.bench.dwell_floor_hits,
                "dwell_total_s": self.bench.dwell_total_s,
                "slm_state_samples": counts.get("slm_state", 0),
            },
            "paths": self._recorder.paths,
        }
        self._summary = summary
        try:
            self._recorder.write_summary(payload)
        except Exception as exc:  # 摘要写失败不该掩盖主结论
            logger.warning(f"持续整形摘要落盘失败：{exc}")
        self._emit("finished", payload)
        return summary


def _normalise_temperatures(value: Any) -> tuple[float, ...] | None:
    """把 provider 的温度字段收敛成 ``tuple[float, ...]``（不可解析则为 None）。"""
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        numbers = [float(value)]
    elif isinstance(value, (list, tuple, np.ndarray)):
        numbers = []
        for item in value:
            try:
                numbers.append(float(item))
            except (TypeError, ValueError):
                return None
    else:
        return None
    if not numbers or any(not np.isfinite(number) for number in numbers):
        return None
    return tuple(numbers)
