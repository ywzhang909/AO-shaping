"""实测闭环动态整形：单线程串行事务、门禁、候选生成与在线适配。

与 ``dynamic_shaping.py``（开环时间轴播放）和 ``static_shaping_page.py``
（单帧下发）完全隔离：本模块只描述「实测闭环」自己的轮次语义，不读写它们的
计划、相位或状态。

一轮是**不可分割的事务**，顺序固定，不允许交错::

    写相位 → 稳定 → 取新帧 → 门禁 → 实测指标 → (可选) 在线适配 → 生成候选
    → 人工/自动接受或回滚

三条硬规矩：

* **配对**：帧必须晚于本次相位写入，并带自己的帧号；旧帧、门禁失败的帧既不得
  进入指标比较，也不得进入适配数据。``Bench.capture`` 的语义就是"取一帧新帧"。
* **实测优先**：候选是否接受只看实测指标（外加噪声余量），预测改善不等于实测
  改善；预测分数与实测分数在记录里分开保存，页面上也必须分开显示。
* **在线适配是批量递增，不是逐帧梯度**：累计合规样本 → 从已晋级检查点
  warm-start 重拟合 → 用独立验证相位比较后晋级。样本不足时保持旧检查点并如实
  报告 ``insufficient``，不得降低验证门槛。

本模块顶层只导入 numpy/stdlib；torch 与 transfer 拟合链在函数内部惰性导入，
因此导入本模块不会拉起 torch 或设备 SDK。
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ao_shaping.gui.slm.closed_loop_warm_start import (
    WarmStart,
    WarmStartVerdict,
    judge_warm_start,
)
from ao_shaping.gui.slm.exposure_preflight import (
    AutoExposurePolicy,
    ExposureProbe,
    auto_expose,
)
from ao_shaping.tools.slm.phase_speed.core import reference_energy

__all__ = [
    "AdaptationPolicy",
    "AdaptationResult",
    "Bench",
    "CapturedFrame",
    "ClosedLoopConfig",
    "ClosedLoopRunner",
    "FrameGate",
    "GateThresholds",
    "LoopEvent",
    "LoopState",
    "LoopSummary",
    "OnlineTransferAdapter",
    "PhaseProposal",
    "RoundRecord",
    "analysis_grid",
    "candidate_digest",
    "check_frame",
    "compare_to_target",
    "describe_gate",
    "flat_zero_transfer_fraction",
    "forward_bias",
    "load_slm_diffraction_efficiency",
    "measured_frame_bias",
    "promotion_decision",
    "refine_phase",
    "reference_ring_mean",
    "sample_on_grid",
    "score_from_metrics",
    "shaping_efficiency_report",
    "target_field",
    "window_fraction",
    "window_contrast_diagnosis",
    "zero_order_removal_measurement",
]


class LoopState(str, Enum):
    """闭环状态。转换只由 :class:`ClosedLoopRunner` 自己写。"""

    IDLE = "idle"
    PREFLIGHT = "preflight"
    MEASURING = "measuring"
    UPDATING = "updating"
    AWAITING_DECISION = "awaiting_decision"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAULT = "fault"


#: 门禁原因码 → 面向操作员的中文说明。页面显示说明，测试断言原因码。
_GATE_TEXT: dict[str, str] = {
    "empty_frame": "帧为空",
    "nonfinite": "帧内存在非有限值",
    "saturated": "有像素触顶（饱和），强度剖面不可比",
    "low_signal": "峰值低于有效信号下限",
    "centroid_jump": "光斑质心跳变超过上限",
    "exposure_mismatch": "曝光回读与设定不一致",
    "exposure_invalid": "曝光不是正的有限值",
    "grid_out_of_bounds": "分析窗口超出传感器范围",
}


@dataclass(frozen=True)
class GateThresholds:
    """单帧门禁阈值。历史安全档位不是永久上限，每次运行按当前光路重定。"""

    saturation_fraction: float = 250.0 / 255.0
    min_peak_fraction: float = 0.02
    #: 峰值下限；配置了参考环时按「峰值 - 参考环均值」判，见 :func:`check_frame`。
    min_peak_counts: float = 32.0
    max_centroid_jump_px: float = 40.0
    exposure_tolerance_ms: float = 0.5


@dataclass(frozen=True)
class FrameGate:
    """一帧的门禁结论。``ok`` 为假时该帧不得参与指标比较或适配。"""

    ok: bool
    reasons: tuple[str, ...]
    peak: float
    full_scale: float
    saturation_pixels: int
    centroid_xy: tuple[float, float] | None
    exposure_ms: float
    #: 本帧环形参考区的原始灰度均值（每像素本底）；未配置参考环时为 None。
    reference_mean: float | None = None

    def describe(self) -> str:
        return describe_gate(self)


def describe_gate(gate: FrameGate) -> str:
    """把门禁结论写成一句中文说明（通过时也给数值，便于记录）。"""
    if gate.ok:
        return (
            f"通过：峰值 {gate.peak:.0f}/{gate.full_scale:.0f}，"
            f"饱和 0 px，曝光 {gate.exposure_ms:.2f} ms"
        )
    parts = [_GATE_TEXT.get(code, code) for code in gate.reasons]
    return (
        f"未通过：{'；'.join(parts)}"
        f"（峰值 {gate.peak:.0f}/{gate.full_scale:.0f}，"
        f"饱和 {gate.saturation_pixels} px，曝光 {gate.exposure_ms:.2f} ms）"
    )


#: 门禁质心的背景抽样步进: 暗偏置是常值, 4 像素步进的中值足够 (全幅 median 在
#: 1.26 MP 帧上约 40 ms, 门禁每轮都跑)。
CENTROID_BACKGROUND_STRIDE = 4
#: 门禁质心的权重阈值, 相对 (峰值 - 背景) 的比例; 0.5 = 半高 (与包围椭圆同口径)。
CENTROID_LEVEL_RATIO = 0.5


def _centroid(frame: np.ndarray) -> tuple[float, float] | None:
    """扣背景、按半高加权的质心，仅用作门禁的跳变判据，不作为分析用质心。

    分析侧的质心是 SSoT（``utils.image.centroid``），这里刻意不重写那套窗口
    语义：门禁只需要一个稳定、廉价、可复现的"光斑大致还在原处"判据。

    为什么扣背景并取半高：高动态相机的帧带常值暗偏置。2026-12-08 run8 复采的
    12-bit 原生帧中值 14/4095、峰值 2182，全幅直接加权得到的是**取景框中心**
    (647.19, 486.00)，真实光斑在 (615.1, 551.79)；光斑高于偏置的总量只占全帧
    能量的 4.4%，因此真实 1 px 平移在全幅质心上只读出 0.014 px（y 向 0.005 px），
    ``max_centroid_jump_px`` 实际被稀释约 73 倍。扣掉背景并把权重限制在半高以上
    后，同一组帧上 1 px 平移读出 0.990 px（y 向 0.488 px），质心落在光斑上。
    """
    arr = np.asarray(frame, dtype=np.float64)
    if arr.size == 0:
        return None
    background = float(
        np.median(arr[::CENTROID_BACKGROUND_STRIDE, ::CENTROID_BACKGROUND_STRIDE])
    )
    peak = float(arr.max())
    level = background + CENTROID_LEVEL_RATIO * (peak - background)
    weight = arr - level
    np.maximum(weight, 0.0, out=weight)
    total = float(weight.sum())
    if not np.isfinite(total) or total <= 0.0:
        return None
    col_sums = weight.sum(axis=0, dtype=np.float64)
    row_sums = weight.sum(axis=1, dtype=np.float64)
    return (
        float(np.dot(col_sums, np.arange(col_sums.size)) / total),
        float(np.dot(row_sums, np.arange(row_sums.size)) / total),
    )


def check_frame(
    frame: np.ndarray,
    *,
    full_scale: float,
    exposure_ms: float,
    expected_exposure_ms: float | None = None,
    previous_centroid: tuple[float, float] | None = None,
    thresholds: GateThresholds = GateThresholds(),
    reference_mean: float | None = None,
) -> FrameGate:
    """判定单帧能否成为本轮的有效测量。

    任何一条不满足即为未通过；调用方不得把未通过的帧用于指标比较、模型适配或
    候选生成，只能记录并重测。

    ``reference_mean`` 给出时（环形参考区的原始灰度均值），``low_signal`` 按
    **峰值减去该本底**判：本底高的帧不能靠一个恒定的背景把峰值抬过下限。
    """
    data = np.asarray(frame)
    reasons: list[str] = []
    peak = 0.0
    saturated = 0
    centroid: tuple[float, float] | None = None

    if data.size == 0:
        reasons.append("empty_frame")
    if not np.all(np.isfinite(data)):
        reasons.append("nonfinite")
    exposure = float(exposure_ms)
    if not np.isfinite(exposure) or exposure <= 0:
        reasons.append("exposure_invalid")
    elif (
        expected_exposure_ms is not None
        and abs(exposure - float(expected_exposure_ms))
        > thresholds.exposure_tolerance_ms
    ):
        reasons.append("exposure_mismatch")

    if data.size and np.all(np.isfinite(data)):
        peak = float(data.max())
        saturated = int(
            np.count_nonzero(data >= thresholds.saturation_fraction * float(full_scale))
        )
        if saturated > 0:
            reasons.append("saturated")
        floor = max(
            thresholds.min_peak_counts, thresholds.min_peak_fraction * float(full_scale)
        )
        signal_peak = peak
        if reference_mean is not None and np.isfinite(reference_mean):
            # 参考环就是每像素本底；用它把「背景抬高的峰值」还原成真实信号峰值。
            signal_peak = peak - float(reference_mean)
        if signal_peak < floor:
            reasons.append("low_signal")
        centroid = _centroid(data.astype(np.float64, copy=False))
        if previous_centroid is not None and centroid is not None:
            jump = float(
                np.hypot(
                    centroid[0] - previous_centroid[0],
                    centroid[1] - previous_centroid[1],
                )
            )
            if jump > thresholds.max_centroid_jump_px:
                reasons.append("centroid_jump")

    return FrameGate(
        ok=not reasons,
        reasons=tuple(reasons),
        peak=peak,
        full_scale=float(full_scale),
        saturation_pixels=saturated,
        centroid_xy=centroid,
        exposure_ms=exposure,
        reference_mean=(
            float(reference_mean)
            if reference_mean is not None and np.isfinite(reference_mean)
            else None
        ),
    )


def sample_on_grid(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """把 CCD 帧采样到模型/指标共用的固定网格 ``xy`` (H, W, 2)。"""
    grid = np.asarray(xy)
    if grid.ndim != 3 or grid.shape[-1] != 2:
        raise ValueError(f"xy must be (H, W, 2), got {grid.shape}")
    ys = np.rint(grid[..., 1]).astype(int)
    xs = np.rint(grid[..., 0]).astype(int)
    height, width = frame.shape[:2]
    if ys.min() < 0 or xs.min() < 0 or ys.max() >= height or xs.max() >= width:
        raise ValueError("fixed analysis window extends beyond sensor")
    return np.asarray(frame, dtype=np.float64)[ys, xs]


def analysis_grid(centre_xy: tuple[float, float], span: int) -> np.ndarray:
    """闭环固定的分析窗口：与 ``transfer.fit.load_dataset`` 同式。

    ``np.mgrid[-span:span+1:2]`` 以光斑为原点、步长 2 px，因此同一个 ``span``
    得到的网格与离线拟合/验证逐点对齐 —— 闭环分数与 transfer 的验证分数量的
    是同一块像素，而不是各自裁一块。窗口一旦开跑即锁定。
    """
    span = int(span)
    if span < 1:
        raise ValueError("span must be >= 1")
    yy, xx = np.mgrid[-span : span + 1 : 2, -span : span + 1 : 2]
    return np.stack(
        (xx + round(float(centre_xy[0])), yy + round(float(centre_xy[1]))), axis=-1
    )


def forward_bias(forward: Any | None, exposure_ms: float | None = None) -> float:
    """冻结 forward 的**加性偏置**（相机读数里与形状无关的那部分）。

    量纲与 ``FrozenDefocusForward.predict`` 的输出一致::

        bias = params.background + params.bias_counts / exposure_ms

    ``promoted_0016`` 的实测参数是 ``138.850169 + 61.554361 / 0.05 = 1369.94``
    counts/ms，即 0.05 ms 曝光下 68.50 counts。模型侧不减偏置时归一化
    ``relative_l2`` 的下限就是常数场那个 0.8000，与形状无关；``≤ 0.50`` 在数学上
    不可达（2026-11-28 首次运行 9 轮未达标的根因之一）。

    .. warning::
       该偏置只用于模型侧（``refine_phase`` 的损失、``predict_psf_fwhm``）。
       实测帧必须用 :func:`measured_frame_bias` —— 两者单位不同（这里是 counts/ms
       速率，那里是帧 counts），混用会把整帧裁到 0。

    ``forward`` 没有 ``params``（假模型、纯 adapter）或没有 ``bias_counts`` 时返回
    ``background``（通常 0.0）。``bias_counts`` 非零但拿不到正曝光时，该分项按
    ``0.0`` 计 —— 这只在调用方既没传 ``exposure_ms``、``forward.exposure_ms`` 也为
    空时发生；真实会话总会传曝光，因此不会静默吞掉偏置。
    """
    params = getattr(forward, "params", None)
    if params is None:
        return 0.0
    background = float(getattr(params, "background", 0.0) or 0.0)
    bias_counts = float(getattr(params, "bias_counts", 0.0) or 0.0)
    if bias_counts == 0.0:
        return background
    exposure = (
        exposure_ms
        if exposure_ms is not None
        else getattr(forward, "exposure_ms", None)
    )
    if exposure is None:
        return background
    number = float(exposure)
    if not np.isfinite(number) or number <= 0.0:
        return background
    return background + bias_counts / number


def measured_frame_bias(frame: np.ndarray, *, quantile: float = 50.0) -> float:
    """实测帧自身的加性本底，单位是**帧 counts**，与模型的 counts/ms 速率偏置不是同一量纲。

    ``forward_bias`` 返回速率（例：1369.94 counts/ms = 68.50 counts @ 0.05 ms），只能进
    模型侧（``refine_phase`` 的损失、``predict_psf_fwhm``）。把它直接减到 8-bit 实测帧
    （窗内 54–111 counts、全帧中位 0）上会把整帧裁到 0，判据随即把单位错误报成设备异常。

    本函数只从帧本身估本底：默认取全帧中位数（相机暗电平；8-bit 帧通常为 0），
    ``quantile`` 可改成更低分位以避开少量亮像素的污染。
    """
    array = np.asarray(frame, dtype=np.float64)
    if array.ndim not in (2, 3) or array.size == 0:
        raise ValueError(
            f"frame must be a non-empty 2-D or 3-D array, got {array.shape}"
        )
    level = float(quantile)
    if not np.isfinite(level) or not 0.0 <= level <= 100.0:
        raise ValueError(f"quantile must be within [0, 100], got {quantile!r}")
    return float(np.percentile(array, level))


def compare_to_target(
    measured: np.ndarray,
    target: np.ndarray,
    *,
    bias: float = 0.0,
) -> dict[str, float]:
    """在固定网格上比较实测与目标的**形状**：复用 transfer 的 ``fit.metrics``。

    先 ``field = clip(measured - bias, 0, None)``，再 ``field`` 与 ``target`` 各自除以
    自己的均值后比较。两个理由:

    * 偏置（``forward_bias``）是与形状无关的加性平台，不减掉它，归一化后的
      ``relative_l2`` 下限就是常数场的 0.8000（9/25 掩膜），判据 ``≤ 0.50`` 永远
      达不到；
    * 两侧量纲本来就不同：相机侧是 counts（或 counts/ms），目标侧是无量纲的 0/1
      掩膜。不归一化时 ``relative_l2`` 只反映绝对能量差，同一光路换曝光就整体平移。

    闭环要判的是**目标窗口内的形状是否更像目标**；绝对光效另由
    :func:`window_fraction` 单独报告，绝不混进接受判据。``bias=0.0`` 与旧行为逐位
    相同（页 3 不回归）。

    返回键：``correlation`` / ``relative_l2`` / ``cv_abs_error`` /
    ``cv_field``（归一化 field 的变异系数）/ ``cv_target``（目标掩膜 CV）/
    ``clipped_fraction``（``measured < bias`` 的像素占比，偏置估计偏高的诊断量）。

    **命名修正**：旧键 ``cv_prediction`` / ``cv_measured`` 仍作为别名返回，但语义
    已改正 —— 它们分别等于 ``cv_field`` / ``cv_target``。闭环这条路上第 2 个参数
    是**目标掩膜**，不是实测帧；``cv_measured = 1.3333`` 只是二值掩膜的几何常数
    ``sqrt(p(1-p))/p``（p=9/25），不含任何光路信息。新代码只该读
    ``cv_field`` / ``cv_target``。

    平场退化分支（field 或 target 为常值）返回同一口径：``correlation = 0``、
    ``relative_l2 = ||1 - t_n|| / ||t_n||``（9/25 掩膜即 0.8000）、``cv_field = 0``、
    ``cv_target = CV(target)``。
    """
    from ao_shaping.tools.slm.transfer.fit import metrics

    measured = np.asarray(measured, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if measured.shape != target.shape:
        raise ValueError(
            f"measured {measured.shape} and target {target.shape} must share the grid"
        )
    if not (np.all(np.isfinite(measured)) and np.all(np.isfinite(target))):
        raise ValueError("non-finite intensity in measured frame or target")
    if float(measured.min()) < 0 or float(target.min()) < 0:
        raise ValueError("intensity must be nonnegative")
    bias_value = float(bias)
    if not np.isfinite(bias_value):
        raise ValueError(f"bias must be finite, got {bias!r}")
    field = np.clip(measured - bias_value, 0.0, None)
    clipped_fraction = float(np.count_nonzero(measured < bias_value)) / float(
        measured.size
    )
    field_mean = float(field.mean())
    target_mean = float(target.mean())
    if target_mean <= 0:
        raise ValueError("target has zero mean intensity")
    if field_mean <= 0:
        # 全零帧，或整帧被偏置吃掉：不能给"平场"一个看起来还行的分数。
        raise ValueError(
            "measured frame has no signal above bias "
            f"(bias={bias_value:.3f}, clipped {clipped_fraction:.0%} of pixels)"
        )
    field_n = field / field_mean
    target_n = target / target_mean
    cv_target = float(target.std() / max(target_mean, 1e-9))
    if float(field.std()) <= 0 or float(target.std()) <= 0:
        # np.corrcoef 在常值输入上给 nan；闭环里"平场"必须是可判定的低分。
        degenerate_l2 = float(
            np.linalg.norm(1.0 - target_n) / max(np.linalg.norm(target_n), 1e-9)
        )
        return {
            "correlation": 0.0,
            "relative_l2": degenerate_l2,
            "cv_field": 0.0,
            "cv_target": cv_target,
            "cv_abs_error": cv_target,
            "cv_prediction": 0.0,
            "cv_measured": cv_target,
            "clipped_fraction": clipped_fraction,
        }
    entry = metrics([field_n], [target_n])[0]
    cv_field = float(entry.pop("cv_prediction"))
    entry_cv_target = float(entry.pop("cv_measured"))
    entry.update(
        {
            "cv_field": cv_field,
            "cv_target": entry_cv_target,
            "cv_prediction": cv_field,
            "cv_measured": entry_cv_target,
            "clipped_fraction": clipped_fraction,
        }
    )
    return entry


def _validate_reference_ring(inner_px: int, outer_px: int) -> None:
    """校验参考环配置：两个半径要么都不启用，要么构成一个真环。"""
    inner = int(inner_px)
    outer = int(outer_px)
    if (inner > 0) != (outer > 0):
        raise ValueError("reference_inner_px 与 reference_outer_px 必须同时启用")
    if inner > 0 and outer <= inner:
        raise ValueError(
            f"reference_outer_px must be > reference_inner_px, got {outer} / {inner}"
        )


def reference_ring_mean(
    frame: np.ndarray,
    *,
    inner_px: int,
    outer_px: int,
    window_radius_px: int = 16,
) -> float | None:
    """环形参考区的**原始灰度均值**（每像素本底），与 ``phase_speed`` 同口径。

    环中心取全帧 argmax（0 级方向），环本身排掉半径 ``window_radius_px`` 的
    信号方窗；口径完全交给 :func:`ao_shaping.tools.slm.phase_speed.core.
    reference_energy`（``subtract_background=False``），与双通道探针逐位一致：
    **不扣逐帧中位数**。12-bit 近背景环扣掉中位数会只剩 1 计数残差、A/B 间
    翻负（2026-12-08 r04 实测 ``ratio_trace`` 翻负）。

    未启用参考环或环为空时返回 ``None``，调用方按"没有参考通道"处理。
    """
    if int(inner_px) <= 0 or int(outer_px) <= 0:
        return None
    try:
        return float(
            reference_energy(
                frame,
                window_radius=int(window_radius_px),
                reference_inner_px=int(inner_px),
                reference_outer_px=int(outer_px),
                subtract_background=False,
            )
        )
    except ValueError:
        return None


def window_fraction(
    frame: np.ndarray, xy: np.ndarray, *, background_per_pixel: float = 0.0
) -> float | None:
    """目标窗口内的能量占全帧的比例（诊断量，不参与接受判据）。

    形状分数会奖励"窗口内很像、窗口外漏光"；把窗口内占比单独报出来，操作员
    才看得见"为了形状牺牲了多少光"。

    ``background_per_pixel`` 用环形参考区的原始灰度均值给出每像素本底：先把它
    从整帧扣除再算占比。不扣会让高本底帧的"窗口占比"被背景稀释；扣掉之后
    窗口外漏光才是真的漏光。留 0 时与旧行为逐位一致。

    全帧（扣本底后）总能量非正时返回 ``None``。
    """
    data = np.asarray(frame, dtype=np.float64)
    if background_per_pixel:
        data = data - float(background_per_pixel)
    total = float(data.sum())
    if not np.isfinite(total) or total <= 0:
        return None
    return float(sample_on_grid(data, xy).sum() / total)


def flat_zero_transfer_fraction(energy: float, flat_zero_energy: float) -> float:
    """能量占平相位 0 级基准的比例 ``η = E / F0``。

    定义来自效率匹配实验（``docs/dev/efficiency_match_experiment_plan_20261121.md``）：
    * 倾斜（闪耀光栅）``η_d = G1 / F0`` —— 光栅把平相位 0 级的能量送进
      +1 级的份额，即 SLM 衍射效率；
    * 整形 ``η_s = (S - S0) / F0`` —— 目标窗口里来自可调制分量的净能量份额。

    ``energy`` 允许为负（``S - S0`` 可以为负，表示不可调制 0 级的泄漏比
    可调制分量还多）；分母必须是正的有限数。两口径分母都是**平相位 0 级窗口
    积分**，不是 CCD 全帧能量，也不是闪耀后三级之和。
    """
    numerator = float(energy)
    denominator = float(flat_zero_energy)
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        raise ValueError(
            f"平相位 0 级基准必须为正有限数，能量必须有限 ({energy}, {flat_zero_energy})"
        )
    return numerator / denominator


def zero_order_removal_measurement(
    flat_frame: np.ndarray,
    shaped_frame: np.ndarray,
    *,
    dark: np.ndarray,
    center_xy: tuple[float, float],
    radius_px: float,
    flat_reference: float | None = None,
    shaped_reference: float | None = None,
) -> dict[str, float]:
    """同场两帧、同一零级圆窗的「搬走 0 级能量占比」``R/F0``。

    ``F0`` = 平相位基准帧在圆窗内的暗减能量，``G0`` = 当前最优轮帧在同一
    圆窗内的暗减能量，``R = F0 - G0``，``R/F0`` 即从平相位 0 级搬走的份额。
    圆窗固定由调用方给出（``center_xy`` 用相机像素坐标 ``(x, y)``），不随帧
    的质心漂移；暗减一律 ``np.clip(frame - dark, 0, None)``。

    这不是 ``window_fraction``（目标窗口 / CCD 全帧），也不是 ``R/M0``：
    分母必须是**同场平相位零级圆窗**积分。

    两帧不在同一时刻采集，光源与曝光漂移会直接冒充「搬走的能量」。给出
    ``flat_reference`` / ``shaped_reference``（两帧各自环形参考区的原始灰度
    均值）时，先把整形帧的 0 级能量按 ``平场环 / 整形环`` 折算到平场帧的光照
    水平再相减，并把折算系数写进结果的 ``reference_ratio``；两者缺一或非正
    时 ``reference_ratio = 1.0``，结果与旧口径逐位一致。
    """
    flat = np.asarray(flat_frame, dtype=np.float64)
    shaped = np.asarray(shaped_frame, dtype=np.float64)
    if flat.ndim != 2 or shaped.ndim != 2:
        raise ValueError(
            f"flat_frame 与 shaped_frame 必须是二维帧，得到 {flat.shape} 与 {shaped.shape}"
        )
    if flat.shape != shaped.shape:
        raise ValueError(f"两帧形状必须相同，得到 {flat.shape} 与 {shaped.shape}")
    if not (np.all(np.isfinite(flat)) and np.all(np.isfinite(shaped))):
        raise ValueError("帧内有非有限强度值")
    dark_value = np.asarray(dark, dtype=np.float64)
    if dark_value.ndim != 0 and dark_value.shape != flat.shape:
        raise ValueError(
            f"暗帧必须是标量或与帧同形状，得到 {dark_value.shape} 与 {flat.shape}"
        )
    try:
        cx, cy = float(center_xy[0]), float(center_xy[1])
    except (TypeError, IndexError, ValueError) as exc:
        raise ValueError(f"center_xy 必须是 (x, y)，得到 {center_xy!r}") from exc
    radius = float(radius_px)
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(radius) and radius > 0):
        raise ValueError(
            f"零级圆窗必须由有限圆心和正半径给出，得到 {center_xy!r}, {radius_px!r}"
        )
    if not np.all(np.isfinite(dark_value)):
        raise ValueError("暗帧内有非有限值")
    height, width = flat.shape
    ys = np.arange(height, dtype=np.float64)[:, None]
    xs = np.arange(width, dtype=np.float64)[None, :]
    mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius * radius
    flat_zero_energy = float(np.clip(flat - dark_value, 0.0, None)[mask].sum())
    shaped_zero_energy = float(np.clip(shaped - dark_value, 0.0, None)[mask].sum())
    # 参考环的两个原始灰度均值都在时，把整形帧的 0 级能量折算到平场帧的
    # 光照水平再相减：两帧不是同一时刻采的，光源/曝光漂移会直接冒充"搬走能量"。
    reference_ratio = 1.0
    if (
        flat_reference is not None
        and shaped_reference is not None
        and np.isfinite(flat_reference)
        and np.isfinite(shaped_reference)
        and float(flat_reference) > 0
        and float(shaped_reference) > 0
    ):
        reference_ratio = float(flat_reference) / float(shaped_reference)
        shaped_zero_energy *= reference_ratio
    if not np.isfinite(flat_zero_energy) or flat_zero_energy <= 0:
        raise ValueError(
            f"平相位 0 级圆窗能量必须为正有限数，得到 {flat_zero_energy!r}"
        )
    removed = flat_zero_energy - shaped_zero_energy
    return {
        "flat_zero_energy": flat_zero_energy,
        "shaped_zero_energy": shaped_zero_energy,
        "removed_zero_energy": removed,
        "removed_over_flat_zero": removed / flat_zero_energy,
        "reference_ratio": reference_ratio,
        "center_x": cx,
        "center_y": cy,
        "radius_px": radius,
    }


def load_slm_diffraction_efficiency(path: str | Path) -> dict[str, Any]:
    """从衍射效率探针的 ``summary.json`` 读 SLM 衍射效率 ``η = E_blaze / F0``。

    定义（2026-11-26）：**SLM 衍射效率 = 从平相位 0 级能转移走的能量份额**，
    公式 ``η = E_blaze / F0``：

    * ``F0`` = ``relative_efficiency.baseline_zero_window_counts`` —— 平相位帧
      零级窗口的暗减积分，即“可转移走的能量池”（与闪耀帧同一窗口、同一曝光）；
    * ``E_blaze`` = 闪耀帧闪耀级（``--gray-max`` 那一侧）窗口能量。

    探针自己算的 ``relative_efficiency.blaze_energy_share`` 就是该式，存在时
    直接采信（与探针文档同一口径）；缺失时按上式从 ``lobe.energies`` 复算。
    **不用** ``lobe.ratios[blaze_order]``：它的分母是闪耀后三窗之和
    (E₀+E₊₁+E₋₁)，会把效率抬高（同一探针上 0.3978 vs 0.1927）。
    ``lobe_share`` 仅作诊断保留，不参与效率计算。

    兼容两版 schema 的闪耀级标注：``relative_efficiency.blaze_order``（新）、
    ``lobe.orders.blaze_order``（旧）；都缺时取 ±1 级中较强者。缺键、效率非正
    或 > 1（窗口口径不一致）直接报错，不静默给个 0。
    """
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    lobe = payload["lobe"]
    energies = lobe["energies"]
    relative = payload["relative_efficiency"]
    flat_zero = float(relative["baseline_zero_window_counts"])
    blaze_order = relative.get("blaze_order") or lobe.get("orders", {}).get(
        "blaze_order"
    )
    if blaze_order is None:
        first_orders = [o for o in ("plus_one", "minus_one") if o in energies]
        if not first_orders:
            raise KeyError(f"探针没有 ±1 级能量，无法确定闪耀级: {source}")
        blaze_order = max(first_orders, key=lambda o: float(energies[o]))
    blaze_energy = float(energies[str(blaze_order)])
    from_energies = flat_zero_transfer_fraction(blaze_energy, flat_zero)
    reported_share = relative.get("blaze_energy_share")
    efficiency = from_energies if reported_share is None else float(reported_share)
    if not 0.0 < efficiency <= 1.0:
        raise ValueError(f"SLM 衍射效率非正或无效 ({efficiency}): {source}")
    return {
        "efficiency": efficiency,
        "blaze_order": str(blaze_order),
        "blaze_energy": blaze_energy,
        "flat_zero_energy": float(flat_zero),
        "lobe_share": float(lobe["ratios"][str(blaze_order)]),
        "gray_depth": payload.get("config", {}).get("gray_depth"),
        "timestamp_utc": payload.get("timestamp_utc"),
    }


def shaping_efficiency_report(
    summary: LoopSummary,
    *,
    slm_diffraction_efficiency: float | None = None,
    zero_order_dark: np.ndarray | None = None,
    zero_order_center_xy: tuple[float, float] | None = None,
    zero_order_radius_px: float | None = None,
) -> dict[str, Any]:
    """整形完成后的能量利用率报告：当前（最优）结果 vs SLM 衍射效率。

    * **能量利用率** = 最优轮 ``window_fraction``：目标窗口能量 / **CCD 全帧**
      能量。直接复用该轮已落账的诊断量，**不重新采集**，不在完成态再动设备。
    * **SLM 衍射效率** = 探针实测的 ``η = E_blaze / F0``（从平相位 0 级转移走
      的能量份额，分母是**平相位零级窗口**），见
      :func:`load_slm_diffraction_efficiency`。
    * **相对 SLM 效率** = 利用率 ÷ 衍射效率。

    ⚠ 两个分母不同（整帧 vs 平相位零级窗口），所以 ``relative_to_slm`` 只是
    粗对照，不是严格的“同一池子里拿到了几成”。严格同分母的对比需要同轮平相位
    帧（``η_s = (S - S0) / F0``），完成态不采集，因此只报数值、不设硬判定，
    并在页面文案里注明口径。

    可选地（``zero_order_dark`` / ``zero_order_center_xy`` /
    ``zero_order_radius_px`` 全部给出，且摘要保存了同场平相位与最优轮帧）另报
    ``zero_order_removal`` = 同一零级圆窗的 ``R/F0``（见
    :func:`zero_order_removal_measurement`）；缺失原因写入
    ``zero_order_removal_error``，既有键与数值不受影响。

    最优轮按 ``summary.best_score`` 匹配（它对应 best_phase）；缺 best_score
    时退化为实测分数最低且带 window_fraction 的轮次；没有任何有效轮次时
    ``round_index`` / ``window_fraction`` 为 ``None``。
    """
    best: RoundRecord | None = None
    if summary.best_score is not None:
        best = next(
            (
                r
                for r in summary.rounds
                if r.measured_score is not None
                and abs(r.measured_score - summary.best_score) < 1e-12
                and r.window_fraction is not None
            ),
            None,
        )
    if best is None:
        candidates = [
            r
            for r in summary.rounds
            if r.measured_score is not None and r.window_fraction is not None
        ]
        if candidates:
            best = min(candidates, key=lambda r: r.measured_score)
    utilization = best.window_fraction if best is not None else None
    relative = None
    if utilization is not None and slm_diffraction_efficiency is not None:
        efficiency = float(slm_diffraction_efficiency)
        if not np.isfinite(efficiency) or efficiency <= 0:
            raise ValueError("slm_diffraction_efficiency 必须为正的有限数")
        relative = utilization / efficiency
    zero_order_removal: dict[str, float] | None = None
    zero_order_removal_error: str | None = None
    if (
        zero_order_dark is None
        and zero_order_center_xy is None
        and zero_order_radius_px is None
    ):
        # 调用方未请求该口径：既有利用率报告逐键、逐值保持不变。
        pass
    elif zero_order_dark is None:
        zero_order_removal_error = "未提供同曝光暗帧，未计算搬走 0 级能量占比"
    elif zero_order_center_xy is None or zero_order_radius_px is None:
        zero_order_removal_error = (
            "未提供完整的零级圆窗参数（center_xy、radius_px），未计算搬走 0 级能量占比"
        )
    elif summary.flat_frame is None and summary.best_frame is None:
        zero_order_removal_error = "无同场平相位与最优轮实测帧，未计算搬走 0 级能量占比"
    elif summary.flat_frame is None:
        zero_order_removal_error = (
            "无同场平相位实测帧（起点相位非全零或未采集），未计算搬走 0 级能量占比"
        )
    elif summary.best_frame is None:
        zero_order_removal_error = "无最优轮实测帧，未计算搬走 0 级能量占比"
    else:
        try:
            zero_order_removal = zero_order_removal_measurement(
                summary.flat_frame,
                summary.best_frame,
                dark=zero_order_dark,
                center_xy=zero_order_center_xy,
                radius_px=float(zero_order_radius_px),
                flat_reference=summary.flat_reference_mean,
                shaped_reference=summary.best_reference_mean,
            )
        except ValueError as exc:
            zero_order_removal_error = f"计算搬走 0 级能量占比失败：{exc}"
    return {
        "round_index": best.round_index if best is not None else None,
        "window_fraction": utilization,
        "slm_diffraction_efficiency": slm_diffraction_efficiency,
        "relative_to_slm": relative,
        "zero_order_removal": zero_order_removal,
        "zero_order_removal_error": zero_order_removal_error,
    }


def score_from_metrics(entry: Mapping[str, float]) -> float:
    """闭环分数，与 transfer 验证质量同式：``1 - correlation + relative_l2``。"""
    return 1.0 - float(entry["correlation"]) + float(entry["relative_l2"])


def window_contrast_diagnosis(
    rounds: Sequence[RoundRecord],
    *,
    min_gap_ratio: float = 2.0,
) -> str | None:
    """从已测轮次诊断「窗口对比度不足」：返回中文诊断或 ``None``。

    判据：存在至少一轮带 ``cv_field`` / ``cv_target`` 的实测记录，且最近一轮的
    ``cv_field`` 比 ``cv_target`` 低 ``min_gap_ratio`` 倍以上 —— 说明实测场在窗口内
    的对比度远低于目标所需，窗口锁在静止的弥散背景上（报告 §4.6.3：窗口
    ``cv 0.60–0.63`` vs 目标 ``cv 1.6813``），闭环优化无法凭空造出目标对比度。

    只读最近一轮有对比度指标的记录，返回形如
    ``"窗口对比度不足：实测 cv_field=0.61 vs 目标 cv_target=1.68"`` 的字符串。
    """
    for record in reversed(rounds):
        metrics = record.metrics
        if not metrics:
            continue
        cv_field = metrics.get("cv_field")
        cv_target = metrics.get("cv_target")
        if cv_field is None or cv_target is None:
            continue
        cv_field = float(cv_field)
        cv_target = float(cv_target)
        if cv_target > 0 and cv_field / cv_target < 1.0 / max(min_gap_ratio, 1e-9):
            return (
                f"窗口对比度不足：实测 cv_field={cv_field:.2f} vs 目标 "
                f"cv_target={cv_target:.2f}，目标对比度在当前窗口内物理不可达，"
                "闭环优化无法凭空造出（报告 §4.6.3）"
            )
    return None


def target_field(
    xy: np.ndarray,
    *,
    centre_xy: tuple[float, float] | None = None,
    half_width: float,
    half_height: float,
    shape: str = "rect",
) -> np.ndarray:
    """在模型网格上生成目标强度场（1 在目标内，0 在外）。

    ``centre_xy`` 用**相机像素坐标**（与 ``xy`` 同一坐标系）。``None`` 取网格点的
    坐标均值 —— 即 ``analysis_grid`` 的构造中心。注意不能用 ``(width-1)/2`` 这种
    *索引*中心：``analysis_grid`` 的坐标是 6..14 这类绝对像素，拿索引中心当坐标会
    把目标凭空放到 (2, 2)，一个采样点都不覆盖。
    """
    grid = np.asarray(xy, dtype=np.float64)
    if grid.ndim != 3 or grid.shape[-1] != 2:
        raise ValueError(f"xy must be (H, W, 2), got {grid.shape}")
    if centre_xy is not None:
        cx, cy = float(centre_xy[0]), float(centre_xy[1])
    else:
        cx = float(grid[..., 0].mean())
        cy = float(grid[..., 1].mean())
    gx = grid[..., 0] - cx
    gy = grid[..., 1] - cy
    if shape == "rect":
        inside = (np.abs(gx) <= float(half_width)) & (np.abs(gy) <= float(half_height))
    elif shape == "ring":
        radius = np.hypot(gx, gy)
        inner = min(float(half_width), float(half_height)) * 0.6
        outer = max(float(half_width), float(half_height))
        inside = (radius <= outer) & (radius >= inner)
    else:
        raise ValueError("shape must be 'rect' or 'ring'")
    if not inside.any():
        raise ValueError("target covers no model-grid sample; widen the target")
    return inside.astype(np.float64)


# --------------------------------------------------------------------------- #
# 候选相位：MIL 式 Step B 更新，物理预测模型换成 transfer 的 FrozenDefocusForward
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PhaseProposal:
    """一次候选相位及其“模型估计”分数（不是实测）。

    ``predicted_score`` 是**验收尺度**分数：与
    :func:`compare_to_target` / :func:`score_from_metrics` 同式
    ``(1 - correlation) + ||p_n - t_n|| / ||t_n||``（偏置已减、两侧各自均值归一），
    量级 0–2，越小越好。它不再随预测的全局幅值单调变化 —— 旧实现用原始量纲的
    ``||p - t|| / ||t||``，动辄几百，corr 项只占 0.1%，迭代只是在压幅度
    （2026-11-28 5→300 迭代 loss 897.69→864.99 而验收 corr 由 −0.0816 恶化到
    −0.1924）。
    """

    phase: np.ndarray
    predicted_score: float
    max_step_rad: float
    rms_rad: float
    iterations: int
    history: tuple[float, ...] = ()


def candidate_digest(phase: np.ndarray) -> str:
    """候选相位的短指纹（``sha256`` 前 16 位十六进制）。

    用于识别「同一候选被重复下发」：冻结 forward + 被拒后回滚同一 ``best`` 时，
    每轮会产出逐字节相同的相位，旧的闭环因此静默消耗轮次（2026-11-28 实测 8 轮
    里 7 轮逐字节相同）。``float32`` + ``tobytes`` 是下发的实际字节，不是近似。
    """
    return hashlib.sha256(np.asarray(phase, dtype=np.float32).tobytes()).hexdigest()[
        :16
    ]


def matching_rejected_candidate(
    phase: Any,
    hashes: Mapping[str, int],
    phases: Mapping[str, Any],
    tolerance_rad: float,
) -> tuple[str, int, float] | None:
    """在已拒候选里找逐像素 ``max|Δ| ≤ tolerance_rad`` 的那个。

    为什么不能只比 ``candidate_digest``：回滚到同一 ``best`` 后重新生成的相位
    并不是逐字节相同。2026-11-30 实测第 3–8 轮候选与首轮被拒候选 ``max|Δ|``
    ``≤ 1.2e-3`` rad（``sha256`` 不同、Pearson corr ``1.0000``），旧指纹因此把
    6 轮近似重复当成了新候选。量化哈希也不能用：逐像素舍入到 ``tolerance`` 的
    格点后，409600 个元素里必然有元素跨格边界，同一候选会算出不同哈希。

    返回 ``(digest, 首次被拒轮号, max|Δ|)``；无可匹配者返回 ``None``。
    """
    if tolerance_rad <= 0.0:
        return None
    candidate = np.asarray(phase, dtype=np.float32)
    best: tuple[str, int, float] | None = None
    for digest, stored in phases.items():
        round_index = hashes.get(digest)
        if round_index is None:
            continue
        delta = float(np.max(np.abs(candidate - np.asarray(stored, dtype=np.float32))))
        if delta <= tolerance_rad and (best is None or delta < best[2]):
            best = (digest, int(round_index), delta)
    return best


def _pearson(p: Any, t: Any, torch: Any) -> Any:
    pc = p - p.mean()
    tc = t - t.mean()
    denom = torch.sqrt((pc * pc).sum() * (tc * tc).sum())
    if float(denom.detach()) <= 0:
        return torch.zeros((), dtype=p.dtype, device=p.device)
    return (pc * tc).sum() / denom


def refine_phase(
    forward: Any,
    target: np.ndarray,
    initial_phase: np.ndarray,
    *,
    iterations: int = 60,
    lr: float = 0.02,
    max_step_rad: float = 0.35,
    phase_rms_cap: float | None = 1.2,
    device: str | None = None,
    exposure_ms: float | None = None,
    bias: float | None = None,
    on_iteration: Callable[[int, float], None] | None = None,
) -> PhaseProposal:
    """在冻结的 transfer 物理预测模型上做有界相位更新（MIL Step B 的闭环版）。

    只有相位可训练；模型参数是晋级过的检查点，本轮不更新。步长通过
    ``max_step_rad`` 的 ``tanh`` 重参数化硬限制为逐像素信赖域，``phase_rms_cap``
    再限制整体相位 RMS，避免一次候选把相位推到离当前工作点很远的地方。

    两个形状必须分清, 弄反了会静默跑在错网格上:

    * ``initial_phase`` 是 **SLM 控制网格**上的相位（``grid_size`` 见检查点），
      也就是 ``FrozenDefocusForward.predict`` 吃进去的东西；
    * ``target`` 是 **相机采样网格**上的目标强度（``analysis_grid`` 的结果）。

    ``exposure_ms`` 只在检查点带 ``bias_counts`` 时才必需（模型按 counts 预测），
    不给就沿用 ``forward.exposure_ms``。

    ``device`` 不显式给出时跟随 ``forward.device``：模型在 cuda 上而相位/目标留在
    CPU 时，``_pearson`` 第一次就会抛 "Expected all tensors to be on the same
    device"。生产 GUI 正是这条路径（它不传 ``device``），2026-11-28 的 cuda 口径
    实验重测第一轮候选就因这个错配 fault。

    损失与**验收同口径**（``bias`` 为 ``None`` 时由 :func:`forward_bias` 从
    ``forward.params`` 自动取）::

        p   = clamp(predicted - bias, min=0)
        p_n = p / mean(p);  t_n = target / mean(target)
        loss = (1 - pearson(p, target)) + ||p_n - t_n|| / ||t_n||

    ``predicted_score`` 因此是**验收尺度分数**（量级 0–2），与
    :func:`compare_to_target` + :func:`score_from_metrics` 同式，不再随全局幅值
    单调下降。全暗预测（``mean(p)`` 近乎 0）没有可用梯度：该轮记 ``2.0``（最坏
    分数）并保持当前 best，绝不产生 NaN。
    """
    import torch

    if device is None:
        device = getattr(forward, "device", None)
    init = torch.as_tensor(np.asarray(initial_phase, dtype=np.float32), device=device)
    target_t = torch.as_tensor(np.asarray(target, dtype=np.float32), device=device)
    if init.ndim != 2:
        raise ValueError(
            f"initial phase must be a 2-D control grid, got {tuple(init.shape)}"
        )
    expected = tuple(target_t.shape)
    target_mean = float(target_t.detach().mean())
    if not np.isfinite(target_mean) or target_mean <= 0.0:
        raise ValueError("target must have a positive mean intensity")
    target_n = target_t / target_mean
    target_norm = torch.linalg.norm(target_n)
    if bias is None:
        bias = forward_bias(forward, exposure_ms)
    bias_value = float(bias)
    if not np.isfinite(bias_value):
        raise ValueError(f"bias must be finite, got {bias!r}")
    bias_t = torch.as_tensor(bias_value, dtype=torch.float32, device=device)
    raw = torch.zeros_like(init, requires_grad=True)
    optimizer = torch.optim.Adam([raw], lr=float(lr))
    history: list[float] = []
    best_loss = float("inf")
    best_phase = init.detach().clone()

    def _predict(phase: Any) -> Any:
        prediction = (
            forward.predict(phase, exposure_ms=exposure_ms)
            if exposure_ms is not None
            else forward.predict(phase)
        )
        while getattr(prediction, "ndim", 0) > 2:
            prediction = prediction[0]
        if tuple(prediction.shape) != expected:
            raise ValueError(
                f"forward returned {tuple(prediction.shape)} but target is {expected}; "
                "the analysis grid must be built from the same span as the checkpoint"
            )
        return prediction

    for step in range(int(iterations)):
        delta = float(max_step_rad) * torch.tanh(raw / float(max_step_rad))
        if phase_rms_cap is not None:
            # sqrt 在 0 处导数无穷；raw=0 起步时 delta=0、rms=0，若不夹紧会
            # 让 `0 * inf = nan` 顺着 clamp 反传污染第一步（实测过）。
            rms = torch.sqrt((delta * delta).mean().clamp_min(1e-12))
            cap = torch.as_tensor(
                float(phase_rms_cap), dtype=delta.dtype, device=delta.device
            )
            delta = delta * torch.clamp(cap / rms, max=1.0)
        phase = init + delta
        predicted = _predict(phase)
        field = torch.clamp_min(predicted - bias_t, 0.0)
        mean_field = field.mean()
        if float(mean_field.detach()) <= 1e-12:
            # 全暗（或整幅被偏置吃掉）：与验收同口径的最坏分数，没有可用梯度。
            value = 2.0
            history.append(value)
            if on_iteration is not None:
                on_iteration(step, value)
            continue
        field_n = field / mean_field.clamp_min(1e-12)
        correlation = _pearson(field, target_t, torch)
        rel_l2 = torch.linalg.norm(field_n - target_n) / torch.clamp(
            target_norm, min=1e-9
        )
        loss = (1.0 - correlation) + rel_l2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        history.append(value)
        if on_iteration is not None:
            on_iteration(step, value)
        if value < best_loss:
            best_loss = value
            best_phase = (init + delta).detach().clone()

    final = best_phase.detach().to("cpu").numpy()
    delta_np = final - np.asarray(initial_phase, dtype=np.float32)
    return PhaseProposal(
        phase=np.asarray(final, dtype=np.float64),
        predicted_score=float(best_loss) if np.isfinite(best_loss) else 2.0,
        max_step_rad=float(np.abs(delta_np).max()) if delta_np.size else 0.0,
        rms_rad=float(np.sqrt(np.mean(np.square(delta_np)))) if delta_np.size else 0.0,
        iterations=int(iterations),
        history=tuple(history),
    )


# --------------------------------------------------------------------------- #
# 在线适配：累计样本 → warm-start 批量重拟合 → 独立验证后晋级
# --------------------------------------------------------------------------- #


# ``load_dataset`` 只读这几个键（``fit.py:143-160``）；``frame`` /
# ``exposure_probe_frames`` 等大键不参与拟合，缓存时丢掉能省三分之二内存。
# ``window_span`` 标记样本已存分析窗口（新格式），缓存时一并留住，供
# ``load_dataset`` 走窗口读取路径。
_SAMPLE_CACHE_KEYS = ("model_phase", "raw_frames", "panel_gray", "panel_phase", "window_span")
# 缓存上限：超过就整场放弃缓存、回落磁盘读取。``samples`` 必须是**全量**映射
# （缺键会 KeyError），所以不做部分缓存/淘汰。
_SAMPLE_CACHE_MAX_BYTES = 768 * 1024 * 1024


@dataclass(frozen=True)
class AdaptationPolicy:
    """何时重拟合、何时晋级。默认值是有意保守的起点，不是光路通用精度保证。"""

    min_train_rows: int = 4
    min_validation_rows: int = 2
    refit_every: int = 2
    promotion_margin: float = 0.01
    iterations: int = 40
    lr: float = 0.01
    adaptation: str = "alignment"


@dataclass(frozen=True)
class AdaptationResult:
    """一次适配尝试的结论。``status`` 只取下列值之一。"""

    status: str  # promoted | rejected | insufficient | failed
    detail: str
    validation_score: float | None = None
    incumbent_score: float | None = None
    train_rows: int = 0
    validation_rows: int = 0
    checkpoint: str | None = None
    quality: dict[str, float] | None = None

    @property
    def promoted(self) -> bool:
        return self.status == "promoted"


def promotion_decision(
    candidate: float | None,
    incumbent: float | None,
    *,
    margin: float,
) -> tuple[bool, str]:
    """晋级判据：候选分数必须比在位检查点至少好 ``margin``，且两者都有限。

    分数越低越好（``1 - correlation + relative_l2``）。相等或更差一律不晋级：
    "没有变坏"不足以证明适配有效。
    """
    if candidate is None or incumbent is None:
        return False, "缺少可比较的验证分数"
    if not (np.isfinite(candidate) and np.isfinite(incumbent)):
        return False, "验证分数不是有限值"
    if candidate <= incumbent - float(margin):
        return True, f"验证分数 {candidate:.4f} 优于在位 {incumbent:.4f}"
    return (
        False,
        f"验证分数 {candidate:.4f} 未超过在位 {incumbent:.4f} - {float(margin):.4f}",
    )


class OnlineTransferAdapter:
    """用累计的合规样本对 transfer 物理预测模型做增量适配。

    这里"在线"指 **采集 → 追加合规样本 → warm-start 累计重拟合 → 独立验证 →
    晋级**，与硬件轮次同步推进；不是每帧一次梯度更新。每次重拟合都从**在位检查
    点**出发、用全部累计训练行，所以旧样本不会因重建模型而被遗忘，优化器动量也
    不假装能跨轮恢复。

    会话目录就是一个**真正的 transfer 数据集**：``manifest.json`` + 每行一个
    ``sample_XXXX.npz``（``model_phase`` / ``raw_frames``）。每轮多写约 5 MB
    （一帧 1944x2592 uint8），换来三件事：

    * **可重放**：整场闭环能被离线 ``fit --dataset`` 复算，而不必信任内存状态；
    * **契约单一**：``build_fit_model`` 只认磁盘 manifest，不引入第二套内存分支；
    * **可审计**：晋级检查点的训练数据就在旁边，模型变差时能追到具体轮次。

    几何与原点仍然必须来自一次**开场标定采集**（``reference_start`` + 两轴
    ``±ramp``）。没给 ``source_dataset`` 时适配不可用 —— 这不是可以放宽的门槛：
    ``load_dataset`` 缺 reference 会直接抛 ``valid reference_start required``，
    缺负 ramp 会抛 ``missing negative ramp``。
    """

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        session_dir: str | Path,
        span: int,
        device: str | None = None,
        policy: AdaptationPolicy = AdaptationPolicy(),
        radiometry: str = "exposure",
        source_dataset: str | Path | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.session_dir = Path(session_dir)
        self.span = int(span)
        self.device = device
        self.policy = policy
        self.radiometry = radiometry
        self.rows: list[dict[str, Any]] = []
        self.seeded = False
        self.seed_error: str | None = None
        self._pending_since_refit = 0
        self._next_index = 0
        # 每行载荷只解压一次：refit 每次都会重读全部样本，而 npz 解压占了
        # load_dataset 的一半（14 行 0.65 s / 1.37 s，见
        # docs/dev/refit_acceleration_profile_20261128.md §3.C）。
        self._samples: dict[str, dict[str, Any]] = {}
        self._sample_bytes = 0
        self._sample_cache_disabled = False
        self._active_forward: Any | None = None
        self._active_xy: np.ndarray | None = None
        self._reference_frame: np.ndarray | None = None
        if source_dataset is not None:
            try:
                self.seed_from_source(source_dataset)
            except Exception as exc:  # 标定缺失是可报告的结论
                # 开场标定失败不该让整页崩掉：闭环仍可只做实测，只是不训练模型。
                self.seed_error = f"开场标定不可用：{exc}"

    # -- 开场标定 ---------------------------------------------------------- #

    def seed_from_source(self, source: str | Path) -> int:
        """把既有采集数据集里的标定行与探针行复制进会话目录。

        复制而不是引用：``load_dataset`` 只按 ``directory / row["file"]`` 取载荷，
        指向外部目录会让数据集在源目录被移走或清理后**静默失效**（缺文件但不缺
        manifest 行）。复制量是 9 个标定文件 + 少量探针，远小于整场采集。

        返回新复制的载荷文件数。
        """
        import json
        import shutil

        source = Path(source)
        rows = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        usable = [
            row
            for row in rows
            if row.get("label") in {"reference_start", "reference_end"}
            or str(row.get("label", "")).startswith(("ramp_", "probe_"))
        ]
        if not any(row.get("label") == "reference_start" for row in usable):
            raise ValueError("source dataset has no reference_start row")
        self.session_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for row in usable:
            name = row["file"]
            target = self.session_dir / name
            if not target.is_file():
                shutil.copy2(source / name, target)
                copied += 1
            self.rows.append(dict(row))
        self.seeded = True
        self.write_manifest()
        return copied

    # -- 数据登记 ---------------------------------------------------------- #

    def add_round(
        self,
        *,
        phase: np.ndarray,
        frame: np.ndarray,
        exposure_ms: float,
        spot_xy: tuple[float, float],
        label: str,
        split: str = "train",
        full_scale: float = 255.0,
    ) -> str:
        """登记一轮合规实测样本，返回载荷文件名。

        ``split`` 由**事先声明的规则**决定（闭环里是"每 N 轮留一轮做验证族"），
        不能事后按结果挑：用训练过的轮次当验证会系统性高估适配效果。
        """
        import json

        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'")
        data = np.asarray(frame)
        if data.ndim != 2:
            raise ValueError(f"frame must be 2-D, got {data.shape}")
        scale = float(full_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("full_scale must be finite and positive")
        exposure = float(exposure_ms)
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError("exposure_ms must be finite and positive")
        self.session_dir.mkdir(parents=True, exist_ok=True)
        # 种子行（reference_start / ramp_* / probe_*）也叫 ``sample_NNNN.npz``：只按
        # ``_next_index`` 取号会覆盖标定载荷。2026-11-28 的 cuda 口径重测就是这样从
        # 第 4 轮起重拟合失败（被覆盖的 ramp 载荷顶替了 round_03 的验证行，指标非有限
        # → ``nonfinite validation quality``）。跳过已登记行或磁盘已占用的名字。
        taken = {str(row.get("file")) for row in self.rows}
        while True:
            name = f"sample_{self._next_index:04d}.npz"
            self._next_index += 1
            if name not in taken and not (self.session_dir / name).is_file():
                break
        pixels = np.clip(data, 0, scale)
        pixels = pixels.astype(np.uint16 if scale > 255 else np.uint8)
        # 落盘与缓存共用同一份只读副本：``phase`` 是调用方的数组，留引用会让
        # 后续原地改动污染缓存（磁盘那份是 np.savez 的拷贝，不会）。
        phase_array = np.array(phase, dtype=np.float64, copy=True)
        # 只存分析窗口：``load_dataset`` 只用 reference_start 中心 + span 的
        # (2*span+1)×(2*span+1) 窗口。全幅帧（~5MB/条）落盘+缓存在 20+ 条时
        # 会逼近缓存上限并回落磁盘读盘，是实验 refit 慢于离线的主因。
        window_frames, window_marker = self._crop_analysis_window(pixels)
        save_kwargs = (
            {"window_span": np.int64(window_marker)} if window_marker is not None else {}
        )
        np.savez_compressed(
            self.session_dir / name,
            model_phase=phase_array,
            raw_frames=window_frames,
            **save_kwargs,
        )
        # 载荷就在手里：留一份，后续 refit 不必重新解压这个文件。
        self._remember_sample(
            name,
            {"model_phase": phase_array, "raw_frames": window_frames, **save_kwargs},
        )
        row = {
            "file": name,
            "label": label,
            "split": split,
            "exposure_ms": exposure,
            "peak": float(pixels.max()),
            "full_scale": scale,
            "settled": {"settled": True},
            "exposure_status": "ok",
            "spot_xy": [float(spot_xy[0]), float(spot_xy[1])],
            "frames": {"frames": 1},
            "source": "closed_loop",
        }
        self.rows.append(row)
        self._pending_since_refit += 1
        # 立即落 manifest: 进程被杀也不会留下"有载荷没登记"的半轮。
        path = self.write_manifest()
        (path.parent / f"{Path(name).stem}.row.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )
        return name

    def _crop_analysis_window(self, pixels: np.ndarray) -> tuple[np.ndarray, int | None]:
        """裁剪到 ``load_dataset`` 实际读取的分析窗口。

        返回 ``(frames, window_span_marker)``：``frames`` 为 ``(1, w, w)``
        窗口（裁剪成功）或退化全幅 ``(1, H, W)``；``window_span_marker`` 为
        ``self.span``（裁剪成功）或 ``None``（无参考中心 / 窗口越界，退化全幅，
        ``load_dataset`` 走原路径）。窗口中心 = ``reference_start`` 的
        ``spot_xy``，网格 = ``analysis_grid(centre, span)``，与
        ``transfer.fit.load_dataset`` 逐点对齐 —— 窗口模式下 ``load_dataset``
        直接把 ``frame`` 送入 ``count_rate``，无需再按绝对 xy 裁剪。
        """
        reference = next(
            (row for row in self.rows if row.get("label") == "reference_start"),
            None,
        )
        if reference is None:
            return pixels[None, ...], None
        # 与 ``transfer.fit.spot`` 同口径：优先 ``spot_xy``，否则退回
        # ``spot`` 质心 dict（历史 capture manifest 没有 ``spot_xy``）。
        ref_spot = reference.get("spot_xy")
        if ref_spot is None:
            spot_dict = reference.get("spot")
            if spot_dict is None:
                return pixels[None, ...], None
            ref_spot = [spot_dict[f"centroid_{axis}"] for axis in ("x", "y")]
        centre_xy = (float(ref_spot[0]), float(ref_spot[1]))
        xy = analysis_grid(centre_xy, self.span)
        xs = xy[..., 0].astype(int)
        ys = xy[..., 1].astype(int)
        height, width = pixels.shape
        if (
            xs.min() < 0
            or xs.max() >= width
            or ys.min() < 0
            or ys.max() >= height
        ):
            return pixels[None, ...], None
        return pixels[ys, xs][None, ...], self.span

    # -- 就绪与重拟合 ------------------------------------------------------ #

    def counts(self) -> tuple[int, int]:
        train = sum(1 for row in self.rows if row.get("split") == "train")
        validation = sum(1 for row in self.rows if row.get("split") == "validation")
        return train, validation

    def ready(self) -> bool:
        """是否够一次适配尝试（行数 + 自上次重拟合以来的新样本）。"""
        if not self.seeded:
            return False
        train, validation = self.counts()
        return (
            train >= self.policy.min_train_rows
            and validation >= self.policy.min_validation_rows
            and self._pending_since_refit >= self.policy.refit_every
        )

    def write_manifest(self) -> Path:
        import json

        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "manifest.json"
        path.write_text(json.dumps(self.rows, indent=2), encoding="utf-8")
        return path

    # -- 载荷缓存 ---------------------------------------------------------- #

    def _remember_sample(self, name: str, payload: Mapping[str, Any]) -> None:
        """留住一行的 ``load_dataset`` 输入，供后续 refit 复用。

        只留拟合真正读的键（``_SAMPLE_CACHE_KEYS``）；缓存超上限时整场放弃
        并回落磁盘读取 —— 部分映射会让 ``load_dataset`` 抛 ``KeyError``。
        """
        if self._sample_cache_disabled or name in self._samples:
            return
        kept = {
            key: np.asarray(payload[key])
            for key in _SAMPLE_CACHE_KEYS
            if key in payload
        }
        if not {"model_phase", "raw_frames"} <= kept.keys():
            return
        size = sum(int(array.nbytes) for array in kept.values())
        if self._sample_bytes + size > _SAMPLE_CACHE_MAX_BYTES:
            self._samples.clear()
            self._sample_bytes = 0
            self._sample_cache_disabled = True
            return
        self._samples[name] = kept
        self._sample_bytes += size

    def _samples_for_refit(self) -> dict[str, dict[str, Any]] | None:
        """全量 ``{manifest file: payload}``；缺一行就返回 ``None`` 走磁盘。"""
        if self._sample_cache_disabled:
            return None
        for row in self.rows:
            name = str(row["file"])
            if name in self._samples:
                continue
            path = self.session_dir / name
            if not path.is_file():
                return None
            with np.load(path) as payload:
                kept = {
                    key: np.array(payload[key])
                    for key in _SAMPLE_CACHE_KEYS
                    if key in payload.files
                }
            self._remember_sample(name, kept)
            if name not in self._samples:
                return None
        return self._samples

    def refit(self) -> AdaptationResult:
        """累计重拟合一次；**只有独立验证确认更好**才替换在位检查点。"""
        train, validation = self.counts()
        if not self.seeded:
            return AdaptationResult(
                status="insufficient",
                detail=self.seed_error
                or "未提供开场标定（reference_start + ramp_*），不改模型",
                train_rows=train,
                validation_rows=validation,
            )
        if (
            train < self.policy.min_train_rows
            or validation < self.policy.min_validation_rows
        ):
            return AdaptationResult(
                status="insufficient",
                detail=f"训练 {train}/验证 {validation} 行不足",
                train_rows=train,
                validation_rows=validation,
            )

        import torch

        from ao_shaping.tools.slm.transfer.adaptation import validation_quality
        from ao_shaping.tools.slm.transfer.fit import build_fit_model, fit_loss

        try:
            self.write_manifest()
            candidate = build_fit_model(
                self.session_dir,
                self.checkpoint,
                span=self.span,
                device=self.device,
                adaptation=self.policy.adaptation,
                radiometry=self.radiometry,
                samples=self._samples_for_refit(),
            )
            # 在位基线先在同一实例上评估：fit_loss 只读模型参数（no_grad），
            # 因此不必再建第二个模型。等价性已离线逐位验证（同设备的 loss 曲线、
            # 端点与 best 参数、候选/在位 score 全等，评估后模型快照不变）：
            # docs/dev/refit_acceleration_profile_20261128.md §3.B。
            with torch.no_grad():
                _, incumbent_entry, _ = fit_loss(candidate.model, candidate)
            incumbent_quality = validation_quality(incumbent_entry, candidate.rows)
            incumbent_score = float(incumbent_quality["score"])

            optimizer = candidate.model.optimizer
            best_entry: dict[str, Any] | None = None
            best_loss = float("inf")
            for step in range(int(self.policy.iterations)):
                loss, entry, _ = fit_loss(candidate.model, candidate, iteration=step)
                # 迭代选择只看**训练**损失；验证集留到晋级判据里用一次。
                if entry["loss"] < best_loss:
                    best_loss = float(entry["loss"])
                    best_entry = entry
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    candidate.model.d.clamp_(-2, 2)
                    candidate.model.center.clamp_(0, 1920)
                    candidate.model.log_width.clamp_(
                        float(np.log(80)), float(np.log(800))
                    )
            if best_entry is None:
                raise RuntimeError("no training iteration completed")
            quality = validation_quality(best_entry, candidate.rows)
            candidate_score = float(quality["score"])
        except Exception as exc:  # 适配失败必须是可报告的结论
            return AdaptationResult(
                status="failed",
                detail=f"重拟合失败：{exc}",
                train_rows=train,
                validation_rows=validation,
            )

        promote, detail = promotion_decision(
            candidate_score, incumbent_score, margin=self.policy.promotion_margin
        )
        if not promote:
            return AdaptationResult(
                status="rejected",
                detail=detail,
                validation_score=candidate_score,
                incumbent_score=incumbent_score,
                train_rows=train,
                validation_rows=validation,
                quality=quality,
            )

        checkpoint = self._export_checkpoint(best_entry, candidate)
        self.checkpoint = checkpoint
        self._pending_since_refit = 0
        self._active_forward = None
        self._active_xy = None
        return AdaptationResult(
            status="promoted",
            detail=detail,
            validation_score=candidate_score,
            incumbent_score=incumbent_score,
            train_rows=train,
            validation_rows=validation,
            checkpoint=str(checkpoint),
            quality=quality,
        )

    def _export_checkpoint(self, entry: Mapping[str, Any], comps: Any) -> Path:
        """按 ``fit`` 的同一 schema 写出自包含检查点（可被 ``load_frozen_parameters`` 直读）。

        字段必须补齐 ``ramp_matrix`` / ``grid_size`` / ``fft_size`` /
        ``pixel_samples`` / 配准位移，否则重载会退回 ``config.json`` 上游链 ——
        那条链指向的是**原始采集**目录，闭环会话里并不存在。

        ``command_panel_layout`` / ``registration_scale`` / ``phase_gain`` 同理
        必须取自**源检查点**（``load_frozen_parameters``）而不是 ``entry``：
        适配产物可能没有这些键，写进 ``entry`` 默认值（``control_grid`` / 1.0）
        会让重载后的模型与原模型不一致。
        """
        import json

        from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
            load_frozen_parameters,
        )

        target = self.session_dir / f"promoted_{len(self.rows):04d}"
        target.mkdir(parents=True, exist_ok=True)

        # 源检查点不可读时（老测试的占位目录）退回 ``comps.old`` —— 它本来就是
        # ``build_fit_model`` 从同一检查点读出的有效参数。
        try:
            source = load_frozen_parameters(self.checkpoint)
        except (FileNotFoundError, KeyError, OSError):
            source = None

        def source_value(name: str, default: Any) -> Any:
            if source is not None and hasattr(source, name):
                return getattr(source, name)
            return getattr(comps.old, name, default)

        parameters = dict(entry["parameters"])
        parameters.update(
            ramp_matrix=comps.matrix.tolist(),
            # grid_size / fft_size / pixel_samples 已由 ``comps.old``（即源检查点）
            # 提供；这里以源为准，避免 ``entry`` 的旧默认值覆盖。
            grid_size=int(source_value("grid_size", comps.old.grid_size)),
            fft_size=int(source_value("fft_size", comps.old.fft_size)),
            pixel_samples=int(source_value("pixel_samples", comps.old.pixel_samples)),
            command_panel_layout=str(source_value("command_panel_layout", "control_grid")),
            registration_scale=float(source_value("registration_scale", 1.0)),
            phase_gain=float(source_value("phase_gain", 1.0)),
            # registration_value 是 (dy, dx) 或 None（见 physical_forward_fit.py:223）；
            # 适配产物可能没有配准位移，写 None 与 fit.py:574 的 schema 一致。
            registration_shift_ccd_px=(
                [float(v) for v in comps.model.registration_value]
                if comps.model.registration_value is not None
                else None
            ),
        )
        (target / "frozen_parameters.json").write_text(
            json.dumps(parameters, indent=2), encoding="utf-8"
        )
        return target

    # -- 供候选生成用的物理预测模型 -------------------------------------------- #

    def set_reference_frame(self, frame: np.ndarray) -> None:
        """保存当前会话平场；检查点晋级或网格变化后仍使用同一相机锚点。"""
        self._reference_frame = np.array(frame, copy=True)
        if self._active_forward is not None:
            self._active_forward.align_reference_frame(self._reference_frame)

    def forward(self, xy: np.ndarray) -> Any:
        """返回当前在位检查点对应的 ``FrozenDefocusForward``（惰性、按网格缓存）。

        ``xy`` 一旦变化就重建：物理预测模型把相机采样坐标固化在构造里，拿旧实例喂新
        网格会静默给出错位的预测。
        """
        from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
            FrozenDefocusForward,
            load_frozen_parameters,
        )

        if (
            self._active_forward is None
            or self._active_xy is None
            or not np.array_equal(self._active_xy, xy)
        ):
            params = load_frozen_parameters(self.checkpoint)
            self._active_forward = FrozenDefocusForward(
                params, np.asarray(xy), device=self.device,
                reference_frame=self._reference_frame,
            )
            self._active_xy = np.asarray(xy)
        return self._active_forward


# --------------------------------------------------------------------------- #
# 设备事务与轮次编排
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CapturedFrame:
    """一次采集的结果。``frame_id`` 用于证明它晚于本次相位写入。"""

    frame: np.ndarray
    frame_id: int
    exposure_ms: float
    full_scale: float
    monotonic_ns: int


class Bench(Protocol):
    """单线程串行的设备事务。实现方负责打开/关闭设备与稳定等待。

    ``open`` 由 :meth:`ClosedLoopRunner.run` 在 worker 线程里、任何其他调用之前
    执行一次（打开设备、设曝光、丢过渡帧都在这里）；``close`` 在 ``finally`` 里
    调用，且必须可重复调用。``apply_phase`` 必须在返回前完成"写入确认 + 稳定"，
    否则闭环会拿旧图案配新帧。``capture`` 只取**新**帧（必要时丢弃过渡帧），
    不得返回缓冲旧帧。
    """

    def open(self) -> None: ...

    def describe(self) -> dict[str, Any]: ...

    def apply_phase(
        self, phase: np.ndarray, *, purpose: str = "candidate"
    ) -> str: ...

    def capture(self, *, purpose: str = "candidate") -> CapturedFrame: ...

    def close(self) -> None: ...


@dataclass
class RoundRecord:
    """一轮的完整记录。页面与日志都从这里取数，不各自重算。"""

    round_index: int
    phase_id: str
    frame_id: int
    exposure_ms: float
    gate: FrameGate
    metrics: dict[str, float] | None = None
    measured_score: float | None = None
    predicted_score: float | None = None
    phase_step_rms: float | None = None
    window_fraction: float | None = None
    #: 本轮环形参考区的原始灰度均值（``None`` = 未启用参考环或该帧未通过门禁）。
    reference_mean: float | None = None
    decision: str | None = None  # baseline | accept | reject | auto | gate_fail
    adaptation: str | None = None
    note: str = ""


@dataclass(frozen=True)
class LoopEvent:
    """控制器 → 页面的事件。页面只渲染，不推断状态。"""

    kind: str
    payload: Any = None
    state: LoopState | None = None


@dataclass
class LoopSummary:
    state: LoopState
    rounds: list[RoundRecord] = field(default_factory=list)
    applied_phase: np.ndarray | None = None
    best_phase: np.ndarray | None = None
    best_score: float | None = None
    applied_score: float | None = None
    reason: str = ""
    adaptation: AdaptationResult | None = None
    #: 同场平相位基准帧（仅当 ``config.start_phase`` 全零时保存）及其帧号，
    #: 供完成态计算「搬走 0 级能量占比」。大数组不进 repr、不序列化。
    flat_frame: np.ndarray | None = field(default=None, repr=False)
    flat_frame_id: int | None = None
    #: 当前最优轮实测帧及其帧号；基准轮即最优时与 ``flat_frame`` 指向不同副本。
    best_frame: np.ndarray | None = field(default=None, repr=False)
    best_frame_id: int | None = None
    #: 平场基准帧 / 最优轮帧各自的环形参考区原始灰度均值。两值都有效时，
    #: 完成态把整形帧的 0 级能量折算到平场帧的光照水平再相减。
    flat_reference_mean: float | None = None
    best_reference_mean: float | None = None
    #: 热启动判比结论（一行中文）；没有配置热启动时为空。
    warm_start_detail: str = ""


@dataclass(frozen=True)
class ClosedLoopConfig:
    """一次闭环运行的固定契约。开跑后不可变。"""

    xy: np.ndarray
    target: np.ndarray
    start_phase: np.ndarray
    max_rounds: int = 8
    candidate_policy: str = "confirm"  # confirm | auto
    auto_accept_margin: float = 0.0
    max_consecutive_gate_failures: int = 3
    max_rounds_without_improvement: int = 5
    step_iterations: int = 60
    step_lr: float = 0.02
    max_step_rad: float = 0.35
    phase_rms_cap: float | None = 1.2
    adapt: bool = True
    exposure_ms: float | None = None
    #: 开场自动曝光：在起点相位下收放曝光，把峰值压进门禁可用区间再开始闭环。
    #: 默认关闭以保持旧行为逐位不变；实验脚本应显式打开（2026-11-30 的
    #: ``--exposure-ms 0.2`` 让基准帧直接饱和、10 轮一轮未跑）。
    auto_expose: bool = False
    auto_expose_target_fraction: float = 0.6
    auto_expose_max_steps: int = 6
    auto_expose_band: float = 0.2
    validation_every: int = 3
    #: 门禁通过但被拒绝的候选轮也登记为适配样本（默认关闭，旧行为逐位不变）。
    #: 被拒只说明"没比当前相位更好"，并不否定这一帧是 (候选相位, 实测帧) 的
    #: 可信观测；开启后能避免训练行只来自被接受轮次而卡住 ready()。
    register_rejected_samples: bool = False
    #: 候选去重：下发前把候选相位字节与本场**已被拒**候选比对，命中则不下发，
    #: 只发 ``duplicate_candidate`` 事件（不产生帧、不消耗轮次）。跨路径点共享
    #: ``rejected_candidate_hashes`` 才能真正压住"冻结 forward + 回滚同一 best →
    #: 每轮产出同一相位"的重复（2026-11-28 实测 8 轮里 7 轮逐字节相同）。
    reject_duplicate_candidates: bool = False
    max_consecutive_duplicate_candidates: int = 3
    #: ``phase_sha256 -> 首次被拒的轮号``。会话层传同一个 dict 给每个路径点的
    #: runner，就能跨路径点去重。
    rejected_candidate_hashes: dict[str, int] = field(default_factory=dict)
    #: 候选去重的幅值容差（弧度，逐像素最大允许差）。0 表示只认逐字节相同。
    #: 冻结 forward 回滚同一 ``best`` 后重新生成的相位只差数值噪声
    #: （2026-11-30 实测 max|Δ| ≤ 1.2e-3 rad，真不同候选 ≥ 1.2 rad），
    #: 逐字节指纹漏掉了这些近似重复。
    duplicate_candidate_tolerance_rad: float = 0.01
    #: ``phase_sha256 -> 首次被拒的相位数组``，供容差判等；与
    #: ``rejected_candidate_hashes`` 同生命周期、同样跨路径点共享。
    rejected_candidate_phases: dict[str, np.ndarray] = field(default_factory=dict)
    thresholds: GateThresholds = GateThresholds()
    #: 热启动起点（上一次最优相位 + 判比参照）。给出时，``start_phase`` 会被当作
    #: 复用候选：先按该相位取一帧，与参照判"光路是否还是上次那条"，通过则直接以
    #: 它为起点，不通过则回落到零相位重新取基准帧。见
    #: :mod:`ao_shaping.gui.slm.closed_loop_warm_start`。
    warm_start: WarmStart | None = None
    #: 参考环（能量类指标的第二通道）内半径，像素；0 = 不启用。
    #: 启用后门禁 ``low_signal`` 按「峰值 − 环均值」判，``window_fraction`` 与
    #: 「搬走 0 级能量占比」按环均值扣本底/折算光照，口径与
    #: :mod:`ao_shaping.tools.slm.phase_speed` 的 ``reference_mode="annulus"``
    #: 一致（**原始灰度均值，不扣逐帧中位数**）。
    reference_inner_px: int = 0
    #: 参考环外半径，像素。
    reference_outer_px: int = 0
    #: 参考环相对 0 级中心的内缩半径，像素（环从该半径之外开始）。
    reference_window_radius_px: int = 16

    def __post_init__(self) -> None:
        if self.candidate_policy not in {"confirm", "auto"}:
            raise ValueError("candidate_policy must be 'confirm' or 'auto'")
        if int(self.reference_window_radius_px) < 1:
            raise ValueError("reference_window_radius_px must be >= 1")
        _validate_reference_ring(
            self.reference_inner_px, self.reference_outer_px
        )
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        xy = np.asarray(self.xy)
        target = np.asarray(self.target)
        phase = np.asarray(self.start_phase)
        if xy.ndim != 3 or xy.shape[-1] != 2:
            raise ValueError("xy must be (H, W, 2)")
        if target.shape != xy.shape[:2]:
            raise ValueError("target must match the analysis grid")
        # 相位在 **SLM 控制网格**上，与目标/相机网格尺度不同，不能要求同形。
        if phase.ndim != 2:
            raise ValueError("start_phase must be a 2-D control-grid phase")
        if self.warm_start is not None:
            warm_phase = np.asarray(self.warm_start.phase)
            if warm_phase.shape != phase.shape:
                raise ValueError(
                    "warm_start.phase must match start_phase on the control grid, "
                    f"got {warm_phase.shape} vs {phase.shape}"
                )
            # 有热启动就用侧车相位覆盖调用方传来的零相位：调用方即使忘了同步，
            # 也绝不会"带着 warm_start 配置去探测全零起点"。
            object.__setattr__(self, "start_phase", np.array(warm_phase, copy=True))
        if self.exposure_ms is not None:
            if not np.isfinite(self.exposure_ms) or self.exposure_ms <= 0:
                raise ValueError("exposure_ms must be finite and positive")
        if not 0.0 < float(self.auto_expose_target_fraction) < 1.0:
            raise ValueError("auto_expose_target_fraction must be in (0, 1)")
        if int(self.auto_expose_max_steps) < 1:
            raise ValueError("auto_expose_max_steps must be >= 1")
        if not 0.0 <= float(self.auto_expose_band) < 1.0:
            raise ValueError("auto_expose_band must be in [0, 1)")
        if self.validation_every < 0:
            raise ValueError("validation_every must be >= 0")
        if int(self.max_consecutive_duplicate_candidates) < 1:
            raise ValueError("max_consecutive_duplicate_candidates must be >= 1")
        tolerance = float(self.duplicate_candidate_tolerance_rad)
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError(
                "duplicate_candidate_tolerance_rad must be finite and >= 0"
            )


class ClosedLoopRunner:
    """闭环绕编排：**阻塞式**跑完整场，由工作线程调用。

    只在轮次边界响应暂停/停止/接受/拒绝；一轮内部的"写相位—采集—配对"不会被
    打断，因此不会出现半完成的事务。
    """

    def __init__(
        self,
        bench: Bench,
        *,
        config: ClosedLoopConfig,
        forward: Any | None = None,
        adapter: OnlineTransferAdapter | None = None,
        on_event: Callable[[LoopEvent], None] | None = None,
        on_frame: Callable[[CapturedFrame, RoundRecord | None], None] | None = None,
    ) -> None:
        self.bench = bench
        self.config = config
        self.forward = forward
        self.adapter = adapter
        self._on_event = on_event
        self._on_frame = on_frame
        self.state = LoopState.IDLE
        self.summary = LoopSummary(state=LoopState.IDLE)

        self._lock = threading.Lock()
        self._decision: str | None = None
        self._decision_ready = threading.Event()
        self._pause = threading.Event()
        self._pause.set()
        self._stop = threading.Event()
        #: **生效曝光**：曝光前处理会把工作点从 ``config.exposure_ms`` 挪走，
        #: 此后门禁的 ``expected_exposure_ms`` 与 ``forward_bias`` 都必须用这个
        #: 值，否则改完曝光每帧都会被判 ``exposure_mismatch``。
        requested = config.exposure_ms
        self._exposure_ms = float(requested) if requested is not None else float("nan")
        self._exposure_probe: ExposureProbe | None = None

    # -- 外部控制（GUI 线程） ---------------------------------------------- #

    def request_accept(self) -> None:
        self._set_decision("accept")

    def request_reject(self) -> None:
        self._set_decision("reject")

    def request_pause(self) -> None:
        if self.state in {LoopState.STOPPED, LoopState.FAULT}:
            return
        self._pause.clear()
        self._emit(LoopEvent("pause_requested"), state=LoopState.PAUSED)

    def request_resume(self) -> None:
        self._pause.set()

    def request_stop(self) -> None:
        self._stop.set()
        self._pause.set()
        self._set_decision("stop")
        self._emit(LoopEvent("stop_requested"), state=LoopState.STOPPING)

    def _set_decision(self, value: str) -> None:
        with self._lock:
            self._decision = value
        self._decision_ready.set()

    # -- 事件 -------------------------------------------------------------- #

    def _emit(self, event: LoopEvent, state: LoopState | None = None) -> None:
        if state is not None:
            self.state = state
            self.summary.state = state
            event = LoopEvent(event.kind, event.payload, state)
        if self._on_event is not None:
            self._on_event(event)

    def _run_auto_exposure(self, phase: np.ndarray) -> str | None:
        """在给定相位下重定曝光工作点；返回失败原因（成功为 None）。

        热启动回落零相位后必须再调一次：曝光是在复用相位下定下的，零相位把光
        全部压回 0 级，峰值可能翻几倍。只改曝光、不改相位，判据与门禁同口径。
        """
        config = self.config
        setter = getattr(self.bench, "set_exposure", None)
        if setter is None:
            return "配置要求自动曝光，但 Bench 未实现 set_exposure"
        self._set_state(LoopState.PREFLIGHT, "自动曝光")
        probe = auto_expose(
            self.bench,
            phase,
            policy=AutoExposurePolicy(
                target_peak_fraction=float(config.auto_expose_target_fraction),
                saturating_fraction=float(config.thresholds.saturation_fraction),
                min_peak_fraction=float(config.thresholds.min_peak_fraction),
                min_peak_counts=float(config.thresholds.min_peak_counts),
                max_steps=int(config.auto_expose_max_steps),
                band=float(config.auto_expose_band),
            ),
        )
        self._exposure_probe = probe
        self._emit(LoopEvent("exposure", probe.as_dict()))
        if not probe.ok:
            return f"自动曝光未取得可用工作点：{probe.reason}"
        self._exposure_ms = float(probe.exposure_ms)
        return None

    def _set_state(self, state: LoopState, note: str = "") -> None:
        self._emit(LoopEvent("state", note), state=state)

    # -- 主流程 ------------------------------------------------------------ #

    def run(self) -> LoopSummary:
        """跑完整场并返回摘要；任何故障都落到 ``FAULT`` 并带上原因。

        一条不可妥协的顺序：**帧的门禁先于一切判断**。门禁未通过的帧没有资格被
        接受、被比较或被喂给适配 —— 否则"饱和帧 = 分数 0 = 看起来最好"会把闭环
        直接推向过曝。
        """
        config = self.config
        self._set_state(LoopState.PREFLIGHT)
        grid = np.asarray(config.xy)
        target = np.asarray(config.target, dtype=np.float64)
        applied_phase = np.asarray(config.start_phase, dtype=np.float64)
        opened = False

        try:
            # 设备事务的唯一入口: 打开并配置 SLM/CCD（含曝光与过渡帧丢弃）。
            # 缺了这一步, describe/apply_phase/capture 都无从谈起 —— 真实的
            # HardwareBench 会直接抛 "open() must be called first"。
            self.bench.open()
            opened = True
            info = self.bench.describe()
            self._emit(LoopEvent("bench", info))
            self._cl_apply_bench_exposure()

            if config.auto_expose:
                failure = self._run_auto_exposure(applied_phase)
                if failure is not None:
                    return self._finish(LoopState.FAULT, failure)
                info = dict(info)
                info["exposure_ms"] = self._exposure_ms
                if self._exposure_probe is not None:
                    info["auto_expose"] = self._exposure_probe.as_dict()
                self._emit(LoopEvent("bench", info))

            warm_start = config.warm_start
            warm_note = ""
            baseline: RoundRecord
            if warm_start is None:
                baseline = self._measure(applied_phase, "r00", 0, None)
            else:
                # 复用候选只取一帧: 这一帧既是"光路是否还是上次那条"的证据, 也是
                # 判比成立时的基准帧 —— 判比因此不需要额外的设备占用。
                probe_round = self._measure(applied_phase, "r00", 0, None)
                if probe_round.gate.ok:
                    verdict = judge_warm_start(self._last_frame, warm_start)
                else:
                    verdict = WarmStartVerdict(
                        False,
                        f"复用起点未通过门禁：{describe_gate(probe_round.gate)}",
                    )
                payload = dict(verdict.as_dict())
                payload["frame_id"] = probe_round.frame_id
                payload["gate"] = describe_gate(probe_round.gate)
                self._emit(LoopEvent("warm_start", payload))
                if verdict.ok:
                    baseline = probe_round
                    warm_note = verdict.reason
                else:
                    self._emit(LoopEvent("log", f"热启动回落零相位：{verdict.reason}"))
                    applied_phase = np.zeros_like(applied_phase)
                    if config.auto_expose:
                        # 曝光是在整形相位下定下的; 零相位把全部能量压回 0 级,
                        # 沿用旧曝光很可能饱和, 必须在回落起点重定工作点。
                        failure = self._run_auto_exposure(applied_phase)
                        if failure is not None:
                            return self._finish(LoopState.FAULT, failure)
                    baseline = self._measure(applied_phase, "r00", 0, None)
                    warm_note = f"回落零相位：{verdict.reason}"
            if not baseline.gate.ok:
                baseline.decision = "baseline_fail"
                baseline.note = describe_gate(baseline.gate)
                self._emit(LoopEvent("round", baseline))
                return self._finish(
                    LoopState.FAULT,
                    f"起点相位未取得有效帧，未开始闭环：{describe_gate(baseline.gate)}",
                )
            previous_centroid = baseline.gate.centroid_xy
            baseline.decision = "baseline"
            baseline.note = warm_note
            self.summary.warm_start_detail = warm_note
            self.summary.applied_phase = applied_phase
            self.summary.best_phase = applied_phase
            self.summary.applied_score = baseline.measured_score
            self.summary.best_score = baseline.measured_score
            baseline_frame = np.array(self._last_frame, dtype=np.float64, copy=True)
            if np.all(applied_phase == 0.0):
                # 只有**实际下发**的全零相位才是「平相位同场基准」；热启动成立时
                # 用的是复用相位，退化回落后的零相位则确实取得了一次平场基准。
                self.summary.flat_frame = np.array(baseline_frame, copy=True)
                self.summary.flat_frame_id = baseline.frame_id
                self.summary.flat_reference_mean = baseline.reference_mean
                self._align_reference_origin(baseline_frame)
            self.summary.best_frame = np.array(baseline_frame, copy=True)
            self.summary.best_frame_id = baseline.frame_id
            self.summary.best_reference_mean = baseline.reference_mean
            self.summary.rounds.append(baseline)
            self._emit(LoopEvent("round", baseline), state=LoopState.MEASURING)

            consecutive_failures = 0
            since_improvement = 0
            duplicate_streak = 0
            for index in range(1, int(config.max_rounds) + 1):
                boundary = self._await_boundary()
                if boundary == "stop":
                    return self._finish(LoopState.STOPPED, "运行中停止：当前相位保持")

                adaptation: AdaptationResult | None = None
                if config.adapt and self.adapter is not None and self.adapter.ready():
                    self._set_state(LoopState.UPDATING, "适配重拟合")
                    adaptation = self.adapter.refit()
                    self._emit(LoopEvent("adaptation", adaptation))
                    if adaptation.promoted:
                        self.forward = self.adapter.forward(grid)

                forward = (
                    self.forward
                    if self.forward is not None
                    else self._adapter_forward(grid)
                )
                if forward is None:
                    return self._finish(
                        LoopState.FAULT, "没有可用的物理预测模型，无法生成候选"
                    )

                self._set_state(LoopState.UPDATING, f"生成第 {index} 轮候选")
                # 候选生成与验收必须同一口径：同一个 bias 既进损失（refine_phase）
                # 也进实测指标（_measure），否则"预测变好"与"实测变好"会再次分家。
                bias = forward_bias(
                    forward,
                    self._exposure_ms if np.isfinite(self._exposure_ms) else None,
                )
                proposal = refine_phase(
                    forward,
                    target,
                    self.summary.applied_phase,
                    iterations=config.step_iterations,
                    lr=config.step_lr,
                    max_step_rad=config.max_step_rad,
                    phase_rms_cap=config.phase_rms_cap,
                    exposure_ms=(
                        self._exposure_ms if np.isfinite(self._exposure_ms) else None
                    ),
                    bias=bias,
                )

                digest = candidate_digest(proposal.phase)
                matched_digest: str | None = None
                matched_round: int | None = None
                matched_delta = 0.0
                if config.reject_duplicate_candidates:
                    matched_round = config.rejected_candidate_hashes.get(digest)
                    if matched_round is not None:
                        matched_digest = digest
                    else:
                        match = matching_rejected_candidate(
                            proposal.phase,
                            config.rejected_candidate_hashes,
                            config.rejected_candidate_phases,
                            float(config.duplicate_candidate_tolerance_rad),
                        )
                        if match is not None:
                            matched_digest, matched_round, matched_delta = match
                if matched_round is not None:
                    # 与已被拒相位相同（逐字节相同，或逐像素差 ≤ 容差）：不下发、
                    # 不取帧、不落盘相位/帧，只留一条 duplicate_candidate 记录。
                    # 冻结 forward 下重复生成是常态，不能靠"再试一次"消耗轮次。
                    duplicate_streak += 1
                    duplicate = {
                        "event": "duplicate_candidate",
                        "phase_sha256": digest,
                        "matched_phase_sha256": matched_digest,
                        "matches_round": int(matched_round),
                        "max_abs_delta_rad": float(matched_delta),
                        "tolerance_rad": float(
                            config.duplicate_candidate_tolerance_rad
                        ),
                        "round_index": int(index),
                        "consecutive": int(duplicate_streak),
                    }
                    self._emit(
                        LoopEvent("duplicate_candidate", duplicate),
                        state=LoopState.UPDATING,
                    )
                    if duplicate_streak >= int(
                        config.max_consecutive_duplicate_candidates
                    ):
                        base_reason = (
                            f"连续 {duplicate_streak} 次候选与已被拒相位相同"
                            f"（sha256 {matched_digest}，首见于第 {int(matched_round)} 轮，"
                            f"max|Δ|={matched_delta:.2e} rad）："
                            "不再静默消耗轮次，转人工决策"
                        )
                        diagnosis = window_contrast_diagnosis(self.summary.rounds)
                        if diagnosis is not None:
                            base_reason = f"{base_reason}；{diagnosis}"
                        return self._finish(
                            LoopState.STOPPED,
                            base_reason,
                        )
                    continue
                duplicate_streak = 0

                self._set_state(LoopState.MEASURING, f"下发第 {index} 轮候选")
                record = self._measure(
                    proposal.phase, f"r{index:02d}", index, previous_centroid
                )
                record.predicted_score = proposal.predicted_score
                record.phase_step_rms = proposal.rms_rad
                record.adaptation = (
                    adaptation.status if adaptation is not None else None
                )

                if not record.gate.ok:
                    # 门禁失败 = 本轮没有可用证据。回滚到已确认相位，绝不"因为
                    # 分数看起来是 0 而接受"。
                    record.decision = "gate_fail"
                    record.note = describe_gate(record.gate)
                    consecutive_failures += 1
                    self._rollback(self.summary.applied_phase)
                    self.summary.rounds.append(record)
                    self._emit(LoopEvent("round", record), state=LoopState.MEASURING)
                    if consecutive_failures >= config.max_consecutive_gate_failures:
                        return self._finish(
                            LoopState.FAULT,
                            f"连续 {consecutive_failures} 轮帧门禁未通过，已停止",
                        )
                    continue

                consecutive_failures = 0
                previous_centroid = record.gate.centroid_xy

                applied = self.summary.applied_score
                measured = record.measured_score
                if applied is None or measured is None:
                    record.decision = "gate_fail"
                    record.note = "缺少可比较的实测分数"
                    self._rollback(self.summary.applied_phase)
                    self.summary.rounds.append(record)
                    self._emit(LoopEvent("round", record), state=LoopState.MEASURING)
                    continue

                if config.candidate_policy == "auto":
                    accepted = measured <= applied - config.auto_accept_margin
                    record.decision = "auto" if accepted else "reject"
                    if not accepted:
                        record.note = "实测未改善，自动拒绝"
                else:
                    self._set_state(
                        LoopState.AWAITING_DECISION, f"第 {index} 轮候选待确认"
                    )
                    decision = self._await_decision(record)
                    if decision == "stop":
                        self._rollback(self.summary.applied_phase)
                        return self._finish(
                            LoopState.STOPPED, "候选待确认时停止：当前相位保持"
                        )
                    accepted = decision == "accept"
                    record.decision = "accept" if accepted else "reject"

                if not accepted and config.reject_duplicate_candidates:
                    # 记下"这个相位被拒过"：下一轮再生成同一候选（含容差内近似）
                    # 就不下发。形状不同时 setdefault 保留首见轮号。
                    config.rejected_candidate_hashes.setdefault(digest, int(index))
                    config.rejected_candidate_phases.setdefault(
                        digest, np.asarray(proposal.phase, dtype=np.float32).copy()
                    )

                if accepted:
                    self.summary.applied_phase = proposal.phase
                    self.summary.applied_score = measured
                    if (
                        self.summary.best_score is None
                        or measured < self.summary.best_score
                    ):
                        self.summary.best_score = measured
                        self.summary.best_phase = proposal.phase
                        self.summary.best_frame = np.array(
                            self._last_frame, dtype=np.float64, copy=True
                        )
                        self.summary.best_frame_id = record.frame_id
                        self.summary.best_reference_mean = record.reference_mean
                    since_improvement = 0
                    if config.adapt:
                        # 验证族按**事先声明的规则**划分（每 N 个被接受的轮次留一
                        # 轮），不能事后按结果挑：用训练过的轮次做验证会系统性高估
                        # 适配效果。
                        self._cl_register_sample(record, proposal.phase, index)
                else:
                    if config.register_rejected_samples:
                        # 门禁已通过：被拒的是"没比当前相位更好"，不是"没有可用观测"。
                        # 候选相位与这一帧严格对应，登记后下发仍回滚到已确认相位。
                        self._cl_register_sample(
                            record, proposal.phase, index, rejected=True
                        )
                    # 回滚 = 重新下发最后确认过的相位；候选从未成为"当前相位"。
                    self._rollback(self.summary.applied_phase)
                    since_improvement += 1
                    self.summary.rounds.append(record)
                    self._emit(LoopEvent("round", record), state=LoopState.MEASURING)
                    if since_improvement >= config.max_rounds_without_improvement:
                        return self._finish(
                            LoopState.STOPPED,
                            f"连续 {since_improvement} 轮候选未被接受，已停止",
                        )
                    continue

                self.summary.rounds.append(record)
                self._emit(LoopEvent("round", record), state=LoopState.MEASURING)

            return self._finish(LoopState.STOPPED, "达到最大轮数，当前相位保持")
        except Exception as exc:  # 设备异常必须变成可报告状态
            # 故障时也要尽量把 SLM 留在最后一个已确认相位上；回滚失败只记录。
            # 设备没打开成功时不能下发（否则又是一条 "must be called first"）。
            try:
                if opened and self.summary.applied_phase is not None:
                    self._rollback(self.summary.applied_phase)
            except Exception:  # 收尾回滚是尽力而为
                pass
            return self._finish(LoopState.FAULT, f"运行异常：{exc}")
        finally:
            try:
                self.bench.close()
            except Exception:  # 关闭失败不该掩盖主结论
                pass

    # -- 内部 -------------------------------------------------------------- #

    _last_frame: np.ndarray

    def _cl_apply_bench_exposure(self) -> None:
        """读取 Bench 实际曝光（有限正值才覆盖），作为自动曝光缺省值。"""
        actual = getattr(self.bench, "exposure_ms", None)
        if actual is not None:
            try:
                value = float(actual)
            except (TypeError, ValueError):
                value = float("nan")
            if np.isfinite(value) and value > 0:
                self._exposure_ms = value

    def _cl_auto_expose(
        self, applied_phase: np.ndarray, info: dict[str, Any]
    ) -> tuple[str | None, dict[str, Any]]:
        """预检自动曝光；返回 ``(故障原因 | None, 更新后的 bench 描述)``。"""
        config = self.config
        setter = getattr(self.bench, "set_exposure", None)
        if setter is None:
            return "配置要求自动曝光，但 Bench 未实现 set_exposure", info
        self._set_state(LoopState.PREFLIGHT, "自动曝光")
        probe = auto_expose(
            self.bench,
            applied_phase,
            policy=AutoExposurePolicy(
                target_peak_fraction=float(config.auto_expose_target_fraction),
                saturating_fraction=float(config.thresholds.saturation_fraction),
                min_peak_fraction=float(config.thresholds.min_peak_fraction),
                min_peak_counts=float(config.thresholds.min_peak_counts),
                max_steps=int(config.auto_expose_max_steps),
                band=float(config.auto_expose_band),
            ),
        )
        self._exposure_probe = probe
        self._emit(LoopEvent("exposure", probe.as_dict()))
        if not probe.ok:
            return f"自动曝光未取得可用工作点：{probe.reason}", info
        self._exposure_ms = float(probe.exposure_ms)
        info = dict(info)
        info["exposure_ms"] = self._exposure_ms
        info["auto_expose"] = probe.as_dict()
        self._emit(LoopEvent("bench", info))
        return None, info

    def _cl_seed_baseline(
        self, applied_phase: np.ndarray
    ) -> tuple[str | None, tuple[float, float] | None]:
        """测起点相位并初始化摘要；返回 ``(故障原因 | None, 基线质心)``。"""
        config = self.config
        baseline = self._measure(applied_phase, "r00", 0, None)
        if not baseline.gate.ok:
            baseline.decision = "baseline_fail"
            baseline.note = describe_gate(baseline.gate)
            self._emit(LoopEvent("round", baseline))
            return (
                f"起点相位未取得有效帧，未开始闭环：{describe_gate(baseline.gate)}",
                None,
            )
        previous_centroid = baseline.gate.centroid_xy
        baseline.decision = "baseline"
        self.summary.applied_phase = applied_phase
        self.summary.best_phase = applied_phase
        self.summary.applied_score = baseline.measured_score
        self.summary.best_score = baseline.measured_score
        baseline_frame = np.array(self._last_frame, dtype=np.float64, copy=True)
        if np.all(np.asarray(config.start_phase, dtype=np.float64) == 0.0):
            # 只有全零起点才是「平相位同场基准」；其它起点不得冒充 F0。
            self.summary.flat_frame = np.array(baseline_frame, copy=True)
            self.summary.flat_frame_id = baseline.frame_id
            self._align_reference_origin(baseline_frame)
        self.summary.best_frame = np.array(baseline_frame, copy=True)
        self.summary.best_frame_id = baseline.frame_id
        self.summary.rounds.append(baseline)
        self._emit(LoopEvent("round", baseline), state=LoopState.MEASURING)
        return None, previous_centroid

    def _cl_register_sample(
        self,
        record: RoundRecord,
        phase: np.ndarray,
        index: int,
        *,
        rejected: bool = False,
    ) -> None:
        """登记一轮样本；接受与被拒两路除 label 前缀外口径完全一致。

        验证族按事先声明的每 N 轮验证集；落盘失败只记入 ``record.note``，
        不该毁掉闭环。
        """
        if self.adapter is None:
            return
        config = self.config
        holdout = (
            config.validation_every > 0 and index % int(config.validation_every) == 0
        )
        label = f"{'rejected_round' if rejected else 'round'}_{index:02d}"
        try:
            self.adapter.add_round(
                phase=phase,
                frame=self._last_frame,
                exposure_ms=record.exposure_ms,
                spot_xy=record.gate.centroid_xy or (0.0, 0.0),
                label=label,
                split="validation" if holdout else "train",
                full_scale=record.gate.full_scale,
            )
        except Exception as exc:  # 落盘失败不该毁掉闭环
            record.note = f"{record.note}（样本登记失败：{exc}）".strip()


    def _rollback(self, phase: np.ndarray) -> None:
        """回滚到已确认相位：写相位 + 配帧落盘，两者均标记 ``purpose=rollback``。

        每次 SLM 写入都必须有配帧（硬约束「每次写入须配 CCD 帧并落盘」）；
        回滚也是一次真实写入，所以同样配帧，使审计能按 phase/frame 逐条 1:1
        配对，且用 ``purpose`` 区分 candidate（待评估观测）与 rollback（恢复现场）。
        配帧失败只告警、不抛出：回滚必须完成现场恢复，不能因确认帧失败而中断。
        """
        self.bench.apply_phase(phase, purpose="rollback")
        try:
            captured = self.bench.capture(purpose="rollback")
            self._last_frame = np.asarray(captured.frame)
        except Exception as exc:  # 确认帧失败不该中断回滚本身
            self._emit(LoopEvent("log", f"回滚配帧失败：{exc}"))

    def _align_reference_origin(self, frame: np.ndarray) -> None:
        """仅把已确认平场送入物理模型和适配器，不改变采集门禁。"""
        align = getattr(self.forward, "align_reference_frame", None)
        if callable(align):
            align(frame)
        set_reference = getattr(self.adapter, "set_reference_frame", None)
        if callable(set_reference):
            set_reference(frame)

    def _adapter_forward(self, grid: np.ndarray) -> Any | None:
        if self.adapter is None:
            return None
        return self.adapter.forward(grid)

    def _measure(
        self,
        phase: np.ndarray,
        phase_id: str,
        round_index: int,
        previous_centroid: tuple[float, float] | None,
    ) -> RoundRecord:
        """写相位 → 取新帧 → 门禁 → 实测指标。**永远返回记录**（含失败原因）。

        返回 ``None`` 会让调用方被迫用"没有分数"当分数，正是门禁被绕过的入口；
        所以这里改成"记录 + ``gate.ok``"，由调用方显式处理失败分支。
        """
        self.bench.apply_phase(phase)
        captured = self.bench.capture()
        self._last_frame = captured.frame
        reference_mean = reference_ring_mean(
            captured.frame,
            inner_px=self.config.reference_inner_px,
            outer_px=self.config.reference_outer_px,
            window_radius_px=self.config.reference_window_radius_px,
        )
        gate = check_frame(
            captured.frame,
            full_scale=captured.full_scale,
            exposure_ms=captured.exposure_ms,
            expected_exposure_ms=(
                self._exposure_ms if np.isfinite(self._exposure_ms) else None
            ),
            thresholds=self.config.thresholds,
            previous_centroid=previous_centroid,
            reference_mean=reference_mean,
        )
        record = RoundRecord(
            round_index=int(round_index),
            phase_id=phase_id,
            frame_id=captured.frame_id,
            exposure_ms=captured.exposure_ms,
            gate=gate,
            reference_mean=gate.reference_mean,
        )
        if self._on_frame is not None:
            self._on_frame(captured, record)
        if not gate.ok:
            return record
        try:
            measured = sample_on_grid(captured.frame, self.config.xy)
            fraction = window_fraction(
                captured.frame,
                self.config.xy,
                background_per_pixel=gate.reference_mean
                if gate.reference_mean is not None
                else 0.0,
            )
        except ValueError as exc:
            record.gate = FrameGate(
                ok=False,
                reasons=("grid_out_of_bounds",),
                peak=gate.peak,
                full_scale=gate.full_scale,
                saturation_pixels=gate.saturation_pixels,
                centroid_xy=gate.centroid_xy,
                exposure_ms=gate.exposure_ms,
                reference_mean=gate.reference_mean,
            )
            record.note = str(exc)
            return record
        record.window_fraction = fraction
        frame_bias = measured_frame_bias(captured.frame)
        try:
            entry = compare_to_target(
                measured,
                self.config.target,
                bias=frame_bias,
            )
        except ValueError as exc:
            record.gate = FrameGate(
                ok=False,
                reasons=("nonfinite",),
                peak=gate.peak,
                full_scale=gate.full_scale,
                saturation_pixels=gate.saturation_pixels,
                centroid_xy=gate.centroid_xy,
                exposure_ms=gate.exposure_ms,
                reference_mean=gate.reference_mean,
            )
            record.note = str(exc)
            return record
        entry["frame_bias"] = frame_bias
        entry["model_bias"] = forward_bias(self.forward, self.config.exposure_ms)
        record.metrics = entry
        record.measured_score = score_from_metrics(entry)
        return record

    def _await_boundary(self) -> str:
        """轮次边界：等待暂停解除；返回 ``stop`` 时调用方须收尾。"""
        while not self._pause.is_set():
            if self._stop.is_set():
                return "stop"
            self._pause.wait(timeout=0.05)
        return "stop" if self._stop.is_set() else "run"

    def _await_decision(self, record: RoundRecord) -> str:
        with self._lock:
            if self._decision is not None:
                decision = self._decision
                self._decision = None
                self._decision_ready.clear()
                return decision
        self._emit(LoopEvent("awaiting_decision", record))
        while not self._decision_ready.wait(timeout=0.2):
            # 停止请求在"等待人工确认"期间也要生效，否则操作员按了停止却卡住。
            if self._stop.is_set():
                return "stop"
        with self._lock:
            decision = self._decision or "reject"
            self._decision = None
            self._decision_ready.clear()
        return decision

    def _finish(self, state: LoopState, reason: str) -> LoopSummary:
        self.summary.reason = reason
        self._set_state(state, reason)
        return self.summary
