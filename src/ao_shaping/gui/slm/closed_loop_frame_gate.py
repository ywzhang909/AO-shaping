"""实测闭环与连续整形共用的帧门禁、窗口采样和形状指标。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ao_shaping.tools.slm.phase_speed.core import reference_energy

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
    相同（「实测闭环动态整形」页不回归）。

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
