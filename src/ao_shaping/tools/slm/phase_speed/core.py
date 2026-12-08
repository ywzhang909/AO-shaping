"""相位变化速度计算的**纯算法层** (无设备依赖).

本模块只处理两件事:

1. :func:`far_field_metric` —— 从一帧远场 (Fourier 面) 图像里取 0 级光斑的
   强度指标. 0 级位置用帧内全局 ``argmax`` (仓库固化事实: 2f 光路的光轴
   不在相机几何中心), 也允许调用方传入已标定的 ``zero_center``.
2. :func:`analyze_step` —— 从一条标量指标时间序列里提取响应时间 / 稳定时间.

⚠️ **量纲与物理含义**: 输入序列的采样率是**相机帧率**, 所以这里算出来的
``t_response_ms`` / ``t_settle_ms`` 是 **SLM + CCD 组合系统** 的响应, 不是
孤立的 SLM 上升时间. 相机曝光 + 读出本身就有 1 帧以上的延迟, 因此
``t=0`` 定义为"写入新相位后的第一帧", 真实 SLM 翻转可能早就发生. 该限制
在返回值的 ``notes`` 里明确写出, 调用方必须原样上报.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "PhaseStepResult",
    "analyze_step",
    "combine_ratio_trace",
    "dual_far_field_metric",
    "far_field_metric",
    "first_dwell_index",
    "reference_energy",
]


#: 无阶跃判据: 幅度小于 ``_ZERO_AMPLITUDE_REL * max(1, |before|, |after|)``
#: 时视为"没有可测的跃迁", 避免噪声被当成阶跃.
_ZERO_AMPLITUDE_REL = 1e-6


@dataclass
class PhaseStepResult:
    """一次相位阶跃的时序分析结果.

    Attributes:
        t_response_ms: 首次达到 ``response_fraction`` 处的时间 (ms); 无跃迁为 ``None``.
        t_settle_ms: 从该帧起全部后续采样都落在稳定带内的时间 (ms); 未稳定为 ``None``.
        frames_to_settle: 对应 :attr:`t_settle_ms` 的帧序号 (0 基); 未稳定为 ``None``.
        fps: 计算所用的采样帧率 (帧/秒).
        step_metric_before: 阶跃前基准电平 (前 ``baseline_window`` 帧均值).
        step_metric_after: 阶跃后终值电平 (末 ``settle_window`` 帧均值).
        trace: 原始指标序列 (float), 与采样序号一一对应.
        notes: 方法与限制说明 (含"受相机帧率限制"的免责声明).
        t_settle_dwell_ms: 按"连续 dwell_frames 帧内离群帧不超过 max_outliers"
            判据得到的时间 (ms); 未满足为 ``None``. 与严格的
            :attr:`t_settle_ms` 并列上报, 抗单帧噪声离群点.
        t_settle_slope_ms: 按"连续 slope_stable_windows 个斜率窗口的局部
            变化率不超过 threshold_frac × |幅度|"判据得到的时间 (ms);
            未满足为 ``None``. 对绝对电平慢漂移鲁棒, 是 12bit 重采后的
            主稳定指标.
    """

    t_response_ms: float | None
    t_settle_ms: float | None
    frames_to_settle: int | None
    fps: float
    step_metric_before: float
    step_metric_after: float
    trace: list[float]
    notes: list[str] = field(default_factory=list)
    t_settle_dwell_ms: float | None = None
    t_settle_slope_ms: float | None = None


def far_field_metric(
    frame: np.ndarray,
    *,
    zero_center: tuple[int, int] | None = None,
    subtract_background: bool = True,
    metric: str = "peak",
    window_radius: int = 16,
) -> float:
    """取远场 0 级光斑的强度指标.

    0 级默认由帧内全局 ``argmax`` 定位 (2f 光路中光轴不在帧中心, 严禁用
    几何中心代替). 两种指标:

    * ``metric="peak"`` (默认, 与旧数据/旧测试完全兼容): 返回中心**单像素**
      亮度; ``subtract_background=True`` 时减去全帧中位数作为加性背景估计.
      单像素 argmax 对帧间噪声敏感.
    * ``metric="window_sum"``: 返回中心 ``(2r+1)²`` 窗口内 ``arr - 全帧中位数``
      的**和** (窗口边缘按帧边界裁剪). 空间积分压低逐帧散粒噪声, 适合现场
      已知 0 级中心、需要抗单像素离群帧的场景.

    Args:
        frame: 单帧二维灰度图 (uint8 / uint16 / float 均可).
        zero_center: 可选的 ``(row, col)`` 0 级中心; ``None`` 则自动 argmax.
            越界时钳制到帧内.
        subtract_background: 是否扣除全帧中位数背景 (两种指标均适用).
        metric: ``"peak"`` 或 ``"window_sum"``.
        window_radius: ``window_sum`` 的窗口半径 (像素), 必须 >= 1.

    Returns:
        float: 0 级强度指标 (已扣背景时可能为负, 例如背景比峰值还亮的坏帧).

    Raises:
        ValueError: 帧不是二维/为空, ``metric`` 非法, 或 ``window_sum`` 的
            ``window_radius < 1``.
    """
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise ValueError(f"far_field_metric expects a 2-D frame, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("far_field_metric got an empty frame")
    if metric not in ("peak", "window_sum"):
        raise ValueError(
            f"far_field_metric metric must be 'peak' or 'window_sum', got {metric!r}"
        )

    if zero_center is None:
        cy, cx = (int(v) for v in np.unravel_index(int(np.argmax(arr)), arr.shape))
    else:
        cy, cx = int(zero_center[0]), int(zero_center[1])
        cy = min(max(cy, 0), arr.shape[0] - 1)
        cx = min(max(cx, 0), arr.shape[1] - 1)

    background = float(np.median(arr)) if subtract_background else 0.0

    if metric == "peak":
        return float(arr[cy, cx]) - background

    radius = int(window_radius)
    if radius < 1:
        raise ValueError(f"window_radius must be >= 1, got {window_radius!r}")
    y0 = max(0, cy - radius)
    y1 = min(arr.shape[0], cy + radius + 1)
    x0 = max(0, cx - radius)
    x1 = min(arr.shape[1], cx + radius + 1)
    window = arr[y0:y1, x0:x1]
    return float(np.sum(window.astype(np.float64) - background))


def reference_energy(
    frame: np.ndarray,
    *,
    zero_center: tuple[int, int] | None = None,
    window_radius: int = 16,
    reference_inner_px: int = 0,
    reference_outer_px: int = 0,
    subtract_background: bool = True,
) -> float:
    """0 级信号窗口**外**环形区的平均净亮度 (参考通道).

    参考通道用来探测面板刷新造成的乘性共模闪烁: 同一帧里整体亮度按刷新相位
    滚动, 信号窗口与环形区同乘该因子, 两者相除即消掉共模分量. 返回**均值**
    而非和, 使指标与环形面积无关 (与窗口和的比值只保留相对变化).

    Args:
        frame: 单帧二维灰度图.
        zero_center: 可选 ``(row, col)`` 0 级中心; ``None`` 则自动 argmax.
        window_radius: 信号窗口半径 (像素), 必须 >= 1.
        reference_inner_px: 环形区内半径 (像素); <=0 时取
            ``max(window_radius + 8, window_radius + 1)``.
        reference_outer_px: 环形区外半径 (像素); <=0 表示取到帧边界.
        subtract_background: 是否扣除全帧中位数背景.

    Returns:
        float: 环形区内 ``(arr - 背景)`` 的均值 (可能为负).

    Raises:
        ValueError: 帧不是二维/为空, ``window_radius < 1``, 或环形区为空.
    """
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise ValueError(f"reference_energy expects a 2-D frame, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("reference_energy got an empty frame")
    radius = int(window_radius)
    if radius < 1:
        raise ValueError(f"window_radius must be >= 1, got {window_radius!r}")

    if zero_center is None:
        cy, cx = (int(v) for v in np.unravel_index(int(np.argmax(arr)), arr.shape))
    else:
        cy = min(max(int(zero_center[0]), 0), arr.shape[0] - 1)
        cx = min(max(int(zero_center[1]), 0), arr.shape[1] - 1)

    inner = int(reference_inner_px)
    if inner <= 0:
        inner = max(radius + 8, radius + 1)
    outer = int(reference_outer_px)

    rows = np.arange(arr.shape[0], dtype=np.float64) - cy
    cols = np.arange(arr.shape[1], dtype=np.float64) - cx
    dist2 = rows[:, None] ** 2 + cols[None, :] ** 2
    mask = dist2 >= float(inner) ** 2
    if outer > 0:
        mask &= dist2 <= float(outer) ** 2
    # 排除信号窗口 (方窗, 与 far_field_metric 的裁剪口径一致).
    y0 = max(0, cy - radius)
    y1 = min(arr.shape[0], cy + radius + 1)
    x0 = max(0, cx - radius)
    x1 = min(arr.shape[1], cx + radius + 1)
    mask[y0:y1, x0:x1] = False
    if not np.any(mask):
        raise ValueError(
            "reference_energy annulus is empty; enlarge reference_outer_px "
            "or shrink window_radius"
        )
    background = float(np.median(arr)) if subtract_background else 0.0
    annulus = arr[mask].astype(np.float64) - background
    return float(np.mean(annulus))


def dual_far_field_metric(
    frame: np.ndarray,
    *,
    zero_center: tuple[int, int] | None = None,
    window_radius: int = 16,
    reference_inner_px: int = 0,
    reference_outer_px: int = 0,
    subtract_background: bool = True,
    reference_subtract_background: bool | None = None,
) -> tuple[float, float]:
    """同时返回 ``(信号窗口和, 参考环形区均值)``.

    信号分量复用 :func:`far_field_metric` 的 ``window_sum`` 分支, 保证与旧口径
    逐像素一致; 参考分量见 :func:`reference_energy`.

    ``reference_subtract_background=None`` (默认) 时参考分量沿用
    ``subtract_background``; 显式传 ``False`` 时参考取环形区原始灰度均值.
    12-bit 相机在近背景环上, 逐帧中位数的 1 计数漂移就能让扣背景后的参考翻负
    (2026-12-08 r04: A 态 +0.88, B 态 -0.08), 比值随即失效.
    """
    signal = far_field_metric(
        frame,
        zero_center=zero_center,
        subtract_background=subtract_background,
        metric="window_sum",
        window_radius=window_radius,
    )
    reference = reference_energy(
        frame,
        zero_center=zero_center,
        window_radius=window_radius,
        reference_inner_px=reference_inner_px,
        reference_outer_px=reference_outer_px,
        subtract_background=(
            subtract_background
            if reference_subtract_background is None
            else reference_subtract_background
        ),
    )
    return signal, reference


def combine_ratio_trace(
    signal: Sequence[float], reference: Sequence[float]
) -> list[float]:
    """逐点 ``signal/reference``; 无效参考 (``<=0`` 或非有限) 记 ``nan``.

    调用方必须检查返回值里是否有 ``nan``: 出现即说明参考通道不可用 (例如环形区
    落在饱和/空白区), 此时应回落到信号通道而非把 ``nan`` 转移到 analyze_step.
    """
    if len(signal) != len(reference):
        raise ValueError(
            f"combine_ratio_trace length mismatch: {len(signal)} vs {len(reference)}"
        )
    out: list[float] = []
    for s, r in zip(signal, reference):
        sf, rf = float(s), float(r)
        if not np.isfinite(sf) or not np.isfinite(rf) or rf <= 0.0:
            out.append(float("nan"))
        else:
            out.append(sf / rf)
    return out


def first_dwell_index(
    trace: list[float] | np.ndarray,
    after: float,
    band: float,
    *,
    dwell_frames: int = 10,
    max_outliers: int = 1,
) -> int | None:
    """返回最早一个"驻留窗口"的起始索引 (抗单帧离群点的稳定判据).

    扫描每个**完整**窗口 ``[i, i + dwell_frames)``, 统计带外样本数
    (``|value - after| > band``); 第一个带外样本数 ``<= max_outliers`` 的
    窗口即返回 ``i``. 窗口必须完整落在序列内 (短序列返回 ``None``).

    与 :func:`analyze_step` 的严格稳定判据 (从该帧起**全部**后续样本都在带内)
    并列使用: 偶发单帧离群点会把严格判据推到很晚甚至判为未稳定, 而驻留判据
    允许少量离群帧, 更接近"光学上已经稳定"的物理含义.

    Args:
        trace: 标量指标序列.
        after: 稳定目标电平 (通常是阶跃后终值).
        band: 稳定带半宽 (正数); 带外定义为 ``abs(value - after) > band``.
        dwell_frames: 驻留窗口长度 (帧), 必须 >= 1.
        max_outliers: 单个窗口内允许的带外样本数, 必须 >= 0.

    Returns:
        int | None: 最早满足判据的窗口起始索引; 不存在则 ``None``.

    Raises:
        ValueError: ``dwell_frames < 1`` 或 ``max_outliers < 0``.
    """
    dwell = int(dwell_frames)
    if dwell < 1:
        raise ValueError(f"dwell_frames must be >= 1, got {dwell_frames!r}")
    outliers = int(max_outliers)
    if outliers < 0:
        raise ValueError(f"max_outliers must be >= 0, got {max_outliers!r}")

    values = [float(v) for v in trace]
    n = len(values)
    if n < dwell:
        return None
    target = float(after)
    half_band = abs(float(band))
    for start in range(0, n - dwell + 1):
        window = values[start : start + dwell]
        n_out = sum(1 for value in window if abs(value - target) > half_band)
        if n_out <= outliers:
            return start
    return None


def first_slope_stable_index(
    trace: list[float] | np.ndarray,
    amplitude: float,
    *,
    window: int = 10,
    k: int = 5,
    threshold_frac: float = 0.05,
) -> int | None:
    """返回最早一个"斜率稳定"窗口的起始帧索引 (对绝对电平漂移不敏感).

    该判据**不依赖**终值电平 ``after``, 而是看指标序列的局部变化率:
    对每个位置 ``i``, 定义斜率 ``s_i = (mean(trace[i:i+w]) - mean(trace[i-w:i])) / w``
    (相邻两个长度为 ``w`` 的窗口均值之差除以窗口长, 即局部每帧变化量).
    找最早的连续 ``k`` 个斜率, 全部满足 ``|s_i| <= threshold_frac * |amplitude|``,
    返回该段首个斜率对应"当前窗口"的起始帧索引 ``i - w + ...``.

    与 :func:`first_dwell_index` / 严格判据相比, 此判据只关心信号**是否还在变化**,
    不关心它变化到哪个绝对电平, 因此对逐次采样之间 ``after`` 电平慢漂移鲁棒.
    当信号已停止变化但围绕某一缓慢漂移的电平抖动时, 斜率判据能在漂移电平附近
    正确判定稳定, 而固定 ``after`` 的带宽判据可能因漂移超带而误判未稳定.

    Args:
        trace: 标量指标序列 (相位切换后逐帧).
        amplitude: 阶跃幅度 (``after - before``), 用于归一化斜率阈值.
        window: 斜率估计窗口长度 (帧), 必须 >= 1.
        k: 需要连续满足阈值的斜率个数, 必须 >= 1.
        threshold_frac: 斜率阈值相对 ``|amplitude|`` 的比例, 必须 > 0.

    Returns:
        int | None: 最早满足判据的"当前窗口起始"帧索引; 不存在则 ``None``
        (序列太短或持续漂移从未进入阈值).
    """
    win = int(window)
    kk = int(k)
    frac = float(threshold_frac)
    if win < 1:
        raise ValueError(f"window must be >= 1, got {window!r}")
    if kk < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    if frac <= 0.0:
        raise ValueError(f"threshold_frac must be > 0, got {threshold_frac!r}")

    values = [float(v) for v in trace]
    n = len(values)
    # 需要足够帧: 至少 2*win 帧算一个斜率, 再加 (kk-1) 个后续斜率.
    if n < 2 * win + (kk - 1) * win:
        return None
    thresh = frac * abs(float(amplitude))
    # slopes[i] = 帧索引 i+win 处"当前窗口"的局部斜率 (i 是当前窗口起点).
    slopes: list[float] = []
    for i in range(0, n - win + 1):
        if i < win:
            slopes.append(0.0)  # 无前窗口, 跳过 (占位, 不会被选中)
            continue
        prev = float(np.mean(values[i - win : i]))
        cur = float(np.mean(values[i : i + win]))
        slopes.append((cur - prev) / win)
    # 从 win 起扫描连续 k 个斜率都满足阈值.
    for start in range(win, len(slopes) - kk + 1):
        if all(abs(s) <= thresh for s in slopes[start : start + kk]):
            return start
    return None


def analyze_step(
    metric_trace: list[float] | np.ndarray,
    *,
    fps: float,
    settle_fraction: float = 0.1,
    baseline_window: int = 3,
    settle_window: int = 3,
    response_fraction: float = 0.9,
    dwell_frames: int = 10,
    slope_window: int = 10,
    slope_stable_windows: int = 5,
    slope_threshold_frac: float = 0.05,
) -> PhaseStepResult:
    """从相位阶跃后的标量指标序列提取响应时间与稳定时间.

    基准电平取前 ``baseline_window`` 帧均值, 终值电平取末 ``settle_window``
    帧均值, 跃迁幅度 ``amplitude = after - before``:

    * **响应时间**: 首个满足 ``sign * (m - before) >= response_fraction * |amplitude|``
      的采样序号 ``i``, ``t = 1000 * i / fps`` (升/降沿都支持).
    * **稳定时间**: 首个满足"从它开始**所有**剩余采样都在
      ``|m - after| <= settle_fraction * |amplitude|`` 带内"的序号.
      永远找不到 ⇒ ``None`` (噪声或持续漂移).

    无跃迁 (幅度约等于 0) 时返回两个时间均为 ``None`` 的结果并附 note,
    不抛异常. 采样间隔由 ``fps`` 换算, 必须是正数.

    Args:
        metric_trace: 相位切换**之后**的逐帧指标 (0 基序号 0 = 切换后首帧).
        fps: 采样帧率 (帧/秒), 通常是实测帧间隔的倒数.
        settle_fraction: 稳定带相对跃迁幅度的比例 (默认 10%).
        baseline_window: 基准电平使用的起始帧数.
        settle_window: 终值电平使用的末尾帧数.
        response_fraction: 响应判据相对跃迁幅度的比例 (默认 90%).
        dwell_frames: 驻留稳定判据的窗口长度 (帧, 默认 10); 允许窗口内 1 帧
            带外离群点, 结果写入 :attr:`PhaseStepResult.t_settle_dwell_ms`.
        slope_window: 斜率稳定判据的窗口长度 (帧, 默认 10).
        slope_stable_windows: 需要连续满足斜率阈值的窗口数 (默认 5).
        slope_threshold_frac: 斜率阈值相对 ``|amplitude|`` 的比例 (默认 5%);
            结果写入 :attr:`PhaseStepResult.t_settle_slope_ms`.

    Returns:
        PhaseStepResult: 含响应时间 / 稳定时间 / 帧数 / 方法与限制说明.
    """
    trace = [float(v) for v in metric_trace]
    fps = float(fps)
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps!r}")
    if not 0.0 < settle_fraction < 1.0:
        raise ValueError(f"settle_fraction must be in (0, 1), got {settle_fraction!r}")
    if not 0.0 < response_fraction <= 1.0:
        raise ValueError(f"response_fraction must be in (0, 1], got {response_fraction!r}")

    notes = [
        "t=0 定义为写入新相位后的第一帧; 相机曝光/读出的延迟已包含在结果中.",
        "测得的是 SLM+CCD 组合系统响应, 受相机帧率限制, 不是孤立 SLM 上升时间.",
        (
            f"基准=前 {baseline_window} 帧均值, 终值=末 {settle_window} 帧均值; "
            f"响应阈={response_fraction:.0%}, 稳定带=±{settle_fraction:.0%} 幅度."
        ),
    ]

    n = len(trace)
    if n == 0:
        notes.append("空序列, 无法分析.")
        return PhaseStepResult(None, None, None, fps, 0.0, 0.0, trace, notes)

    bw = max(1, min(int(baseline_window), n))
    sw = max(1, min(int(settle_window), n))
    before = float(np.mean(trace[:bw]))
    after = float(np.mean(trace[-sw:]))
    amplitude = after - before
    scale = max(1.0, abs(before), abs(after))

    if abs(amplitude) <= _ZERO_AMPLITUDE_REL * scale:
        notes.append(
            "未测到可分辨的阶跃 (前后电平差在数值噪声内); "
            "时间与稳定帧数置 None. 若是平场 piston 阶跃属预期现象, 建议改用 blaze 图案."
        )
        return PhaseStepResult(None, None, None, fps, before, after, trace, notes)

    sign = 1.0 if amplitude > 0.0 else -1.0
    target_offset = response_fraction * abs(amplitude)
    response_idx: int | None = None
    for idx, value in enumerate(trace):
        if sign * (value - before) >= target_offset:
            response_idx = idx
            break

    band = settle_fraction * abs(amplitude)
    settle_idx: int | None = None
    for idx in range(n):
        if all(abs(value - after) <= band for value in trace[idx:]):
            settle_idx = idx
            break

    dwell_idx = first_dwell_index(trace, after, band, dwell_frames=dwell_frames)
    slope_idx = first_slope_stable_index(
        trace,
        amplitude,
        window=slope_window,
        k=slope_stable_windows,
        threshold_frac=slope_threshold_frac,
    )

    dt_ms = 1000.0 / fps
    t_response_ms = None if response_idx is None else response_idx * dt_ms
    t_settle_ms = None if settle_idx is None else settle_idx * dt_ms
    t_settle_dwell_ms = None if dwell_idx is None else dwell_idx * dt_ms
    t_settle_slope_ms = None if slope_idx is None else slope_idx * dt_ms
    if settle_idx is None:
        notes.append("序列结束前未进入稳定带, 稳定时间置 None.")
    if dwell_idx is None:
        notes.append("序列中未找到稳定驻留窗口, 驻留稳定时间置 None.")
    if slope_idx is None:
        notes.append("序列中未找到斜率稳定窗口, 斜率稳定时间置 None.")

    return PhaseStepResult(
        t_response_ms=t_response_ms,
        t_settle_ms=t_settle_ms,
        frames_to_settle=settle_idx,
        fps=fps,
        step_metric_before=before,
        step_metric_after=after,
        trace=trace,
        notes=notes,
        t_settle_dwell_ms=t_settle_dwell_ms,
        t_settle_slope_ms=t_settle_slope_ms,
    )
