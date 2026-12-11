"""Camera-frame analysis primitives (leaf ``utils/image`` layer).

Sunk out of :mod:`ao_shaping.tools.kernels.bench_kernels` (R-48, #64) so the
frame maths lives in the leaf layer that ``tools/``, ``optimizer/`` and ``runners/``
may all import from, instead of the other way round. ``bench_kernels`` re-exports
every public name here, so existing callers are unaffected.

This module is **pure numpy/scipy**: it takes already-materialised 2D frames and
returns arrays or scalars. It constructs no devices and knows nothing about the
SLM/DM/WFS hardware layers. ``despike_frame`` and ``prepare_frame`` are imported
from :mod:`~ao_shaping.utils.image.beam_metrics` (the single source for those two);
``spot_fwhm`` was previously the private ``model_in_loop_shaping._spot_fwhm``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ao_shaping.utils.image.beam_metrics import (
    despike_frame,
    prepare_frame,
    zero_order_center,
)
from ao_shaping.utils.image.zero_order import zero_order_center_by_method


@dataclass
class SpotMeasurement:
    """One frame's spot characterisation, in camera pixels."""

    peak: float
    fwhm_px: float
    centroid_x: float
    centroid_y: float
    hollowness: float

    def as_row(self) -> str:
        """One-line summary for a log line."""
        return (
            f"peak={self.peak:.0f} fwhm={self.fwhm_px:.1f}px "
            f"hollow={self.hollowness:.2f} c=({self.centroid_x:.1f},{self.centroid_y:.1f})"
        )


def _as_2d_float(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"frame must be 2D, got shape {arr.shape}")
    return arr


def finite_clip(frame: np.ndarray) -> np.ndarray:
    """Mask non-finite pixels to 0 and clip negatives, keeping the pedestal.

    Mirrors the preparation used by
    :func:`~ao_shaping.optimizer.wfless.slm_square_shaping.square_peak_to_background_ratio`.
    Correct for peak/background-style ratios, where subtracting the median would
    destroy the very pedestal that gives the denominator meaning.

    Args:
        frame: 2D camera frame.

    Returns:
        New float64 array, non-negative, same shape.
    """
    arr = _as_2d_float(frame)
    return np.clip(np.where(np.isfinite(arr), arr, 0.0), 0.0, None)


def finite_median_subtract(frame: np.ndarray) -> np.ndarray:
    """Mask non-finite pixels, subtract the median, then clip at 0.

    Float64-coercing wrapper around the canonical
    :func:`~ao_shaping.utils.image.beam_metrics.prepare_frame`.
    Required before any ratio whose denominator is a whole-frame
    statistic: symmetric read noise leaves ~half of a raw frame
    negative, which pushes such a ratio above 1 and makes an
    optimizer chase noise.

    The order matters. Clipping first would rectify the noise
    distribution and invent a DC pedestal proportional to the
    pixel count.

    Args:
        frame: 2D camera frame.

    Returns:
        New float64 array, non-negative, same shape.
    """
    return prepare_frame(_as_2d_float(frame))


def smooth_frame(img: np.ndarray, k: int = 5) -> np.ndarray:
    """Box blur ``img`` with a ``k x k`` kernel.

    Fact 1 in the module docstring: without this, ``argmax`` on a dim speckle
    frame locks onto single-pixel noise.
    """
    frame = np.asarray(img, dtype=np.float64)
    k = int(k)
    if k < 2:
        return frame
    pad = k // 2
    p = np.pad(frame, pad, mode="edge")
    out = np.zeros_like(frame)
    for dy in range(k):
        for dx in range(k):
            out += p[dy : dy + frame.shape[0], dx : dx + frame.shape[1]]
    return out / float(k * k)


def spot_fwhm(image: np.ndarray) -> float:
    """Spot full-width-at-half-maximum in pixels, averaged over two axes.

    FWHM rather than a second moment on purpose. A speckle pattern has heavy
    tails, and the second moment weights them by ``r**2``, so it is dominated by
    a few far-out pixels: on a 2048-px model grid it read ~70x the value the
    same spot has on a 160-px camera crop, which made the two sides
    incomparable. FWHM is local and bounded, so it measures the same width on
    any grid that contains the half-maximum region.

    Args:
        image: 2D intensity frame.

    Returns:
        The mean horizontal/vertical FWHM in pixels, or ``nan`` for a
        degenerate frame.
    """
    frame = np.asarray(image, dtype=np.float64)
    peak_index = np.unravel_index(int(np.argmax(frame)), frame.shape)
    peak = float(frame[peak_index])
    if not np.isfinite(peak) or peak <= 0.0:
        return float("nan")
    cy, cx = int(peak_index[0]), int(peak_index[1])
    widths = []
    for line in (frame[cy, :], frame[:, cx]):
        half = peak / 2.0
        idx = np.flatnonzero(line >= half)
        if idx.size < 2:
            continue
        lo, hi = int(idx[0]), int(idx[-1])
        # Linear interpolation at the two half-maximum crossings.
        left = lo
        if lo > 0:
            y0, y1 = line[lo - 1], line[lo]
            left = lo - 1 + (half - y0) / (y1 - y0) if y1 != y0 else float(lo)
        right = hi
        if hi < line.size - 1:
            y0, y1 = line[hi], line[hi + 1]
            right = hi + (y0 - half) / (y0 - y1) if y0 != y1 else float(hi)
        widths.append(abs(right - left))
    if not widths:
        return float("nan")
    return float(np.mean(widths))


def estimate_shift(
    reference: np.ndarray, moving: np.ndarray, max_shift: int | None = None
) -> tuple[float, float, float]:
    """Sub-pixel pattern shift of ``moving`` relative to ``reference``.

    Returns ``(dy, dx, peak)``: the shift in pixels and the height of the
    correlation peak (1.0 = a perfect match).

    Why not the centroid
    --------------------
    A tilt large enough to give a good signal also deforms the spot: measured on
    this bench at +/-1.5 rad the single lobe split, ``hollowness`` fell to 0.65,
    and individual centroid readings jumped +/-8 px between repeats of the *same*
    phase. The ABBA mean only partly cancelled that, and the fitted tilt slope
    came out 1.72 cam px/rad against 3.3-3.6 from the smaller, still-single-lobed
    range -- a 2x error in the one number the whole calibration depends on.

    Phase correlation sidesteps the shape change entirely: it cross-correlates
    the two patterns, so a spot that widens or splits still peaks at the same
    displacement. It is also sub-pixel, which the centroid is not.
    """
    a = smooth_frame(despike_frame(np.asarray(reference, np.float64), 3), 3)
    b = smooth_frame(despike_frame(np.asarray(moving, np.float64), 3), 3)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a = a - a.mean()
    b = b - b.mean()
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    cross = fb * np.conj(fa)
    magnitude = np.abs(cross)
    cross = np.divide(cross, magnitude, out=np.zeros_like(cross), where=magnitude > 0)
    corr = np.fft.ifft2(cross).real
    peak_idx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak_val = float(corr[peak_idx])
    # Wrap so the shift is reported relative to the correlation origin.
    dy = int(peak_idx[0])
    dx = int(peak_idx[1])
    if dy > corr.shape[0] // 2:
        dy -= corr.shape[0]
    if dx > corr.shape[1] // 2:
        dx -= corr.shape[1]
    if max_shift is not None and (abs(dy) > max_shift or abs(dx) > max_shift):
        return float("nan"), float("nan"), peak_val

    # Parabolic sub-pixel refinement on the correlation peak:
    # offset = 0.5 * (y[-1] - y[+1]) / (y[-1] - 2*y[0] + y[+1]),
    # taken along each axis with the other index held at the peak.
    def _refine(corr: np.ndarray, iy: int, ix: int) -> tuple[float, float]:
        def along(axis: int) -> float:
            n = corr.shape[axis]
            base = iy if axis == 0 else ix

            def at(k: int) -> float:
                r, c = (k % n, ix) if axis == 0 else (iy, k % n)
                return float(corr[r, c])

            y_m, y_0, y_p = at(base - 1), at(base), at(base + 1)
            denom = y_m - 2.0 * y_0 + y_p
            if denom == 0.0:
                return 0.0
            return float(np.clip(0.5 * (y_m - y_p) / denom, -1.0, 1.0))

        return along(0), along(1)

    fy, fx = _refine(corr, dy, dx)
    return float(dy + fy), float(dx + fx), peak_val


def measure_spot(frame: np.ndarray, box: int = 40) -> SpotMeasurement:
    """Peak, FWHM, centroid and hollowness of the spot in one CCD frame.

    The frame is despiked (median) and then blurred (box) before the spot is
    located -- see :func:`despike_frame` and :func:`smooth_frame` for why both are
    needed. ``hollowness`` is the intensity at the centroid divided by the peak:
    ~1 for a single lobe, well below 1 once the focal plane breaks into rings.
    Width cannot make that distinction -- a -4 rad ring measured *narrower* than
    the -2.5 rad lobe on this bench -- so any width threshold picks the wrong
    points.

    The centroid is the shared :func:`zero_order_center_by_method` primitive with
    the default ``ellipse`` method (half-max connected component's second-moment
    center), replacing the old :func:`windowed_centroid` which locked onto the
    0th order / speckle and biased the measured shift (0-order lock; see the
    2026-12-11 blaze prevalidation cross-axis finding). ``box`` is retained for
    API stability but no longer selects the centroid window.
    """
    img = np.asarray(frame, dtype=np.float64)
    sm = smooth_frame(despike_frame(img, 3), 5)
    fwhm = float(spot_fwhm(sm))
    peak = float(img.max())
    mx, my = zero_order_center_by_method(sm, method="ellipse")
    mx, my = float(mx), float(my)
    iy = min(max(int(round(my)), 0), sm.shape[0] - 1)
    ix = min(max(int(round(mx)), 0), sm.shape[1] - 1)
    hollow = float(sm[iy, ix] / peak) if peak > 0 else 0.0
    return SpotMeasurement(peak, fwhm, mx, my, hollow)


# ---------------------------------------------------------------------------
# 光路受阻判定 (blocked path)
# ---------------------------------------------------------------------------
#
# 为什么需要它
# ------------
# 光路被挡住 (光束没进 2f 透镜、透镜没对准、CCD 窗口被挡) 时, 画面里**没有任何
# 局域结构**: 峰值停在读出噪声本底上, 剩下的全是噪声。此时任何「找光斑」的流程
# 看到的都是**同一个**东西 —— 一张没有光斑的图。焦面探测会报「找不到焦面」,
# 离焦探针会把 30 行纯噪声当成测量结果记下来, 两者都**看不出**光路已经断了。
#
# 所以判据不能是「亮不亮」: 严重离焦时传感器上的**总光量**甚至比正常状态还高
# (光被摊开了), 而真正决定「有没有光斑」的是**结构** —— 亮区是否集中成一小块。
#
# 三个判据合起来才是「局域光斑」:
#
# 1. **够亮**: 背景之上的峰值高于读出噪声本底 (:data:`DEFAULT_MIN_PEAK`);
# 2. **够集中**: 半高区的填充率不低于 :data:`MIN_BRIGHT_FILL` (噪点是散开的,
#    光斑是一整块) 且它的包围盒最长边不超过画幅短边的
#    :data:`MAX_BRIGHT_SPAN_FRACTION`;
# 3. **够窄**: FWHM 不超过画幅短边的 ``max_fwhm_fraction``。
#
# 「峰值低 **且** 没有局域结构」= 光路受阻; 「峰值够但没有局域结构」= 光到了
# 但没聚焦 (另一种故障); 其余 = 可用。

#: 背景之上的峰值低于这个数 (counts) 就当成「在读出噪声本底上」。
#:
#: 取 8.0 的依据: 2026-10-20 正常实验系统的实测峰值是 42 counts, 而 2026-10-21
#: 光路受阻时每个标定点都停在 1-2 counts —— 8 落在两者之间, 两侧都留了余量。
DEFAULT_MIN_PEAK = 8.0

#: FWHM 超过画幅短边的这个比例就算「太宽, 没法评分了」。
#:
#: 2026-10-20 正常实验系统实测 FWHM 12.9 px @ 250x250 ROI (占画幅 5%), 所以
#: 0.5 有 10 倍余量; 而「光到了但没聚焦」的光斑弥散到画幅的一半以上。
DEFAULT_MAX_FWHM_FRACTION = 0.5

#: 半高区的**填充率**下限: 亮区必须是一块, 而不是散落在画幅里的噪点。
#:
#: 高斯光斑是 π/4 ≈ 0.785, 矩形斑 ≈ 1.0, 而纯读出噪声只有 ~0.01。
MIN_BRIGHT_FILL = 0.25

#: 半高区包围盒**最长边**占画幅短边的比例上限: 亮区必须**小**。
#:
#: 整幅渐变 (ramp) 的半高区横跨整幅画面 (占比 1.0), 所以渐变被判成「有光但没有
#: 局域光斑」, 而不是「光路受阻」—— 这一条把两种故障分开。
MAX_BRIGHT_SPAN_FRACTION = 0.5

#: 背景水平用**低分位** (而不是中位数) 估计。
#:
#: 中位数在「光铺满整幅画面」时会落在信号本身的中段: 一个峰值 20 counts、弥散到
#: 整幅的离焦光斑, 它的中位数是 ~12 counts, 于是「背景之上的余量」只剩 8 counts,
#: 被误判成「在读出噪声本底上」—— 也就是把「光到了但没聚焦」说成「光路断了」。
#: 低分位取的是**画幅里的暗部**, 那个才是本底。
BACKGROUND_PERCENTILE = 10.0

#: 峰值必须比本底高出这个倍数的**噪声**才算「有光」。
#:
#: 绝对阈值 (8 counts) 只在本实验系统这台相机上成立 (读出噪声 σ≈0.29 counts);
#: 换一台噪声大的相机, 噪声本身的峰值就能顶穿绝对阈值, 于是「光路受阻」永远
#: 判不出来。噪声用**高频余量**估计 (帧减去 3x3 盒式模糊), 所以一张平滑的
#: 离焦光斑不会被误当成噪声。
NOISE_PROMINENCE_FACTOR = 6.0

#: 探测器满量程 (counts)。本仓库的消费者都按 0-255 的探测器量纲汇报。
DETECTOR_FULL_SCALE = 255.0

#: 噪声倍数给出的「有光」下限**封顶**在满量程的这个比例上。
#:
#: 没有封顶的话, 一张又亮又花的帧 (杂散光很强、高频内容也很强) 的噪声估计会
#: 很大, 于是它的峰值被判成「还在噪声本底上」—— 而它其实**亮得很**, 只是没有
#: 局域光斑。封顶之后那种帧落到「光到了但没聚焦」那一档, 而不是「光路受阻」。
MAX_NOISE_FLOOR_FRACTION = 0.1

#: 光路受阻时给操作者的检查清单: 光束到相机之间的**三段**光路。
BLOCKED_PATH_CHECKLIST = "光束→SLM 面板 → 2f 透镜 → CCD 三段光路"

#: 光路受阻时给操作者的**一句话** (含上面的检查清单)。
BLOCKED_PATH_REASON = f"光束没有到达相机：检查 {BLOCKED_PATH_CHECKLIST}"


@dataclass(frozen=True)
class SpotUsability:
    """一帧里「有没有可评分的局域光斑」的判定结果。

    ``blocked`` 与 ``usable`` 是**两个不同**的结论:

    * ``blocked`` —— 画面里没有光, 光路断了 (见 :data:`BLOCKED_PATH_REASON`);
    * ``usable=False`` 且 ``blocked=False`` —— 光**到了**但没有聚焦 / 太宽,
      这是另一种故障, 换焦面标定就能救;
    * ``usable=True`` —— 有一块可评分的局域光斑。
    """

    usable: bool
    blocked: bool
    peak: float
    fwhm_px: float
    frame_px: int
    reason: str
    #: 帧的背景水平 (低分位)。相机本底会抬高原始峰值, 判「够不够亮」时必须
    #: 拿**背景之上**的余量去比, 否则一个带本底的帧永远「够亮」。
    background: float = 0.0
    #: 背景之上的峰值 (counts) —— 判「够不够亮」用的就是这个。
    excess: float = 0.0
    #: 帧的**噪声**估计 (counts): 高频余量的标准差。
    noise: float = 0.0
    #: 半高区的填充率 (亮像素数 / 包围盒面积)。
    fill: float = 0.0
    #: 半高区包围盒最长边占画幅短边的比例。
    span_fraction: float = 0.0
    #: 光斑空心度 (强度/峰值比)。~1 = 单瓣, 明显小于 1 = 焦面散成环。
    hollowness: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """JSON 化的形式 (写进证据文件 / run_config)。"""
        return {
            "usable": self.usable,
            "blocked": self.blocked,
            "peak": self.peak,
            "excess": self.excess,
            "noise": self.noise,
            "fwhm_px": self.fwhm_px,
            "frame_px": self.frame_px,
            "fill": self.fill,
            "span_fraction": self.span_fraction,
            "hollowness": self.hollowness,
            "reason": self.reason,
        }


def _bright_region_shape(centered: np.ndarray, excess: float) -> tuple[float, float]:
    """半高区的 ``(填充率, 最长边占比)``。

    「半高区」= 背景之上、高于半个余量的像素。纯噪声时这些像素是**散点**
    (填充率 ~0.01, 包围盒几乎铺满画幅); 真实光斑时它们是一**块**
    (填充率 ~0.78, 包围盒很小)。

    Args:
        centered: 减掉背景之后的帧。
        excess: 背景之上的峰值 (counts)。

    Returns:
        ``(fill, span_fraction)``: 填充率与包围盒最长边占画幅短边的比例。
        帧里根本没有亮区时返回 ``(0.0, 1.0)`` (即「没有局域结构」)。
    """
    height, width = centered.shape
    short_side = float(min(height, width))
    if not np.isfinite(excess) or excess <= 0.0:
        return 0.0, 1.0
    mask = centered > 0.5 * excess
    count = int(mask.sum())
    if count == 0:
        return 0.0, 1.0
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    row_span = int(rows[-1] - rows[0] + 1)
    col_span = int(cols[-1] - cols[0] + 1)
    bbox_area = float(row_span * col_span)
    fill = count / bbox_area if bbox_area > 0 else 0.0
    span = max(row_span, col_span) / short_side if short_side > 0 else 1.0
    return float(fill), float(span)


def assess_spot(
    frame: np.ndarray,
    *,
    min_peak: float = DEFAULT_MIN_PEAK,
    max_fwhm_fraction: float = DEFAULT_MAX_FWHM_FRACTION,
) -> SpotUsability:
    """判断一帧里有没有**可评分的局域光斑**, 以及光路是不是被挡住了。

    为什么必须有它
    --------------
    光路受阻时画面里**没有任何局域结构**, 而「找不到光斑」的流程看到的正是
    同一张图: 焦面探测报「找不到焦面」, 离焦探针把纯噪声记成 30 行测量结果。
    两种表现都不告诉操作者「光路断了」, 于是人只能去翻帧才发现。

    判据
    ----
    * 背景 (中位数) 之上的峰值 **≤ ``min_peak``** ⇒ 画面停在读出噪声本底上;
    * 「局域结构」= 半高区**集中成一块** (填充率 ≥ :data:`MIN_BRIGHT_FILL`)、
      **足够小** (最长边 ≤ :data:`MAX_BRIGHT_SPAN_FRACTION` × 画幅短边) 且
      **足够窄** (FWHM ≤ ``max_fwhm_fraction`` × 画幅短边)。

    于是:

    * 峰值低 **且** 没有局域结构 ⇒ ``blocked`` (光路断了, 见
      :data:`BLOCKED_PATH_REASON`);
    * 峰值够 **但** 没有局域结构 ⇒ ``usable=False`` 而 ``blocked=False``
      (光到了但没聚焦 —— 另一种故障);
    * 其余 ⇒ ``usable=True``。

    Args:
        frame: 2D 相机画面 (原始帧或已减背景的帧都可以)。
        min_peak: 背景之上的峰值下限 (counts)。
        max_fwhm_fraction: FWHM 占画幅短边的比例上限。

    Returns:
        :class:`SpotUsability`。
    """
    arr = _as_2d_float(frame)
    height, width = arr.shape
    frame_px = int(min(height, width))
    # 相机本底会把原始峰值整体抬高; 判「够不够亮」必须看**背景之上**的余量。
    # 背景取**低分位**而不是中位数: 光铺满整幅画面时中位数落在信号里 (见
    # :data:`BACKGROUND_PERCENTILE` 的说明)。
    background = float(np.percentile(arr, BACKGROUND_PERCENTILE))
    centered = arr - background
    measurement = measure_spot(centered)
    excess = float(measurement.peak)
    peak = float(arr.max())
    fwhm = float(measurement.fwhm_px)
    fill, span = _bright_region_shape(centered, excess)
    # 噪声 = 高频余量 (帧减去 3x3 盒式模糊) 的标准差。平滑的离焦光斑在这一项上
    # 几乎是 0, 所以它不会被误当成「噪声里的一个峰」。
    noise = float((arr - smooth_frame(arr, 3)).std())

    dim = excess <= max(
        float(min_peak),
        min(
            NOISE_PROMINENCE_FACTOR * noise,
            MAX_NOISE_FLOOR_FRACTION * DETECTOR_FULL_SCALE,
        ),
    )
    broad = (not np.isfinite(fwhm)) or fwhm > float(max_fwhm_fraction) * frame_px
    localised = (
        fill >= MIN_BRIGHT_FILL
        and span <= MAX_BRIGHT_SPAN_FRACTION
        and not broad
    )
    blocked = bool(dim and not localised)

    if blocked:
        reason = BLOCKED_PATH_REASON
    elif not localised:
        reason = (
            "光路有光但没有可评分的局域光斑（光斑过大或弥散）: "
            "先用焦面探测标定瞳面菲涅尔焦距"
        )
    elif dim:
        reason = "光斑偏暗但结构完整: 画面里有局域光斑, 多半是曝光不足"
    else:
        reason = "光斑可用"

    return SpotUsability(
        usable=bool(localised),
        blocked=blocked,
        peak=peak,
        fwhm_px=fwhm,
        frame_px=frame_px,
        reason=reason,
        background=background,
        excess=excess,
        noise=noise,
        fill=fill,
        span_fraction=span,
        hollowness=float(measurement.hollowness),
    )


def core_fraction(
    frame: np.ndarray, cx: float, cy: float, radius: float = 40.0
) -> float:
    """Fraction of frame energy within ``radius`` px of ``(cx, cy)``.

    Monotone in how much of the pupil is scattered: under a flat phase the beam
    focuses there, so this is near its maximum. Note that *total* frame energy
    carries no size information at all (it is conserved -- measured 0.999-1.005
    across aperture radii from 100 to 850 px), and the energy in a box around the
    0-order is not monotone either (a disc both scatters light out of the box and
    redistributes light into it).
    """
    img = np.asarray(frame, dtype=np.float64)
    tot = float(img.sum())
    if tot <= 0:
        return 0.0
    iy, ix = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    m = (iy - cy) ** 2 + (ix - cx) ** 2 <= float(radius) ** 2
    return float(img[m].sum() / tot)


def crop_around_zero_order(frame: np.ndarray, size: int = 512) -> np.ndarray:
    """Crop a fixed-size window centred on the frame's global argmax.

    The optical axis is the frame's brightest point, never the geometric centre:
    on this bench the 0-order sits ~620 px off-centre in x. A geometry solve
    compares the model's *central* far-field window against the stored frame, so
    an uncropped frame would be compared against a misaligned window and the
    speckle correlation would collapse.

    Args:
        frame: 2D far-field frame.
        size: Window side in pixels, clamped to the frame and zero-padded up.

    Returns:
        The cropped ``(size, size)`` window.
    """
    data = np.asarray(frame, dtype=np.float64)
    side = int(min(max(size, 1), data.shape[0], data.shape[1]))
    cy, cx = np.unravel_index(int(np.argmax(data)), data.shape)
    y0, x0 = int(cy) - side // 2, int(cx) - side // 2
    out = np.zeros((side, side), dtype=np.float64)
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y0 + side, data.shape[0]), min(x0 + side, data.shape[1])
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = data[sy0:sy1, sx0:sx1]
    return out


def crop_roi(frame: np.ndarray, center: tuple[int, int], half: int) -> np.ndarray:
    """Crop a ``2*half`` square about ``center``, zero-padding off-frame.

    The spot is frequently not at the frame centre on this bench (measured
    0-order near (674, 1026) on a 1944x2592 frame), so ROI maths must always be
    driven by a measured centre rather than ``shape // 2``.

    Args:
        frame: 2D camera frame.
        center: ROI centre as ``(x, y)`` in pixels.
        half: Half-width; the result is ``2*half`` wide.

    Returns:
        ``(2*half, 2*half)`` float array, zero where the request fell outside.
    """
    arr = _as_2d_float(frame)
    half = int(half)
    if half <= 0:
        raise ValueError(f"half must be positive, got {half!r}")
    h, w = arr.shape
    cx, cy = int(center[0]), int(center[1])
    out = np.zeros((2 * half, 2 * half), dtype=np.float64)
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, w), min(y1, h)
    if sx1 <= sx0 or sy1 <= sy0:
        return out
    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return out


#: ``target_side == 0``（「最大边长」）时，目标方斑与帧边之间的**留白**（相机 px）。
#: 从 0 级中心到最近帧边的距离里扣掉它，保证目标框不压在帧边与读出噪声上。
#: 起始值 10 px；换相机 / 换光路后按实测调整。
TARGET_EDGE_MARGIN_PX = 10


def max_target_side_at_zero_order(
    frame: np.ndarray,
    center: tuple[float, float] | None = None,
    *,
    margin_px: int = TARGET_EDGE_MARGIN_PX,
    min_side: int = 1,
) -> int:
    """``target_side == 0`` 的语义：**最大边长**（以 0 级为心，不碰帧边）。

    0 级中心到**最近帧边**的距离就是可用最大半径（px）；扣掉 ``margin_px``
    的留白后，边长 = 2 x 剩余半径。于是目标方斑必然整个落在帧内 ——
    「目标边长 > 读出窗口边长」在 ``0`` 的语义下结构上不可能发生。

    0 级中心与 :func:`crop_around_zero_order` 取同一口径：**帧的最亮点**（光轴），
    绝不是几何中心 —— 本实验系统的 0 级实测偏离画面中心约 620 px。

    Args:
        frame: 2D 帧（相机画面或仿真远场）。
        center: 0 级中心 ``(x, y)``；``None`` 时用规范的
            :func:`~ao_shaping.utils.image.beam_metrics.zero_order_center` 探测。
        margin_px: 边缘留白（px）。
        min_side: 返回值的下界（帧小到放不下留白时也要给一个可用边长）。

    Returns:
        边长（px），``>= min_side``。
    """
    data = _as_2d_float(frame)
    if center is None:
        x, y = zero_order_center(prepare_frame(data))
        cx, cy = int(round(float(x))), int(round(float(y)))
    else:
        cx, cy = int(round(float(center[0]))), int(round(float(center[1])))
    height, width = int(data.shape[0]), int(data.shape[1])
    # 到四条边的最小距离 = 最大可用半径；再扣掉留白。
    radius = min(cx, cy, width - 1 - cx, height - 1 - cy) - int(margin_px)
    return max(int(min_side), 2 * int(radius))


def roi_l2(a: np.ndarray, b: np.ndarray) -> float:
    """L2 distance between two same-shape frames or crops.

    Used as the drift observable: on a stable bench two consecutive flat reads
    differ only by noise, whereas an unsettled panel or a drifting laser gives
    a much larger value. Peak intensity is *not* a reliable observable here
    (it is not reproducible run to run); a region sum or norm is.
    """
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    return float(np.linalg.norm(x - y))


def flat_to_flat_floor(
    frames: Sequence[np.ndarray],
) -> tuple[float, list[float]]:
    """Drift floor from consecutive flat reads.

    Args:
        frames: At least two consecutive flat-field frames.

    Returns:
        ``(median, series)`` where ``series`` holds every consecutive
        ``roi_l2`` difference.

    Raises:
        ValueError: If fewer than two frames are given.
    """
    if len(frames) < 2:
        raise ValueError("need at least two frames to estimate a drift floor")
    series = [roi_l2(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    return float(np.median(series)), series
