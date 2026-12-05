"""质心算法离线仿真：仿真相机光斑合成 + 多种质心算法 + 后端交叉。

线 A 交付核心模块：在**全离线**条件下评估不同质心算法在仿真相机帧上的
速度与精度，为 CCD 探测速率扫描与自动整定提供算法选型依据。

物理假设（全部在报告中写明，不得用解析公式反推实测值）:

- **光斑模型**：二维高斯，峰值强度 ``peak``、半径 ``sigma_px``，中心
  ``(cx, cy)`` 为质心真值；强度 ``peak * exp(-r^2 / (2 sigma^2))``。
- **噪声**：加性高斯白噪声，标准差 ``noise_std``（0..255 标度）。
- **暗场残差**：加性偏置 ``dark_bias``（模拟暗场扣除不彻底后的残差）。
- **输出位深**：帧为 ``uint8``（与 :class:`camera.SimulatedCamera` 一致，
  内部 ``np.clip(..., 0, 255).astype(np.uint8)``）。

质心算法（五种）:

1. ``full_frame`` —— 全帧强度加权质心（无暗场、无阈值）。
2. ``roi`` —— ROI 限定加权质心（仅统计窗口内像素）。
3. ``threshold`` —— 暗场扣除 + 阈值后加权质心（**生产算法**，经
   :func:`processing.process_frame` 走 ``_backends`` 三后端）。
4. ``moment`` —— 阈值后二值矩法质心（连通域一阶矩，权重为 0/1）。
5. ``downsample`` —— 先块平均降采样再加权质心，坐标映射回原尺度。

后端交叉::

- 所有算法均有 **NumPy 参考实现**。
- ``threshold`` 走 :func:`processing.process_frame`，经
  :func:`_backends.set_backend` 获得 NumPy / Numba / Cython 三后端交叉。
- ``full_frame`` / ``roi`` / ``moment`` / ``downsample`` 提供 **Numba**
  jit 快路径；无对应 Cython 核时回退 NumPy 参考实现（报告中如实标注）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger

from ao_shaping.tools.dual_spot_fsm import processing
from ao_shaping.tools.dual_spot_fsm._backends import available_backends

#: 支持的质心算法名（有序，报告表按此顺序）。
ALGORITHMS: tuple[str, ...] = (
    "full_frame",
    "roi",
    "threshold",
    "moment",
    "downsample",
)

#: 算法中文名（报告展示用）。
ALGORITHM_LABELS: dict[str, str] = {
    "full_frame": "全帧强度加权质心",
    "roi": "ROI 限定加权质心",
    "threshold": "阈值后加权质心（生产）",
    "moment": "阈值后二值矩法质心",
    "downsample": "块平均降采样质心",
}

#: 算法→是否有 Numba 快路径。
_HAS_NUMBA: dict[str, bool] = {
    "full_frame": True,
    "roi": True,
    "threshold": True,  # 经 _backends 的 numba 核
    "moment": True,
    "downsample": True,
}


# ---------------------------------------------------------------------------
# 光斑合成
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpotSpec:
    """单个高斯光斑参数。

    Args:
        cx: 光斑中心 x（质心真值，px）。
        cy: 光斑中心 y（质心真值，px）。
        sigma_px: 高斯半径 σ（px）。
        peak: 峰值强度（0..255 标度）。
    """

    cx: float
    cy: float
    sigma_px: float
    peak: float


def synthesize_frame(
    width: int,
    height: int,
    spots: list[SpotSpec],
    *,
    noise_std: float = 0.0,
    dark_bias: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """合成含多个高斯光斑的 ``uint8`` 仿真帧。

    物理过程（报告中如实描述）: 各光斑强度叠加 → 加性高斯白噪声 →
    加性暗场偏置 → 裁剪到 ``0..255`` 并转 ``uint8``。

    Args:
        width: 帧宽（px）。
        height: 帧高（px）。
        spots: 光斑列表（非空）。
        noise_std: 高斯噪声标准差（0 表示无噪声）。
        dark_bias: 暗场残差偏置（0 表示无）。
        seed: 随机种子（``None`` 不固定）。

    Returns:
        ``uint8`` 形状 ``(height, width)`` 的仿真帧。

    Raises:
        ValueError: ``spots`` 为空或 ``width``/``height`` 非正。
    """
    if not spots:
        raise ValueError("spots 不能为空")
    if width <= 0 or height <= 0:
        raise ValueError(f"非法尺寸 {width}x{height}")

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)

    image = np.zeros((height, width), dtype=np.float64)
    for spot in spots:
        sigma = max(float(spot.sigma_px), 1e-6)
        g = float(spot.peak) * np.exp(
            -(((xx - float(spot.cx)) ** 2 + (yy - float(spot.cy)) ** 2) / (2.0 * sigma**2))
        )
        image += g

    if noise_std > 0.0:
        image = image + rng.normal(0.0, float(noise_std), image.shape)
    if dark_bias != 0.0:
        image = image + float(dark_bias)

    frame = np.clip(image, 0.0, 255.0).astype(np.uint8)
    logger.debug(
        "synthesize_frame: {}x{} spots={} noise_std={} dark_bias={} seed={} -> uint8",
        width,
        height,
        len(spots),
        noise_std,
        dark_bias,
        seed,
    )
    return frame


def spot_centroid(spots: list[SpotSpec]) -> tuple[float, float]:
    """多个光斑叠加后的**强度加权**质心真值（px）。

    对叠加高斯场求强度加权质心（解析，仅用于无噪声参考对照）:

    Args:
        spots: 光斑列表。

    Returns:
        强度加权质心 ``(cx, cy)``。
    """
    if not spots:
        raise ValueError("spots 不能为空")
    total_peak = sum(float(s.peak) for s in spots)
    if total_peak <= 0.0:
        raise ValueError("峰值强度之和必须 > 0")
    cx = sum(float(s.cx) * float(s.peak) for s in spots) / total_peak
    cy = sum(float(s.cy) * float(s.peak) for s in spots) / total_peak
    return (cx, cy)


# ---------------------------------------------------------------------------
# NumPy 参考实现
# ---------------------------------------------------------------------------
def _centroid_full_frame_np(frame: np.ndarray) -> tuple[float, float]:
    """全帧强度加权质心（NumPy 参考实现）。"""
    w = frame.astype(np.float64)
    mass = float(w.sum())
    if mass <= 0.0:
        return (float("nan"), float("nan"))
    yy, xx = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]].astype(np.float64)
    return (float((w * xx).sum() / mass), float((w * yy).sum() / mass))


def _centroid_roi_np(frame: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[float, float]:
    """ROI 限定加权质心（NumPy 参考实现）。

    Args:
        frame: 输入帧。
        roi: ``(x0, y0, x1, y1)``，左闭右开窗口（越界自动裁剪）。

    Returns:
        质心 ``(cx, cy)``。
    """
    h, w = frame.shape
    x0, y0, x1, y1 = roi
    x0 = max(0, min(int(x0), w))
    y0 = max(0, min(int(y0), h))
    x1 = max(0, min(int(x1), w))
    y1 = max(0, min(int(y1), h))
    if x1 <= x0 or y1 <= y0:
        return (float("nan"), float("nan"))
    win = frame[y0:y1, x0:x1].astype(np.float64)
    mass = float(win.sum())
    if mass <= 0.0:
        return (float("nan"), float("nan"))
    yy, xx = np.mgrid[0 : win.shape[0], 0 : win.shape[1]].astype(np.float64)
    cx = float((win * (xx + x0)).sum() / mass)
    cy = float((win * (yy + y0)).sum() / mass)
    return (cx, cy)


def _centroid_moment_np(frame: np.ndarray, threshold: float) -> tuple[float, float]:
    """阈值后二值矩法质心（NumPy 参考实现）。

    掩码 ``mask = frame > threshold``，一阶矩在掩码上计算（权重 0/1），
    与强度加权质心在数值上不同，用于算法对比。

    Args:
        frame: 输入帧。
        threshold: 阈值（0..255 标度）。

    Returns:
        质心 ``(cx, cy)``。
    """
    mask = frame.astype(np.float64) > float(threshold)
    mass = float(mask.sum())
    if mass <= 0.0:
        return (float("nan"), float("nan"))
    yy, xx = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]].astype(np.float64)
    return (float((mask * xx).sum() / mass), float((mask * yy).sum() / mass))


def _centroid_downsample_np(
    frame: np.ndarray, factor: int
) -> tuple[float, float]:
    """块平均降采样后加权质心（NumPy 参考实现）。

    先按 ``factor`` 做不重叠块平均（截断到 ``factor`` 的整数倍），
    在低分辨率网格上求强度加权质心，坐标映射回原尺度。

    Args:
        frame: 输入帧。
        factor: 降采样因子（>=1，整数）。

    Returns:
        原尺度质心 ``(cx, cy)``。
    """
    factor = max(1, int(factor))
    h, w = frame.shape
    hh, ww = (h // factor) * factor, (w // factor) * factor
    if hh <= 0 or ww <= 0:
        return (float("nan"), float("nan"))
    block = frame[:hh, :ww].astype(np.float64).reshape(hh // factor, factor, ww // factor, factor)
    small = block.mean(axis=(1, 3))
    mass = float(small.sum())
    if mass <= 0.0:
        return (float("nan"), float("nan"))
    yy, xx = np.mgrid[0 : small.shape[0], 0 : small.shape[1]].astype(np.float64)
    cx = float((small * xx).sum() / mass) * factor + (factor - 1) / 2.0
    cy = float((small * yy).sum() / mass) * factor + (factor - 1) / 2.0
    return (cx, cy)


# ---------------------------------------------------------------------------
# Numba 快路径
# ---------------------------------------------------------------------------
_NUMBA = None
try:  # pragma: no cover - 依赖本机 numba 是否可用
    from numba import njit  # type: ignore[import-not-found]

    _NUMBA = "numba"

    @njit(cache=True, fastmath=True)
    def _njit_weighted_centroid(img: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        """Numba：在掩码上做强度加权质心（mask 为 bool 数组）。"""
        h, w = img.shape
        mass = 0.0
        sx = 0.0
        sy = 0.0
        for y in range(h):
            for x in range(w):
                if mask[y, x]:
                    v = float(img[y, x])
                    mass += v
                    sx += v * x
                    sy += v * y
        if mass <= 0.0:
            return (float("nan"), float("nan"))
        return (sx / mass, sy / mass)

    @njit(cache=True, fastmath=True)
    def _njit_threshold_centroid(img: np.ndarray, thr: float) -> tuple[float, float]:
        """Numba：阈值后二值矩法质心。"""
        h, w = img.shape
        mass = 0.0
        sx = 0.0
        sy = 0.0
        for y in range(h):
            for x in range(w):
                if float(img[y, x]) > thr:
                    mass += 1.0
                    sx += float(x)
                    sy += float(y)
        if mass <= 0.0:
            return (float("nan"), float("nan"))
        return (sx / mass, sy / mass)

    @njit(cache=True, fastmath=True)
    def _njit_downsample_centroid(
        img: np.ndarray, factor: int
    ) -> tuple[float, float]:
        """Numba：块平均降采样后加权质心（原尺度坐标）。"""
        h, w = img.shape
        f = factor
        hh = (h // f) * f
        ww = (w // f) * f
        mass = 0.0
        sx = 0.0
        sy = 0.0
        for by in range(0, hh, f):
            for bx in range(0, ww, f):
                s = 0.0
                for dy in range(f):
                    for dx in range(f):
                        s += float(img[by + dy, bx + dx])
                v = s / (f * f)
                if v > 0.0:
                    mass += v
                    # 低分辨率格点中心坐标 (bx + (f-1)/2, by + (f-1)/2)
                    sx += v * (bx + (f - 1) / 2.0)
                    sy += v * (by + (f - 1) / 2.0)
        if mass <= 0.0:
            return (float("nan"), float("nan"))
        return (sx / mass, sy / mass)

except Exception as exc:  # pragma: no cover - numba 导入失败回退
    logger.warning("numba 不可用，跳过质心算法 numba 快路径: {}", exc)
    njit = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
def _frame_to_float(frame: np.ndarray) -> np.ndarray:
    """输入帧统一转 ``float64``（接受 uint8 / uint16）。"""
    return frame.astype(np.float64)


def _use_numba(backend: str | None) -> bool:
    """是否使用 numba 快路径（backend 指定且 numba 可用）。

    Args:
        backend: ``None`` 表示不强制（本模块快路径默认 NumPy），
            ``"numba"`` 强制 numba，其余回退 NumPy。
    """
    return backend == "numba" and _NUMBA is not None


def compute_centroid(
    algorithm: str,
    frame: np.ndarray,
    *,
    backend: str | None = None,
    roi: tuple[int, int, int, int] | None = None,
    threshold: float = 0.0,
    dark: np.ndarray | None = None,
    downsample_factor: int = 2,
) -> tuple[float, float]:
    """按算法名计算质心。

    Args:
        algorithm: 算法名（:data:`ALGORITHMS` 之一）。
        frame: 输入帧（uint8 / uint16）。
        backend: ``None`` = NumPy 参考实现；``"numba"`` = numba 快路径；
            ``"cython"`` / ``"numpy"`` 对 ``threshold`` 交由
            ``processing.process_frame`` 处理后端；其余算法仅支持
            ``"numba"`` / ``None``。
        roi: ``roi`` 算法所需的 ``(x0, y0, x1, y1)`` 窗口。
        threshold: ``threshold`` / ``moment`` 算法阈值（0..255 标度）。
        dark: ``threshold`` 算法暗场帧（可选）。
        downsample_factor: ``downsample`` 算法降采样因子。

    Returns:
        质心 ``(cx, cy)``；无有效像素时返回 ``(nan, nan)``。

    Raises:
        ValueError: ``algorithm`` 未知或缺少必需参数。
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"未知算法 {algorithm!r}，可选 {ALGORITHMS}")

    if algorithm == "threshold":
        # 生产算法：交给 processing.process_frame（内部走 _backends 三后端）。
        if frame.dtype not in (np.uint8, np.uint16):
            raise ValueError("threshold 算法需要 uint8/uint16 帧")
        if dark is not None and dark.dtype not in (np.uint8, np.uint16):
            raise ValueError("threshold 算法暗场需要 uint8/uint16")
        result = processing.process_frame(frame, dark, int(round(float(threshold))))
        cx, cy = float(result.centroid[0]), float(result.centroid[1])
        logger.debug(
            "compute_centroid[threshold]: valid={} mass_implied={} -> ({:.4f}, {:.4f})",
            result.valid,
            result.maximum,
            cx,
            cy,
        )
        return (cx, cy)

    if algorithm == "full_frame":
        if _use_numba(backend):
            mask = np.ones(frame.shape, dtype=np.bool_)
            return _njit_weighted_centroid(frame.astype(np.float64), mask)
        return _centroid_full_frame_np(frame)

    if algorithm == "roi":
        if roi is None:
            raise ValueError("roi 算法需要 roi=(x0, y0, x1, y1)")
        if _use_numba(backend):
            h, w = frame.shape
            x0, y0, x1, y1 = roi
            x0 = max(0, min(int(x0), w))
            y0 = max(0, min(int(y0), h))
            x1 = max(0, min(int(x1), w))
            y1 = max(0, min(int(y1), h))
            if x1 <= x0 or y1 <= y0:
                return (float("nan"), float("nan"))
            mask = np.zeros(frame.shape, dtype=np.bool_)
            mask[y0:y1, x0:x1] = True
            return _njit_weighted_centroid(frame.astype(np.float64), mask)
        return _centroid_roi_np(frame, roi)

    if algorithm == "moment":
        if _use_numba(backend):
            return _njit_threshold_centroid(frame.astype(np.float64), float(threshold))
        return _centroid_moment_np(frame, threshold)

    if algorithm == "downsample":
        if _use_numba(backend):
            return _njit_downsample_centroid(
                frame.astype(np.float64), max(1, int(downsample_factor))
            )
        return _centroid_downsample_np(frame, downsample_factor)

    raise ValueError(f"未知算法 {algorithm!r}")  # pragma: no cover


# ---------------------------------------------------------------------------
# 计时
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TimingResult:
    """单算法×后端计时结果。

    Args:
        algorithm: 算法名。
        backend: 后端名（``numpy`` / ``numba`` / ``cython`` / ``numpy-ref``）。
        width: 帧宽（px）。
        height: 帧高（px）。
        mean_ms: 平均耗时（ms）。
        median_ms: 中位耗时（ms）。
        min_ms: 最小耗时（ms）。
        max_ms: 最大耗时（ms）。
        runs: 计时次数。
        ok: 是否成功计算（``False`` 表示 NaN 输出/异常）。
    """

    algorithm: str
    backend: str
    width: int
    height: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    runs: int
    ok: bool


def time_centroid(
    algorithm: str,
    frame: np.ndarray,
    *,
    backend: str | None = None,
    repeats: int = 10,
    roi: tuple[int, int, int, int] | None = None,
    threshold: float = 0.0,
    dark: np.ndarray | None = None,
    downsample_factor: int = 2,
    warmup: int = 2,
) -> TimingResult:
    """测量单算法×单后端的逐帧质心耗时。

    Args:
        algorithm: 算法名。
        frame: 输入帧。
        backend: 后端（``None`` / ``"numba"`` / ``"cython"`` / ``"numpy"``）。
        repeats: 计时次数。
        roi / threshold / dark / downsample_factor: 见 :func:`compute_centroid`。
        warmup: 预热次数（不计入统计）。

    Returns:
        :class:`TimingResult`。
    """
    import time as _time

    # 预热
    for _ in range(warmup):
        compute_centroid(
            algorithm,
            frame,
            backend=backend,
            roi=roi,
            threshold=threshold,
            dark=dark,
            downsample_factor=downsample_factor,
        )

    times: list[float] = []
    ok = True
    for _ in range(repeats):
        t0 = _time.perf_counter()
        cx, cy = compute_centroid(
            algorithm,
            frame,
            backend=backend,
            roi=roi,
            threshold=threshold,
            dark=dark,
            downsample_factor=downsample_factor,
        )
        dt = (_time.perf_counter() - t0) * 1000.0
        if np.isnan(cx) or np.isnan(cy):
            ok = False
        times.append(dt)

    arr = np.asarray(times, dtype=np.float64)
    result = TimingResult(
        algorithm=algorithm,
        backend=backend or "numpy",
        width=int(frame.shape[1]),
        height=int(frame.shape[0]),
        mean_ms=float(arr.mean()),
        median_ms=float(np.median(arr)),
        min_ms=float(arr.min()),
        max_ms=float(arr.max()),
        runs=repeats,
        ok=ok,
    )
    logger.debug(
        "time_centroid: algo={} backend={} {}x{} mean={:.4f}ms median={:.4f}ms ok={}",
        algorithm,
        result.backend,
        result.width,
        result.height,
        result.mean_ms,
        result.median_ms,
        ok,
    )
    return result


def backend_has_cython_for(algorithm: str) -> bool:
    """该算法是否有 Cython 核（仅 ``threshold`` 走 ``_backends`` cython）。

    Args:
        algorithm: 算法名。

    Returns:
        ``True`` 表示可经 ``backend="cython"`` 计算。
    """
    return algorithm == "threshold"


def list_backends() -> list[str]:
    """本机可用后端（来自 ``_backends``）。"""
    return list(available_backends())
