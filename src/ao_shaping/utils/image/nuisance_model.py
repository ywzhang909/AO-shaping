# -*- coding: utf-8 -*-
"""ABBA 判读的 nuisance（干扰量）与相关噪声纯数值原语（2026-12-08）。

它回答什么
----------
方向幅值 ABBA 判读（``scripts/slm/direction_amplitude_abba_analysis_20261201.py``）
把四探针段均值按 ``(+ - - +)`` 加权得到差分，并用「逐帧方差 / 帧数」当独立噪声。
实测上这套口径把两类干扰当成噪声：慢变刚体漂移 ``d(t)``、增益/背景 ``g(t), b(t)``、
低阶像差潜变量，以及块内共模噪声（有效独立帧远少于名义帧数）。本模块只放**纯数值**
函数，不读 manifest、不开设备，供诊断原型与后续重拟合共用：

* ``abba_weights`` / ``drift_moments``：ABBA 权重及其零阶/一阶矩（常量背景与线性
  漂移能否被消除，直接看 ``M0 = 0`` 与 ``M1 = 0``）。
* ``shift_bilinear`` / ``register_translation``：刚体平移（亚像素，双线性）与其
  相位相关估计。
* ``estimate_time_scales``：增益/背景/峰值的慢变序列、对数增益与稳健趋势统计。
* ``reference_series`` / ``leave_one_reference_out``：由参考序列插值构造慢变
  nuisance 曲线，并用留一参考检验（防止用同一份参考既拟合又验证）。
* ``pooled_lag1`` / ``effective_frames``：池化 lag-1 与有效独立帧数（服从
  ``1 <= n_eff <= n``，不做逐段小样本 AR(1)）。
* ``leakage_coefficients``：补偿实际改变了读入量多少，并投影到冻结模板基上，
  用于审计「补偿是否把 E 方向信号当噪声吃掉」。
* ``weighted_design`` / ``signal_capture``：GLS 白化后的设计矩阵与已知信号的回收率
  （信号注入回收验证）。

全部函数被设计成确定性纯函数；数组含 ``NaN`` 时返回 ``NaN`` 而非抛异常，便于
诊断产物把「不可辨识」如实写进 JSON。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

FloatArray = NDArray[np.float64]


def _arr(value: ArrayLike) -> FloatArray:
    return np.asarray(value, dtype=np.float64)


def _rms(value: ArrayLike) -> float:
    array = _arr(value)
    return float(np.sqrt(np.mean(np.square(array)))) if array.size else float("nan")


def _finite_median(values: Sequence[float]) -> float:
    array = _arr([v for v in values if v is not None and math.isfinite(float(v))])
    return float(np.median(array)) if array.size else float("nan")


# --------------------------------------------------------------------------- #
# 1. ABBA 权重与漂移矩
# --------------------------------------------------------------------------- #
def abba_weights(frame_times: Sequence[ArrayLike]) -> FloatArray:
    """逐帧 ABBA 权重：块内第 j 个探针的每帧权重 ``a_j / n_j``，``a = (1,-1,-1,1)/4``。

    返回与各探针帧一一对应的扁平权重；``len(frame_times)`` 必须为 4。
    ``n_j == 0`` 的探针视为缺失，权重记 0（该块的差分不可判定由调用方处理）。
    """
    if len(frame_times) != 4:
        raise ValueError(f"ABBA 需要 4 个探针，实得 {len(frame_times)}")
    pattern = (1.0, -1.0, -1.0, 1.0)
    pieces: list[FloatArray] = []
    for sign, times in zip(pattern, frame_times):
        count = int(_arr(times).size)
        pieces.append(np.full(count, sign / 4.0 / count) if count > 0 else np.zeros(0))
    return np.concatenate(pieces)


def drift_moments(
    frame_times: Sequence[ArrayLike], weights: ArrayLike | None = None
) -> dict[str, float]:
    """ABBA 权重的零阶/一阶矩：``M0 = sum w``、``M1 = sum w (t - t0)``。

    ``M0 = 0`` ⇒ 常量背景被完全抵消；``M1 = 0`` ⇒ 线性加性漂移被完全抵消。
    两者同时为 0 才配称「ABBA 已抵消线性漂移」，不能只凭回文名称假设。
    """
    times = np.concatenate([_arr(t).ravel() for t in frame_times])
    w = abba_weights(frame_times) if weights is None else _arr(weights).ravel()
    if times.size != w.size:
        raise ValueError(f"时间轴与权重长度不符: {times.size} vs {w.size}")
    if times.size == 0:
        return {"m0": float("nan"), "m1": float("nan"), "t_center": float("nan")}
    t0 = float(times.mean())
    return {
        "m0": float(w.sum()),
        "m1": float(np.sum(w * (times - t0))),
        "t_center": t0,
    }


# --------------------------------------------------------------------------- #
# 2. 刚体平移（亚像素）与相位相关配准
# --------------------------------------------------------------------------- #
def shift_bilinear(image: ArrayLike, dy: float, dx: float) -> FloatArray:
    """双线性亚像素平移 ``(dy, dx)``；边缘用 ``nearest`` 延拓。

    ``shift_bilinear(img, dy, dx)`` 把 img 的内容沿 +y/+x 移动 ``dy/dx`` 像素；
    ``register_translation`` 返回的正是把 moving 对齐到 reference 所需位移。
    """
    array = _arr(image)
    if abs(dy) < 1e-9 and abs(dx) < 1e-9:
        return array.copy()
    return ndimage.shift(array, (float(dy), float(dx)), order=1, mode="nearest", prefilter=False)


def _phase_correlation_shift(reference: FloatArray, moving: FloatArray) -> tuple[float, float]:
    """相位相关的整 px 粗配准（返回把 moving 移到 reference 的位移）。"""
    ref = reference - reference.mean()
    mov = moving - moving.mean()
    cross = np.fft.fft2(mov) * np.conj(np.fft.fft2(ref))
    denom = np.abs(cross)
    cross = np.divide(cross, denom, out=np.zeros_like(cross), where=denom > 0)
    corr = np.abs(np.fft.ifft2(cross))
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    # ``ifft2(fft2(mov)*conj(fft2(ref)))`` 的峰在 p 处表示 mov(x) ≈ ref(x - p)，
    # 即 p 是 moving 相对 reference 的位移；要把 moving 对齐到 reference 需取反。
    dy = peak[0] if peak[0] <= corr.shape[0] // 2 else peak[0] - corr.shape[0]
    dx = peak[1] if peak[1] <= corr.shape[1] // 2 else peak[1] - corr.shape[1]
    return float(-dy), float(-dx)


def register_translation(
    reference: ArrayLike,
    moving: ArrayLike,
    *,
    search_px: int = 3,
    iters: int = 2,
) -> dict[str, float]:
    """刚体平移配准：相位相关粗配准 + 局部双线性细化（最小二乘）。

    返回 ``{"dy", "dx", "residual_rms", "before_rms"}``：``(dy, dx)`` 是把
    ``moving`` 对齐到 ``reference`` 的位移。细化在 ±``search_px`` 内以 0.25 px
    网格搜索、再以最小二乘精确求解，避免整像素量化把漂移误差混进差分。
    """
    ref = _arr(reference)
    mov = _arr(moving)
    if ref.shape != mov.shape or ref.ndim != 2:
        raise ValueError(f"配准只接受同尺寸二维图: {ref.shape} vs {mov.shape}")
    before = _rms(mov - ref)
    dy0, dx0 = _phase_correlation_shift(ref, mov)
    if not (math.isfinite(dy0) and math.isfinite(dx0)):
        return {"dy": float("nan"), "dx": float("nan"), "residual_rms": float("nan"), "before_rms": before}

    def cost(dy: float, dx: float) -> float:
        return _rms(shift_bilinear(mov, dy, dx) - ref)

    best = (cost(dy0, dx0), dy0, dx0)
    step = 0.5
    span = float(max(1, search_px))
    for _ in range(iters):
        centre_y, centre_x = best[1], best[2]
        radius = max(span * step, 0.75)
        grid = np.arange(-radius, radius + step * 0.5, step)
        for gy in grid:
            for gx in grid:
                dy, dx = centre_y + float(gy), centre_x + float(gx)
                value = cost(dy, dx)
                if value < best[0]:
                    best = (value, dy, dx)
        span = step
        step = step / 4.0
    return {
        "dy": float(best[1]),
        "dx": float(best[2]),
        "residual_rms": float(best[0]),
        "before_rms": before,
    }


# --------------------------------------------------------------------------- #
# 3. 慢变增益 / 背景 / 峰值
# --------------------------------------------------------------------------- #
def estimate_time_scales(
    frame_mean: ArrayLike,
    background_level: float,
    peak_level: float,
) -> dict[str, float]:
    """单个探针帧栈的慢变光度量：背景、净峰值、对数增益、相对首帧增益。

    ``frame_mean`` 形如 ``(n_frames, H, W)``（已曝光归一成 counts/ms）。
    ``background_level`` 为该探针窗口的低分位背景；``peak_level`` 为窗口峰值。
    对数增益 ``log_g = log((peak - bg) / (peak0 - bg))`` 只在净峰值为正时有限。
    """
    stack = _arr(frame_mean)
    if stack.ndim != 3:
        raise ValueError(f"frame_mean 维度应为 (n, H, W)，实得 {stack.shape}")
    bg = float(background_level)
    net = max(float(peak_level) - bg, 0.0)
    net0 = net if net > 0 else float("nan")
    log_g = math.log(net / net0) if net > 0 and net0 > 0 else float("nan")
    return {
        "background": bg,
        "peak": float(peak_level),
        "net_peak": net,
        "log_gain": log_g,
        "gain_rel": float(net / net0) if net > 0 else float("nan"),
        "n_frames": int(stack.shape[0]),
    }


# --------------------------------------------------------------------------- #
# 4. 参考序列插值 + 留一参考验证
# --------------------------------------------------------------------------- #
def reference_series(
    ref_times: Sequence[float],
    values: Sequence[float],
    targets: Sequence[float],
) -> FloatArray:
    """把参考时刻的慢变标量线性插值到目标时刻；**不外推**（越界返回 NaN）。

    只用参考估慢变 nuisance，禁止用探针帧反向更新，避免把 E 信号吃进 nuisance。
    """
    t = _arr(ref_times)
    v = _arr(values)
    if t.size < 2 or t.size != v.size:
        return np.full(len(targets), np.nan)
    order = np.argsort(t)
    t, v = t[order], v[order]
    out = np.full(len(targets), np.nan)
    for i, target in enumerate(targets):
        tt = float(target)
        if tt < t[0] or tt > t[-1]:
            continue
        out[i] = float(np.interp(tt, t, v))
    return out


def leave_one_reference_out(
    ref_times: Sequence[float],
    values: Sequence[float],
) -> dict[str, Any]:
    """留一参考：每个内部参考由相邻左右参考线性插值预测，报告误差。

    返回 ``residual``（逐点预测误差，首末参考无左右邻记 NaN）、``rms``、
    ``max_abs``、``range``（参考值极差，作「误差相对漂移量」的尺度）。
    误差不合格时，调用方应关闭补偿后 CI，只展示补偿前后残差（不宣称覆盖率）。
    """
    t = _arr(ref_times)
    v = _arr(values)
    n = t.size
    if n < 3 or n != v.size:
        return {"residual": [float("nan")] * n, "rms": float("nan"), "max_abs": float("nan"),
                "range": float("nan") if v.size == 0 else float(np.ptp(v)), "n": n}
    order = np.argsort(t)
    t_sorted, v_sorted = t[order], v[order]
    residual_sorted = np.full(n, np.nan)
    for i in range(1, n - 1):
        pred = np.interp(t_sorted[i], t_sorted[[i - 1, i + 1]], v_sorted[[i - 1, i + 1]])
        residual_sorted[i] = v_sorted[i] - pred
    residual = np.empty(n)
    residual[order] = residual_sorted
    finite = residual[np.isfinite(residual)]
    return {
        "residual": [float(x) for x in residual],
        "rms": float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan"),
        "max_abs": float(np.max(np.abs(finite))) if finite.size else float("nan"),
        "range": float(np.ptp(v)),
        "n": n,
    }


# --------------------------------------------------------------------------- #
# 5. 池化 lag-1 与有效独立帧数
# --------------------------------------------------------------------------- #
def pooled_lag1(segments: Sequence[ArrayLike], ddof: int = 1) -> float:
    """池化 lag-1 自相关：段内相邻帧对，**不跨段配对**，不逐段单独估。

    单段 n≤3 时去均值后只剩一两个自由度，逐段 AR(1) 严重负偏；这里把所有段
    的内部相邻对合并，得到更稳的平稳相关结构估计。无可用样本对返回 NaN。
    """
    num = 0.0
    den = 0.0
    for segment in segments:
        x = _arr(segment).ravel()
        if x.size <= ddof:
            continue
        centered = x - x.mean()
        num += float(np.sum(centered[1:] * centered[:-1]))
        den += float(np.sum(centered**2))
    if den <= 0.0:
        return float("nan")
    return num / den


def effective_frames(n: int, lag1: float) -> float:
    """由池化 lag-1 推有效独立帧数，严格限制 ``1 <= n_eff <= n``。

    采用 AR(1) 段均值的经典式 ``n_eff = n (1 - r) / (1 + r)``，并对 ``r <= 0``
    （无正相关）与退化情形做截断；``n`` 为单探针名义帧数。
    """
    if n <= 0:
        return 0.0
    r = float(lag1)
    if not math.isfinite(r) or r <= 0.0:
        return float(n)
    r = min(max(r, 0.0), 0.999)
    value = n * (1.0 - r) / (1.0 + r)
    return float(min(max(value, 1.0), float(n)))


# --------------------------------------------------------------------------- #
# 6. 补偿泄漏与 GLS 设计矩阵
# --------------------------------------------------------------------------- #
def leakage_coefficients(
    delta: ArrayLike, template_basis: ArrayLike
) -> dict[str, Any]:
    """补偿对读入量 ``delta`` 的泄漏：投影到模板基 ``D``（列=方向）的非正交分量。

    ``D^T W delta`` 含两项：``delta`` 沿模板的能量（可合法吸收）与沿模板形状但
    可能被错误放大/削弱的成分。这里返回逐方向系数（最小二乘解）与
    ``orthogonal_fraction = ||delta - D c|| / ||delta||``：把它当成「补偿改变了
    E 方向的形状/幅度多少」的审计量，而不是直接与模板正交化掉。
    """
    d = _arr(delta).ravel()
    basis = _arr(template_basis)
    if basis.ndim == 1:
        basis = basis[:, None]
    if basis.shape[0] != d.size:
        # 仅当总元素数恰为 d.size 的整数倍（列堆叠的平坦基）时才可安全拆列，
        # 否则按契约抛「尺寸不符」而不是让 reshape 抛底层错误。
        if basis.size % d.size == 0 and basis.size > 0:
            basis = basis.reshape(d.size, -1)
        else:
            raise ValueError(f"模板基与 delta 尺寸不符: {basis.shape[0]} vs {d.size}")
    if basis.shape[0] != d.size:
        raise ValueError(f"模板基与 delta 尺寸不符: {basis.shape[0]} vs {d.size}")
    columns = [basis[:, k] / max(float(np.linalg.norm(basis[:, k])), 1e-30)
               for k in range(basis.shape[1])]
    design = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(design, d, rcond=None)
    fitted = design @ coef
    resid = d - fitted
    dnorm = float(np.linalg.norm(d))
    return {
        "coefficients": [float(c) for c in coef],
        "orthogonal_fraction": float(np.linalg.norm(resid) / dnorm) if dnorm > 0 else float("nan"),
        "rms_delta": _rms(d),
    }


def weighted_design(
    template_basis: ArrayLike, noise_var: ArrayLike
) -> dict[str, Any]:
    """GLS 白化设计矩阵 ``D_w = D / sigma``，并给出条件数与最小特征值。

    低秩协方差只在留出验证证明有益时才加入；本函数只把对角收缩方差用作白化。
    """
    d = _arr(template_basis)
    sigma = np.sqrt(np.clip(_arr(noise_var).ravel(), 0.0, None))
    floor = float(np.median(sigma[sigma > 0])) * 1e-3 if np.any(sigma > 0) else 1.0
    sigma = np.maximum(sigma, floor)
    if d.ndim == 1:
        d = d[:, None]
    d_w = d / sigma[:, None]
    gram = d_w.T @ d_w
    eig = np.linalg.eigvalsh(gram)
    cond = float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")
    return {
        "column_norm": [float(np.linalg.norm(d_w[:, k])) for k in range(d_w.shape[1])],
        "gram_eigen": [float(x) for x in eig],
        "condition_number": cond,
    }


def signal_capture(
    measured: ArrayLike,
    injected: ArrayLike,
    template: ArrayLike,
    alpha: float,
) -> float:
    """注入回收率 ``alpha_hat / alpha``：以 ``template`` 为回归项拟合实测。

    用于信号注入回收：把已知的 ``alpha`` 倍模板注入带抖动的合成序列，再看 ABBA
    读出的 ``alpha_hat`` 偏离多少；``~1`` 表示不吸收不衰减，``<1`` 表示补偿吃掉了
    信号，``>1`` 表示补偿放大了信号。
    """
    y = _arr(measured).ravel()
    x = _arr(template).ravel()
    denom = float(x @ x)
    if denom <= 0.0 or abs(alpha) < 1e-30:
        return float("nan")
    return float(y @ x / denom) / float(alpha)


# --------------------------------------------------------------------------- #
# 7. ABBA 干扰基（漂移/增益/背景的一阶行空间）
# --------------------------------------------------------------------------- #
def abba_nuisance_basis(
    times: Sequence[ArrayLike],
    weights: ArrayLike | None = None,
    maximum_order: int = 3,
) -> dict[str, Any]:
    """ABBA 权重在帧时间上的低阶单项式行空间 ``B[k, i] = w_i (t_i - t0)^k``。

    ``weights`` 缺省取 :func:`abba_weights`。``k = 0`` 是常数背景，``k = 1`` 是线性
    漂移；ABBA 的零阶/一阶矩 ``M0 = Σw``、``M1 = Σw(t-t0)`` 决定了这两类干扰能否
    被消去（等帧数且时间跨度可比时 ``≈ 0``），``k >= 2`` 的列是尚未容纳的漂移阶次。
    不做 SVD 能控性化简，避免"恰好性"在基的选择上发生变化。

    返回 ``B``（``(maximum_order + 1, n_frames)``）、``orders``、``t0``、各列范数
    ``norms``、``M0``/``M1`` 与 ``linear_scale_ratio``（``‖B₁‖/‖B₀‖``，描述线性项
    相对常数项的量级，**不是**残余）。
    """
    weights_array = abba_weights(times) if weights is None else _arr(weights).ravel()
    stacked = [time for frames in times for time in _arr(frames).ravel()]
    t = _arr(stacked)
    if t.size != weights_array.size:
        raise ValueError(f"时间戳 {t.size} 个与权重 {weights_array.size} 个不符")
    order = max(int(maximum_order), 0)
    t0 = float(t[0]) if t.size else 0.0
    design = np.vstack(
        [weights_array * (t - t0) ** k for k in range(order + 1)]
    ) if t.size else np.zeros((order + 1, 0))
    norms = [float(np.linalg.norm(row)) for row in design]
    # ABBA 的 M0/M1 是设计总权重：行空间已被加权吸收，故直接对权重复加。
    m0 = float(weights_array.sum())
    m1 = float(weights_array @ (t - t0)) if t.size else float("nan")
    return {
        "B": design,
        "orders": list(range(order + 1)),
        "t0": t0,
        "norms": norms,
        "M0": m0,
        "M1": m1,
        "linear_scale_ratio": norms[1] / norms[0] if order >= 1 and norms[0] > 0 else float("nan"),
    }


# --------------------------------------------------------------------------- #
# 8. 前向映射的模糊约简（方向响应重拟合用）
# --------------------------------------------------------------------------- #
def blur_kernel_image(
    image: ArrayLike, sigma_px: float, *, pad: int = 4
) -> FloatArray:
    """以边缘填充做高斯模糊，返回 ``image``-like 大小。

    前向映射在高斯近似下满足 ``F(a·δ) ≈ 1 + a·k·crop[δ H δ]``（``k = δ‖F‖_TV``）；
    把模糊核 ``H`` 吸进模板即可在**不重算物理传播**的前提下重拟合方向响应。
    ``sigma_px <= 0`` 返回原图的 float64 副本（只拷贝，不改入参）。
    """
    array = _arr(image)
    sigma = float(sigma_px)
    if sigma <= 0.0 or array.size == 0:
        return array.copy()
    pad_width = [(int(pad), int(pad)) for _ in range(array.ndim)]
    padded = np.pad(array, pad_width, mode="edge")
    blurred = ndimage.gaussian_filter(padded, sigma=sigma, mode="nearest")
    inner = tuple(slice(int(pad), int(pad) + size) for size in array.shape)
    return np.ascontiguousarray(blurred[inner])


# --------------------------------------------------------------------------- #
# 9. 带干扰基的加权线性拟合（profile likelihood 的白化等价物）
# --------------------------------------------------------------------------- #
def weighted_linear_fit(
    y: ArrayLike,
    columns: ArrayLike,
    weights: ArrayLike | None = None,
) -> dict[str, Any]:
    """``y ≈ columns @ coef`` 的加权最小二乘，返回系数、SE、``t`` 与拟合残差。

    ``weights`` 缺省全 1；权重的平方根做白化（``W = diag(w)`` 时协方差为
    ``σ² (XᵀWX)⁻¹``，因而不预先乘 ``1/n`` 的约定也无影响）。``residual`` 是白化
    空间中的 ``y_white - X_white @ coef``，``rss`` 为其平方和；``snr`` 是
    ``|coef| / se`` 的最大值，用于判断 nuisance 列是否有可辨识的信号。
    """
    design = _arr(columns)
    if design.ndim == 1:
        design = design[:, None]
    target = _arr(y).ravel()
    if design.shape[0] != target.size:
        raise ValueError(
            f"设计矩阵 {design.shape[0]} 行与目标 {target.size} 个不符"
        )
    weight = np.ones(target.size) if weights is None else _arr(weights).ravel()
    root = np.sqrt(np.clip(weight, 0.0, None))
    xw = design * root[:, None]
    yw = target * root
    coef, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    residual = yw - xw @ coef
    rss = float(residual @ residual)
    dof = max(target.size - design.shape[1], 0)
    gram = xw.T @ xw
    try:
        cov = np.linalg.inv(gram) * (rss / dof if dof > 0 else float("nan"))
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(coef.size, float("nan"))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0, coef / se, float("nan"))
    return {
        "coef": [float(c) for c in coef],
        "se": [float(s) for s in se],
        "t_stat": [float(v) for v in t_stat],
        "rss": rss,
        "dof": dof,
        "residual": residual,
    }
