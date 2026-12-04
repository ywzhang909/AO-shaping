"""自动 PID 整定：开环阶跃响应 → FOPDT 拟合 → 经典整定公式。

背景
----
``control.py`` 的闭环使用**增量式** PID::

    hz     = max(1, processingFps)
    first  = error - previous
    second = error - 2*previous + older
    change = P*first + I*error/hz + D*second*hz
    command += change

与连续速度式 ``Δu = Kp·Δe + Ki·e·dt + Kd·Δ²e/dt`` 对照可知，本仓库
``(P, I, D)`` 与标准增益的换算是::

    P = Kp,  I = Ki = Kp/Ti,  D = Kd = Kp*Td

因此经典整定公式（给出 ``Kp, Ti, Td``）可直接换算成本模块的 ``PidTuning``
（``i = Kp/Ti``，``d = Kp*Td``）。**符号**：``K = Δy/Δu`` 带符号（误差随
FSM 命令减小时 ``K < 0``），整定公式随之给出负 ``P``，正好对应
``command += P*error`` 的稳定方向；不做 ``abs(K)``。

方法
----
1. **开环阶跃响应（主方法）**：对 FSM 位置施加阶跃 ``Δu``，记录误差响应
   ``y(t)``；:func:`fit_fopdt_detailed` 拟合
   ``y(t) = y0 + K Δu (1 - exp(-(t - t_step - θ)/τ))``（``t < t_step + θ``
   时响应保持 ``y0``），得到过程增益 ``K``、时间常数 ``τ``、纯延迟 ``θ``。
   再由下表的公式换算 PID。
2. **继电反馈（独立辨识路径）**：Åström-Hägglund 极限环法，
   :func:`tune_from_relay` 从振荡幅值 ``a`` 与周期 ``Tu`` 求临界增益
   ``Ku = 4d/(πa)``，再用 Ziegler-Nichols 闭环或 Tyreus-Luyben 公式给出 PID。

方法注册表 :data:`TUNING_METHODS`（阶跃辨识）与 :data:`RELAY_TUNING_METHODS`
（继电辨识）是所有可用公式的唯一来源；:func:`list_methods` 供 CLI
``--list-methods`` 与报告使用。下表 ``λ``/``τc`` 都是鲁棒性旋钮：

====================  =========  ==============================================
名称                 辨识       公式要点
====================  =========  ==============================================
ziegler_nichols      阶跃       ``Kp=1.2τ/(Kθ)``, ``Ti=2θ``, ``Td=0.5θ``
cohen_coon           阶跃       经典 Cohen-Coon（含 θ/τ 修正）
amigo                阶跃       Åström-Hägglund AMIGO
simc                 阶跃       Skogestad SIMC：``Kc=τ/(K(τc+θ))``,
                                 ``Ti=min(τ,4(τc+θ))``, ``Td=τθ/(2τ+θ)``
imc                  阶跃       IMC-PID（一阶 Padé 延迟近似），``λ`` 可调
ziegler_nichols_relay 继电      闭环 ZN：``Kp=0.6Ku``, ``Ti=Tu/2``, ``Td=Tu/8``
tyreus_luyben        继电       ``Kp=Ku/3.2``, ``Ti=2.2Tu``, ``Td=Tu/6.3``
====================  =========  ==============================================

:func:`stability_margins` 用连续域近似给出增益/相位裕度，供报告做稳定性
诊断（增量式 PID 与连续 PID 只在该诊断中按 ``Kp=P, Ki=I, Kd=D`` 对应）。

所有函数均为纯函数（不访问硬件、不读写文件）；数字仿真
:func:`simulate_fopdt` / :func:`simulate_relay_fopdt` 仅用于离线验证与报告。

用法::

    from ao_shaping.tools.dual_spot_fsm.tuning import tune_from_step_response
    tuning = tune_from_step_response(times, response, step_size=100.0)
    tuning.p, tuning.i, tuning.d
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from loguru import logger

__all__ = [
    "ALL_TUNING_METHODS",
    "RELAY_TUNING_METHODS",
    "TUNING_METHODS",
    "FopdtFit",
    "PidTuning",
    "TuningMethodSpec",
    "amigo",
    "cohen_coon",
    "fit_fopdt",
    "fit_fopdt_detailed",
    "imc",
    "list_methods",
    "simc",
    "simulate_fopdt",
    "simulate_relay_fopdt",
    "stability_margins",
    "tune_from_relay",
    "tune_from_step_response",
    "tyreus_luyben",
    "ziegler_nichols",
    "ziegler_nichols_closed",
]

#: ``fit_fopdt_detailed`` 的默认网格规模（θ 线性 × τ 对数）。
_GRID_THETA = 64
_GRID_TAU = 64
_REFINE_ROUNDS = 2
_REFINE_STEPS = 13


@dataclass(frozen=True)
class FopdtFit:
    """一阶加纯延迟（FOPDT）拟合结果。

    Attributes:
        k: 过程增益 ``Δy/Δu``（带符号）。
        tau: 时间常数 ``τ``（与 ``times`` 同单位，通常为秒）。
        theta: 纯延迟 ``θ``。
        y0: 阶跃前的基线响应。
        residual: 归一化拟合残差 ``RMSE / |K·Δu|``。
        dt: 采样间隔（中位数）。
        n_samples: 参与拟合的样本数。
    """

    k: float
    tau: float
    theta: float
    y0: float
    residual: float
    dt: float
    n_samples: int

    def as_dict(self) -> dict[str, float | int]:
        """转成可序列化字典（报告与 CLI 输出）。"""
        return {
            "k": self.k,
            "tau": self.tau,
            "theta": self.theta,
            "y0": self.y0,
            "residual": self.residual,
            "dt": self.dt,
            "n_samples": self.n_samples,
        }


@dataclass(frozen=True)
class PidTuning:
    """一组整定后的增量式 PID 系数与诊断量。

    Attributes:
        p: 增量式 PID 的 ``P``（= 标准 ``Kp``）。
        i: 增量式 PID 的 ``I``（= ``Kp/Ti``）。
        d: 增量式 PID 的 ``D``（= ``Kp*Td``）。
        method: 整定公式名（``ziegler_nichols`` / ``cohen_coon`` / ``amigo``
            / ``ziegler_nichols_relay``）。
        source: 激励方式，``"step"`` 或 ``"relay"``。
        k: 过程增益诊断量（阶跃法）。
        tau: 时间常数诊断量（阶跃法）。
        theta: 纯延迟诊断量（阶跃法）。
        ku: 临界增益诊断量（继电法）。
        tu: 极限周期诊断量（继电法）。
        residual: FOPDT 拟合的归一化残差（阶跃法）。
    """

    p: float
    i: float
    d: float
    method: str
    source: str = "step"
    k: float | None = None
    tau: float | None = None
    theta: float | None = None
    ku: float | None = None
    tu: float | None = None
    residual: float | None = None

    def as_dict(self) -> dict[str, float | str | None]:
        """转成可序列化字典（CLI 输出 / 报告 JSON）。"""
        return {
            "p": self.p,
            "i": self.i,
            "d": self.d,
            "method": self.method,
            "source": self.source,
            "k": self.k,
            "tau": self.tau,
            "theta": self.theta,
            "ku": self.ku,
            "tu": self.tu,
            "residual": self.residual,
        }


# ---------------------------------------------------------------------------
# FOPDT 数字仿真（离线验证）
# ---------------------------------------------------------------------------
def simulate_fopdt(
    times: np.ndarray,
    k: float,
    tau: float,
    theta: float,
    step_size: float,
    *,
    step_time: float = 0.0,
    y0: float = 0.0,
    noise_std: float = 0.0,
    seed: int | None = 0,
) -> np.ndarray:
    """按 FOPDT 模型生成阶跃响应 ``y(t)``。

    模型（``t >= step_time + θ``）::

        y(t) = y0 + K·Δu·(1 - exp(-(t - step_time - θ)/τ))

    在 ``t < step_time + θ`` 时保持 ``y0``（阶跃时刻之前也是 ``y0``）。

    Args:
        times: 采样时刻（秒）。
        k: 过程增益 ``Δy/Δu``（带符号）。
        tau: 时间常数（秒），必须为正。
        theta: 纯延迟（秒），必须非负。
        step_size: 命令阶跃幅值 ``Δu``。
        step_time: 阶跃施加时刻（秒）；默认 ``0``。
        y0: 阶跃前基线。
        noise_std: 叠加高斯噪声标准差；``0`` 表示无噪声。
        seed: 噪声随机种子（``None`` 表示不固定）。

    Returns:
        与 ``times`` 同形状的响应数组。
    """
    if tau <= 0:
        raise ValueError(f"tau 必须为正: {tau}")
    if theta < 0:
        raise ValueError(f"theta 必须非负: {theta}")
    t = np.asarray(times, dtype=float)
    u = t - float(step_time) - float(theta)
    response = np.full(t.shape, float(y0), dtype=float)
    active = u > 0.0
    response[active] = float(y0) + float(k) * float(step_size) * (
        1.0 - np.exp(-u[active] / float(tau))
    )
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        response = response + rng.normal(0.0, float(noise_std), t.shape)
    logger.debug(
        "FOPDT 仿真：样本数={} K={:.6g} tau={:.6g}s theta={:.6g}s Δu={:.6g} "
        "step_time={:.6g}s y0={:.6g} noise_std={:.6g}",
        t.size,
        k,
        tau,
        theta,
        step_size,
        step_time,
        y0,
        noise_std,
    )
    return response


def simulate_relay_fopdt(
    times: np.ndarray,
    k: float,
    tau: float,
    theta: float,
    relay_amplitude: float,
    *,
    y0: float = 0.0,
    relay_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """用继电（bang-bang）反馈激励 FOPDT，生成极限环响应。

    离散更新（``dt`` 取 ``times`` 的中位间隔）::

        u[k] = relay_sign·d  若 y[k] > 0, 否则 -relay_sign·d
        y[k+1] = y[k] + dt/τ·(K·u[k - n_delay] - y[k])

    其中 ``n_delay = round(θ/dt)``。返回 ``(y, u)``，``u`` 为施加的命令序列。

    Args:
        times: 采样时刻（秒），需等间隔。
        k: 过程增益（带符号）。
        tau: 时间常数（秒）。
        theta: 纯延迟（秒）。
        relay_amplitude: 继电幅值 ``d``（命令单位）。
        y0: 初始误差。
        relay_sign: 继电接线符号；``+1`` 用于 ``K<0``，``-1`` 用于 ``K>0``。

    Returns:
        ``(y, u)`` 两个等长数组。
    """
    if tau <= 0:
        raise ValueError(f"tau 必须为正: {tau}")
    if theta < 0:
        raise ValueError(f"theta 必须非负: {theta}")
    if relay_amplitude <= 0:
        raise ValueError(f"relay_amplitude 必须为正: {relay_amplitude}")
    t = np.asarray(times, dtype=float)
    if t.size < 4:
        raise ValueError("relay 仿真至少需要 4 个样本")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("采样间隔必须为正")
    n_delay = int(round(float(theta) / dt))
    logger.debug(
        "继电 FOPDT 仿真：样本数={} dt={:.6g}s K={:.6g} tau={:.6g}s theta={:.6g}s "
        "n_delay={} 继电幅值={:.6g} relay_sign={} y0={:.6g}",
        t.size,
        dt,
        k,
        tau,
        theta,
        n_delay,
        relay_amplitude,
        relay_sign,
        y0,
    )
    y = np.empty(t.size, dtype=float)
    u = np.empty(t.size, dtype=float)
    y[0] = float(y0)
    for i in range(t.size - 1):
        command = relay_sign * relay_amplitude if y[i] > 0.0 else -relay_sign * relay_amplitude
        u[i] = command
        delayed = u[i - n_delay] if i >= n_delay else 0.0
        y[i + 1] = y[i] + (dt / float(tau)) * (float(k) * delayed - y[i])
    u[-1] = relay_sign * relay_amplitude if y[-1] > 0.0 else -relay_sign * relay_amplitude
    return y, u


# ---------------------------------------------------------------------------
# FOPDT 拟合
# ---------------------------------------------------------------------------
def _validate_series(times: np.ndarray, response: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """校验并返回 ``(t, y, dt)``；不合法时抛 ``ValueError``。"""
    t = np.asarray(times, dtype=float).reshape(-1)
    y = np.asarray(response, dtype=float).reshape(-1)
    if t.size != y.size:
        raise ValueError(f"times 与 response 长度不一致: {t.size} vs {y.size}")
    if t.size < 8:
        raise ValueError(f"样本数过少（至少 8）: {t.size}")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError("times / response 含 NaN 或 Inf")
    diffs = np.diff(t)
    if np.any(diffs <= 0):
        raise ValueError("times 必须严格递增")
    return t, y, float(np.median(diffs))


def _model_response(
    u: np.ndarray, theta: float, tau: float
) -> np.ndarray:
    """归一化 FOPDT 阶跃形状 ``f(t)``（``u = t - t_step``）。"""
    shifted = u - theta
    f = np.zeros(u.shape, dtype=float)
    active = shifted > 0.0
    f[active] = 1.0 - np.exp(-shifted[active] / tau)
    return f


def _linear_fit(y: np.ndarray, f: np.ndarray) -> tuple[float, float, float]:
    """对 ``y = a + b·f`` 做最小二乘，返回 ``(a, b, sse)``。"""
    f_mean = float(np.mean(f))
    y_mean = float(np.mean(y))
    var = float(np.sum((f - f_mean) ** 2))
    if var <= 1e-18:
        return y_mean, 0.0, float(np.sum((y - y_mean) ** 2))
    b = float(np.sum((f - f_mean) * (y - y_mean)) / var)
    a = y_mean - b * f_mean
    residual = y - a - b * f
    sse = float(np.sum(residual**2))
    return a, b, sse


def _grid_search(
    u: np.ndarray,
    y: np.ndarray,
    theta_candidates: np.ndarray,
    tau_candidates: np.ndarray,
) -> tuple[float, float, float]:
    """在 ``(θ, τ)`` 网格上最小化线性拟合残差，返回 ``(θ, τ, sse)``。"""
    best_theta = float(theta_candidates[0])
    best_tau = float(tau_candidates[0])
    best_sse = math.inf
    for theta in theta_candidates:
        for tau in tau_candidates:
            f = _model_response(u, float(theta), float(tau))
            _, _, sse = _linear_fit(y, f)
            if sse < best_sse:
                best_sse = sse
                best_theta = float(theta)
                best_tau = float(tau)
    return best_theta, best_tau, best_sse


def fit_fopdt_detailed(
    times: np.ndarray,
    response: np.ndarray,
    step_size: float,
    *,
    step_time: float = 0.0,
) -> FopdtFit:
    """拟合 FOPDT 模型并返回完整诊断量。

    拟合方法：对 ``(θ, τ)`` 做两阶段网格搜索；每个候选点用最小二乘解
    ``y = a + b·f``，再取残差最小者。``K = b/Δu``，``y0 = a``。
    粗网格为 θ 线性 64 点、τ 对数 64 点，随后在最优格点附近细化两轮。

    Args:
        times: 采样时刻（秒）。
        response: 误差响应 ``y(t)``。
        step_size: 命令阶跃幅值 ``Δu``（不能为 0）。
        step_time: 阶跃施加时刻（秒）；其前的样本用于估基线 ``y0``。

    Returns:
        :class:`FopdtFit`。

    Raises:
        ValueError: 样本不足、时间轴不合法或 ``step_size == 0``。
    """
    if step_size == 0.0:
        raise ValueError("step_size 不能为 0")
    try:
        t, y, dt = _validate_series(times, response)
    except ValueError as exc:
        logger.opt(exception=exc).debug("FOPDT 拟合输入序列不合法，向上抛出")
        raise
    u = t - float(step_time)
    span = float(t[-1] - t[0])
    if span <= 0:
        raise ValueError("时间跨度必须为正")
    logger.debug(
        "FOPDT 拟合输入：样本数={} dt={:.6g}s 跨度={:.6g}s Δu={:.6g} step_time={:.6g}s",
        y.size,
        dt,
        span,
        step_size,
        step_time,
    )

    try:
        # 粗网格：θ 覆盖 0..70% 时间跨度；τ 覆盖 0.2·dt..3·跨度（对数）。
        theta_max = max(0.7 * span, dt)
        theta_grid = np.linspace(0.0, theta_max, _GRID_THETA)
        tau_lo = max(0.2 * dt, 1e-9)
        tau_hi = max(3.0 * span, 2.0 * tau_lo)
        tau_grid = np.geomspace(tau_lo, tau_hi, _GRID_TAU)

        theta, tau, sse_coarse = _grid_search(u, y, theta_grid, tau_grid)
        logger.debug(
            "FOPDT 粗网格：θ {} 点 ∈ [0,{:.6g}]，τ {} 点 ∈ [{:.6g},{:.6g}] → "
            "θ={:.6g}s τ={:.6g}s sse={:.6g}",
            _GRID_THETA,
            theta_max,
            _GRID_TAU,
            tau_lo,
            tau_hi,
            theta,
            tau,
            sse_coarse,
        )

        # 局部细化：θ 线性、τ 几何，每轮 13×13，邻域逐轮收窄。
        d_theta = theta_max / (_GRID_THETA - 1)
        for round_index in range(_REFINE_ROUNDS):
            theta_lo = max(0.0, theta - 2.0 * d_theta)
            theta_hi = theta + 2.0 * d_theta
            theta_local = np.linspace(theta_lo, theta_hi, _REFINE_STEPS)
            tau_local = np.geomspace(tau / 1.5, tau * 1.5, _REFINE_STEPS)
            theta, tau, sse_local = _grid_search(u, y, theta_local, tau_local)
            logger.debug(
                "FOPDT 细化第 {} 轮：θ∈[{:.6g},{:.6g}] τ∈[{:.6g},{:.6g}] → "
                "θ={:.6g}s τ={:.6g}s sse={:.6g}",
                round_index + 1,
                theta_lo,
                theta_hi,
                float(tau_local[0]),
                float(tau_local[-1]),
                theta,
                tau,
                sse_local,
            )
            d_theta *= 2.0 / (_REFINE_STEPS - 1)

        f = _model_response(u, theta, tau)
        a, b, sse = _linear_fit(y, f)
        k = b / float(step_size)
        scale = abs(b) if abs(b) > 1e-18 else 1.0
        residual = math.sqrt(sse / y.size) / scale

        y0 = a
        pre = t < float(step_time)
        if np.count_nonzero(pre) >= 2:
            y0 = float(np.mean(y[pre]))

        fit = FopdtFit(
            k=float(k),
            tau=float(tau),
            theta=float(theta),
            y0=float(y0),
            residual=float(residual),
            dt=float(dt),
            n_samples=int(y.size),
        )
    except Exception:
        logger.exception(
            "FOPDT 拟合数值阶段失败：样本数={} Δu={:.6g} step_time={:.6g}s",
            y.size,
            step_size,
            step_time,
        )
        raise
    logger.debug(
        "FOPDT 拟合结果：K={:.6g} tau={:.6g}s theta={:.6g}s y0={:.6g} "
        "残差={:.4g} dt={:.6g}s 样本={}",
        fit.k,
        fit.tau,
        fit.theta,
        fit.y0,
        fit.residual,
        fit.dt,
        fit.n_samples,
    )
    if fit.residual > 0.15:
        logger.warning(
            "FOPDT 拟合残差偏大 ({:.3f})，响应可能非单调或噪声过大", fit.residual
        )
    return fit


def fit_fopdt(
    times: np.ndarray,
    response: np.ndarray,
    step_size: float,
    *,
    step_time: float = 0.0,
) -> tuple[float, float, float]:
    """拟合 FOPDT 模型，返回 ``(K, τ, θ)``。

    诊断量（残差、``y0``、采样间隔）用 :func:`fit_fopdt_detailed` 取。
    """
    fit = fit_fopdt_detailed(
        times, response, step_size, step_time=step_time
    )
    return fit.k, fit.tau, fit.theta


# ---------------------------------------------------------------------------
# 整定公式（输入 FOPDT，输出标准 Kp/Ti/Td）
# ---------------------------------------------------------------------------
def _require_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} 必须为正有限值: {value}")


def _require_nonnegative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} 必须为非负有限值: {value}")


@dataclass(frozen=True)
class TuningMethodSpec:
    """一条可选择的整定方法（辨识路径 + 整定公式）。

    Attributes:
        name: 方法名（CLI ``--method`` 取值、注册表键）。
        source: 辨识路径，``"step"``（开环阶跃）或 ``"relay"``（继电反馈）。
        func: 纯函数；阶跃法签名为 ``(k, tau, theta, **kwargs)``，
            继电法为 ``(ku, tu)``。返回标准 ``(Kp, Ti, Td)``。
        description: 中文说明与可调旋钮，供 ``--list-methods`` 打印。
        params: 该公式接受的可选关键字参数名（用于过滤 CLI 旋钮）。
    """

    name: str
    source: str
    func: Callable[..., tuple[float, float, float]]
    description: str
    params: tuple[str, ...] = ()



def ziegler_nichols(k: float, tau: float, theta: float) -> tuple[float, float, float]:
    """Ziegler-Nichols 开环（反应曲线）PID 公式，返回 ``(Kp, Ti, Td)``。

    ``Kp = 1.2·τ/(K·θ)``，``Ti = 2θ``，``Td = 0.5θ``。
    """
    _require_positive("tau", tau)
    _require_positive("theta", theta)
    if not math.isfinite(k) or k == 0.0:
        raise ValueError(f"k 必须为非零有限值: {k}")
    kp = 1.2 * tau / (k * theta)
    return kp, 2.0 * theta, 0.5 * theta


def cohen_coon(k: float, tau: float, theta: float) -> tuple[float, float, float]:
    """Cohen-Coon PID 公式，返回 ``(Kp, Ti, Td)``。

    ``Kp = (1/K)(τ/θ)(4/3 + θ/(4τ))``，
    ``Ti = θ(32 + 6θ/τ)/(13 + 8θ/τ)``，``Td = 4θ/(11 + 2θ/τ)``。
    """
    _require_positive("tau", tau)
    _require_positive("theta", theta)
    if not math.isfinite(k) or k == 0.0:
        raise ValueError(f"k 必须为非零有限值: {k}")
    r = theta / tau
    kp = (1.0 / k) * (tau / theta) * (4.0 / 3.0 + theta / (4.0 * tau))
    ti = theta * (32.0 + 6.0 * r) / (13.0 + 8.0 * r)
    td = theta * 4.0 / (11.0 + 2.0 * r)
    return kp, ti, td


def amigo(k: float, tau: float, theta: float) -> tuple[float, float, float]:
    """AMIGO（Åström-Hägglund 2004）PID 公式，返回 ``(Kp, Ti, Td)``。

    ``Kp = (1/K)(0.2 + 0.45·τ/θ)``，
    ``Ti = ((0.4θ + 0.8τ)/(θ + 0.1τ))·θ``，
    ``Td = 0.5θτ/(0.3θ + τ)``。
    """
    _require_positive("tau", tau)
    _require_positive("theta", theta)
    if not math.isfinite(k) or k == 0.0:
        raise ValueError(f"k 必须为非零有限值: {k}")
    kp = (1.0 / k) * (0.2 + 0.45 * tau / theta)
    ti = ((0.4 * theta + 0.8 * tau) / (theta + 0.1 * tau)) * theta
    td = 0.5 * theta * tau / (0.3 * theta + tau)
    return kp, ti, td


def imc(
    k: float,
    tau: float,
    theta: float,
    *,
    lambda_: float | None = None,
) -> tuple[float, float, float]:
    """IMC-PID 公式（Rivera et al. 1986，一阶 Padé 延迟近似），返回 ``(Kp, Ti, Td)``。

    连续传递函数 ``G=K e^{-θs}/(τs+1)``，延迟用
    ``e^{-θs} ≈ (1-θs/2)/(1+θs/2)`` 近似后按内部模型控制推导：

    ``Kp = (2τ+θ)/(2K(λ+θ))``、``Ti = τ + θ/2``、``Td = τθ/(2τ+θ)``。

    Args:
        k: 带符号过程增益。
        tau: 时间常数（秒）。
        theta: 纯延迟（秒）。
        lambda_: IMC 闭环时间常数 ``λ``（秒，鲁棒性旋钮）；默认取 ``θ``。
            增大 ``λ`` 降低 ``|Kp|``、增大稳定裕度，代价是跟踪变慢。
    """
    _require_positive("tau", tau)
    _require_positive("theta", theta)
    if not math.isfinite(k) or k == 0.0:
        raise ValueError(f"k 必须为非零有限值: {k}")
    lam = theta if lambda_ is None else float(lambda_)
    _require_nonnegative("lambda_", lam)
    kp = (2.0 * tau + theta) / (2.0 * k * (lam + theta))
    ti = tau + theta / 2.0
    td = tau * theta / (2.0 * tau + theta)
    return kp, ti, td


def simc(
    k: float,
    tau: float,
    theta: float,
    *,
    tau_c: float | None = None,
) -> tuple[float, float, float]:
    """SIMC（Skogestad 2003）PID 公式，返回 ``(Kp, Ti, Td)``。

    ``Kc = τ/(K(τc+θ))``、``Ti = min(τ, 4(τc+θ))``、``Td = τθ/(2τ+θ)``。

    Args:
        k: 带符号过程增益。
        tau: 时间常数（秒）。
        theta: 纯延迟（秒）。
        tau_c: 期望闭环时间常数 ``τc``（秒，鲁棒性旋钮）；默认取 ``θ``
            （Skogestad 推荐的稳健起点 ``τc=θ``）。``τc`` 越小越激进。
    """
    _require_positive("tau", tau)
    _require_positive("theta", theta)
    if not math.isfinite(k) or k == 0.0:
        raise ValueError(f"k 必须为非零有限值: {k}")
    tc = theta if tau_c is None else float(tau_c)
    _require_nonnegative("tau_c", tc)
    kp = tau / (k * (tc + theta))
    ti = min(tau, 4.0 * (tc + theta))
    td = tau * theta / (2.0 * tau + theta)
    return kp, ti, td


def ziegler_nichols_closed(ku: float, tu: float) -> tuple[float, float, float]:
    """Ziegler-Nichols 闭环（临界增益）PID 公式，返回 ``(Kp, Ti, Td)``。

    ``Kp = 0.6·Ku``、``Ti = Tu/2``、``Td = Tu/8``。``Ku`` 带符号，
    因此本对象（``K<0``）得到负 ``Kp``，与开环公式同号。
    """
    if not math.isfinite(ku) or ku == 0.0:
        raise ValueError(f"ku 必须为非零有限值: {ku}")
    _require_positive("tu", tu)
    return 0.6 * ku, tu / 2.0, tu / 8.0


def tyreus_luyben(ku: float, tu: float) -> tuple[float, float, float]:
    """Tyreus-Luyben 闭环 PID 公式，返回 ``(Kp, Ti, Td)``。

    ``Kp = Ku/3.2``、``Ti = 2.2·Tu``、``Td = Tu/6.3``。与 ZN 闭环相比
    ``|Kp|`` 约小一半、``Ti`` 更长，换更大的稳定裕度与更小的执行器动作。
    """
    if not math.isfinite(ku) or ku == 0.0:
        raise ValueError(f"ku 必须为非零有限值: {ku}")
    _require_positive("tu", tu)
    return ku / 3.2, 2.2 * tu, tu / 6.3


# ---------------------------------------------------------------------------
# 方法注册表（--method / --list-methods / 报告的唯一来源）
# ---------------------------------------------------------------------------
STEP_TUNING_METHODS: dict[str, TuningMethodSpec] = {
    "ziegler_nichols": TuningMethodSpec(
        name="ziegler_nichols",
        source="step",
        func=ziegler_nichols,
        description="ZN 反应曲线法：快但超调大，适合可容忍振荡、延迟占比小的对象",
    ),
    "cohen_coon": TuningMethodSpec(
        name="cohen_coon",
        source="step",
        func=cohen_coon,
        description="Cohen-Coon：按 θ/τ 修正，θ/τ 较大时比 ZN 更激进",
    ),
    "amigo": TuningMethodSpec(
        name="amigo",
        source="step",
        func=amigo,
        description="AMIGO：按 Ms 约 1.4 设计，稳健性与速度折中",
    ),
    "simc": TuningMethodSpec(
        name="simc",
        source="step",
        func=simc,
        description="SIMC（Skogestad）：Kc=τ/(K(τc+θ))，旋钮 --lambda（τc，秒，默认 θ）",
        params=("tau_c",),
    ),
    "imc": TuningMethodSpec(
        name="imc",
        source="step",
        func=imc,
        description="IMC-PID（一阶 Padé 近似）：旋钮 --lambda（λ，秒，默认 θ）",
        params=("lambda_",),
    ),
}

RELAY_TUNING_METHODS: dict[str, TuningMethodSpec] = {
    "ziegler_nichols_relay": TuningMethodSpec(
        name="ziegler_nichols_relay",
        source="relay",
        func=ziegler_nichols_closed,
        description="继电辨识 + ZN 闭环：Kp=0.6Ku, Ti=Tu/2, Td=Tu/8",
    ),
    "tyreus_luyben": TuningMethodSpec(
        name="tyreus_luyben",
        source="relay",
        func=tyreus_luyben,
        description="继电辨识 + Tyreus-Luyben：Kp=Ku/3.2, Ti=2.2Tu, Td=Tu/6.3",
    ),
}

#: 向后兼容名：阶跃辨识可用的整定公式注册表（原先是名字元组）。
#: ``method in TUNING_METHODS`` / ``for method in TUNING_METHODS`` 仍按名字工作。
TUNING_METHODS: dict[str, TuningMethodSpec] = STEP_TUNING_METHODS

#: 全部可选方法（阶跃 + 继电）；同名冲突已由命名避免（继电 ZN 带 ``_relay``）。
ALL_TUNING_METHODS: dict[str, TuningMethodSpec] = {
    **STEP_TUNING_METHODS,
    **RELAY_TUNING_METHODS,
}

#: 继电公式别名：``tune_from_relay`` 接受短名与注册表名。
_RELAY_FORMULAS: dict[str, tuple[str, Callable[[float, float], tuple[float, float, float]]]] = {
    "ziegler_nichols": ("ziegler_nichols_relay", ziegler_nichols_closed),
    "ziegler_nichols_relay": ("ziegler_nichols_relay", ziegler_nichols_closed),
    "tyreus_luyben": ("tyreus_luyben_relay", tyreus_luyben),
    "tyreus_luyben_relay": ("tyreus_luyben_relay", tyreus_luyben),
}


def list_methods(*, include_relay: bool = True) -> list[TuningMethodSpec]:
    """列出可用整定方法（CLI ``--list-methods`` 与报告用）。

    Args:
        include_relay: 是否包含继电辨识方法；默认包含。
    """
    specs = ALL_TUNING_METHODS if include_relay else STEP_TUNING_METHODS
    return list(specs.values())



def _to_pid_tuning(
    kp: float,
    ti: float,
    td: float,
    *,
    method: str,
    fit: FopdtFit,
) -> PidTuning:
    """把标准 ``(Kp, Ti, Td)`` 换算成增量式 ``PidTuning``。"""
    pid = PidTuning(
        p=float(kp),
        i=float(kp / ti),
        d=float(kp * td),
        method=method,
        source="step",
        k=fit.k,
        tau=fit.tau,
        theta=fit.theta,
        residual=fit.residual,
    )
    logger.debug(
        "阶跃法整定结果：method={} P={:.6g} I={:.6g} D={:.6g} "
        "（K={:.6g} tau={:.6g}s theta={:.6g}s 残差={:.4g}）",
        pid.method,
        pid.p,
        pid.i,
        pid.d,
        fit.k,
        fit.tau,
        fit.theta,
        fit.residual,
    )
    return pid


def tune_from_step_response(
    times: np.ndarray,
    response: np.ndarray,
    step_size: float,
    *,
    method: str = "ziegler_nichols",
    step_time: float = 0.0,
    method_kwargs: Mapping[str, float] | None = None,
) -> PidTuning:
    """由开环阶跃响应拟合 FOPDT 并给出 PID 整定。

    Args:
        times: 采样时刻（秒）。
        response: 误差响应 ``y(t)``（对 FSM 命令阶跃的响应）。
        step_size: 命令阶跃幅值 ``Δu``。
        method: 整定公式，:data:`TUNING_METHODS` 之一。
        step_time: 阶跃施加时刻（秒）。
        method_kwargs: 公式的可选旋钮（如 SIMC 的 ``{"tau_c": 0.05}``、
            IMC 的 ``{"lambda_": 0.05}``）；不属于该公式的键会被忽略并记日志。

    Returns:
        :class:`PidTuning`（含 ``K/τ/θ/残差`` 诊断量）。

    Raises:
        ValueError: 公式名非法，或拟合得到的 ``θ`` 不可用于整定。
    """
    if method not in TUNING_METHODS:
        raise ValueError(
            f"未知阶跃整定公式 {method!r}；可用: {', '.join(TUNING_METHODS)}"
        )
    spec = TUNING_METHODS[method]
    extra = {key: float(value) for key, value in (method_kwargs or {}).items()}
    accepted = {key: value for key, value in extra.items() if key in spec.params}
    ignored = sorted(set(extra) - set(accepted))
    if ignored:
        logger.debug(
            "整定公式 {} 不接受参数 {}，已忽略；可用: {}",
            method,
            ignored,
            list(spec.params),
        )
    logger.debug(
        "开环阶跃注入：method={} Δu={:.6g} step_time={:.6g}s 样本数={} 旋钮={}",
        method,
        step_size,
        step_time,
        int(np.size(response)),
        accepted,
    )
    fit = fit_fopdt_detailed(times, response, step_size, step_time=step_time)
    theta = fit.theta
    # 各公式都以 θ 作分母或尺度；拟合出 θ≈0（无延迟）时用采样间隔作下限，
    # 避免除零并把「无延迟」显式记录下来。
    if theta < fit.dt:
        logger.warning(
            "拟合 theta={:.6g}s 小于采样间隔 {:.6g}s，整定按 dt 作延迟下限",
            theta,
            fit.dt,
        )
        theta = fit.dt
    try:
        kp, ti, td = spec.func(fit.k, fit.tau, theta, **accepted)
    except Exception:
        logger.exception(
            "整定公式 {} 计算失败：K={:.6g} tau={:.6g}s theta={:.6g}s 旋钮={}",
            method,
            fit.k,
            fit.tau,
            theta,
            accepted,
        )
        raise
    return _to_pid_tuning(kp, ti, td, method=method, fit=fit)


# ---------------------------------------------------------------------------
# 继电反馈（可选对照）
# ---------------------------------------------------------------------------
def _estimate_oscillation(
    times: np.ndarray, response: np.ndarray
) -> tuple[float, float]:
    """从极限环响应估计 ``(幅值 a, 周期 Tu)``。

    取后 60% 数据（跳过起振段）：
    * 幅值 ``a = (max - min)/2``；
    * 周期取中心线同向过零点的平均间隔（至少 2 个）。
    """
    t = np.asarray(times, dtype=float).reshape(-1)
    y = np.asarray(response, dtype=float).reshape(-1)
    if t.size != y.size:
        raise ValueError(f"times 与 response 长度不一致: {t.size} vs {y.size}")
    if t.size < 16:
        raise ValueError(f"继电响应样本过少（至少 16）: {t.size}")
    start = int(t.size * 0.4)
    tt = t[start:]
    yy = y[start:]
    center = 0.5 * (float(np.max(yy)) + float(np.min(yy)))
    amplitude = 0.5 * (float(np.max(yy)) - float(np.min(yy)))
    if amplitude <= 0.0:
        raise ValueError("继电响应无振荡（幅值为 0）")

    shifted = yy - center
    crossings: list[float] = []
    for i in range(1, shifted.size):
        a, b = shifted[i - 1], shifted[i]
        if a == 0.0:
            crossings.append(float(tt[i - 1]))
        elif a * b < 0.0:
            frac = abs(a) / (abs(a) + abs(b))
            crossings.append(float(tt[i - 1] + frac * (tt[i] - tt[i - 1])))
    if len(crossings) < 3:
        raise ValueError("继电响应过零次数不足，无法估计周期")
    # 同向过零：间隔一个取一次，得到完整周期。
    same = crossings[::2]
    periods = np.diff(np.asarray(same, dtype=float))
    if periods.size == 0:
        raise ValueError("继电响应周期无法估计")
    logger.debug(
        "继电振荡估计：窗口起点样本={}/{} 中心值={:.6g} 幅值 a={:.6g} "
        "过零次数={} 周期点数={} Tu={:.6g}s",
        start,
        t.size,
        center,
        amplitude,
        len(crossings),
        periods.size,
        float(np.median(periods)),
    )
    return amplitude, float(np.median(periods))


def tune_from_relay(
    times: np.ndarray,
    response: np.ndarray,
    relay_amplitude: float,
    *,
    relay_sign: float = 1.0,
    method: str = "ziegler_nichols",
) -> PidTuning:
    """继电反馈极限环法：由振荡求 ``Ku/Tu``，再按闭环公式整定。

    继电按 ``u = relay_sign·d·sign(y)`` 施加（``y`` 为误差）。误差通道的
    等效临界增益带符号：``Ku = -relay_sign·4d/(πa)``——``relay_sign=+1``
    （``u = +d·sign(y)``，即 ``u = -d·sign(e)``）对应 ``K<0`` 的被控对象，
    ``relay_sign=-1`` 对应 ``K>0``。随后按 ``method`` 选择：

    * ``ziegler_nichols``（默认）：``Kp=0.6·Ku``、``Ti=Tu/2``、``Td=Tu/8``；
    * ``tyreus_luyben``：``Kp=Ku/3.2``、``Ti=2.2·Tu``、``Td=Tu/6.3``。

    Args:
        times: 采样时刻（秒）。
        response: 误差振荡响应 ``y(t)``（闭环、设定值 0）。
        relay_amplitude: 继电幅值 ``d``（命令单位）。
        relay_sign: 继电接线符号 ``u = relay_sign·d·sign(y)``；默认 ``+1``。
        method: 闭环整定公式，:data:`RELAY_TUNING_METHODS` 的短名或注册表名。

    Returns:
        :class:`PidTuning`（``source="relay"``，含 ``Ku/Tu`` 诊断量）。

    Raises:
        ValueError: 公式名非法，或响应无振荡 / 数据不足。
    """
    formula = _RELAY_FORMULAS.get(method)
    if formula is None:
        raise ValueError(
            f"未知继电整定公式 {method!r}；可用: "
            f"{', '.join(sorted(_RELAY_FORMULAS))}"
        )
    label, func = formula
    _require_positive("relay_amplitude", relay_amplitude)
    if relay_sign not in (-1.0, 1.0):
        raise ValueError(f"relay_sign 只能为 ±1: {relay_sign}")
    logger.debug(
        "继电反馈整定输入：method={} 继电幅值 d={:.6g} relay_sign={} 样本数={}",
        method,
        relay_amplitude,
        relay_sign,
        int(np.size(response)),
    )
    try:
        amplitude, period = _estimate_oscillation(times, response)
    except ValueError as exc:
        logger.opt(exception=exc).debug("继电振荡估计失败，向上抛出")
        raise
    ku = -relay_sign * 4.0 * relay_amplitude / (math.pi * amplitude)
    kp, ti, td = func(ku, period)
    pid = PidTuning(
        p=float(kp),
        i=float(kp / ti),
        d=float(kp * td),
        method=label,
        source="relay",
        ku=float(ku),
        tu=float(period),
    )
    logger.debug(
        "继电法整定结果：method={} a={:.6g} Tu={:.6g}s → Ku={:.6g}，"
        "P={:.6g} I={:.6g} D={:.6g}",
        label,
        amplitude,
        period,
        ku,
        pid.p,
        pid.i,
        pid.d,
    )
    return pid

# ---------------------------------------------------------------------------
# 稳定裕度（连续域近似诊断）
# ---------------------------------------------------------------------------
def _crossing_frequency(
    omega: np.ndarray, values: np.ndarray, level: float
) -> tuple[float, float]:
    """返回 ``values`` 首次向下穿越 ``level`` 时的 ``(频率, 该处值)``。

    用对数频率线性插值；无穿越时返回 ``(inf, 穿越前的值)``。
    """
    below = np.nonzero(values <= level)[0]
    if below.size == 0:
        return math.inf, float(values[-1])
    i = int(below[0])
    if i == 0:
        return float(omega[0]), float(values[0])
    v0, v1 = float(values[i - 1]), float(values[i])
    frac = 0.0 if v1 == v0 else (level - v0) / (v1 - v0)
    freq = math.exp(
        math.log(float(omega[i - 1]))
        + frac * (math.log(float(omega[i])) - math.log(float(omega[i - 1]))
        )
    )
    return freq, level


def stability_margins(
    k: float,
    tau: float,
    theta: float,
    kp: float,
    ti: float,
    td: float,
    *,
    omega: np.ndarray | None = None,
) -> dict[str, float]:
    """连续域近似增益 / 相位裕度（报告诊断用，不是实时控制器的一部分）。

    增量式 PID 在此按连续 PID ``C(s)=Kp+Ki/s+Kd·s``（``Ki=Kp/Ti``、
    ``Kd=Kp·Td``）对应；被控对象取 ``G(s)=|K|e^{-θs}/(τs+1)``。因本对象
    ``K<0`` 与整定出的负 ``Kp`` 同时翻号、在环路乘积中抵消，用幅值形式
    计算不改变裕度结论。

    Args:
        k: 带符号过程增益。
        tau: 时间常数（秒）。
        theta: 纯延迟（秒）。
        kp: 标准比例增益 ``Kp``（= 增量式 ``P``，可负）。
        ti: 积分时间 ``Ti``（秒，正）。
        td: 微分时间 ``Td``（秒，非负）。
        omega: 可选频率网格（rad/s，正）；默认 ``1e-2 … 1e5`` 对数网格。

    Returns:
        字典：``pm_deg`` 相位裕度（度）、``gm_db`` 增益裕度（dB）、
        ``gain_crossover_rad_s`` 与 ``phase_crossover_rad_s``。无穿越时
        对应频率与裕度为 ``inf``；裕度为负表示闭环不稳定。
    """
    _require_positive("tau", tau)
    _require_nonnegative("theta", theta)
    _require_positive("ti", ti)
    _require_nonnegative("td", td)
    if not math.isfinite(kp) or kp == 0.0:
        raise ValueError(f"kp 必须为非零有限值: {kp}")
    if not math.isfinite(k) or k == 0.0:
        raise ValueError(f"k 必须为非零有限值: {k}")
    if omega is None:
        grid = np.logspace(-2.0, 5.0, 4001)
    else:
        grid = np.asarray(omega, dtype=float).reshape(-1)
        if grid.size < 4 or np.any(grid <= 0.0):
            raise ValueError("omega 至少 4 个正频率点")
    kc = abs(float(kp))
    plant = (abs(float(k)) / (1.0 + 1j * grid * tau)) * np.exp(
        -1j * grid * theta
    )
    ctrl = kc + (kc / ti) / (1j * grid) + kc * td * (1j * grid)
    loop = ctrl * plant
    log_mag = np.log(np.maximum(np.abs(loop), 1e-300))
    phase = np.unwrap(np.angle(loop))

    # |L|=1 → 相位裕度；这里取 log|L| 首次向下穿越 0。
    gc_freq, _ = _crossing_frequency(grid, log_mag, 0.0)
    if math.isfinite(gc_freq):
        phase_gc = float(np.interp(gc_freq, grid, phase))
        pm_deg = math.degrees(phase_gc) + 180.0
        while pm_deg > 180.0:
            pm_deg -= 360.0
        while pm_deg <= -180.0:
            pm_deg += 360.0
    else:
        pm_deg = math.inf

    # 相位 -180° → 增益裕度；取展开相位首次向下穿越 -π。
    pc_freq, _ = _crossing_frequency(grid, phase, -math.pi)
    if math.isfinite(pc_freq):
        mag_pc = float(np.interp(pc_freq, grid, np.abs(loop)))
        gm_db = -20.0 * math.log10(max(mag_pc, 1e-300))
    else:
        gm_db = math.inf

    logger.debug(
        "稳定裕度诊断：K={:.6g} tau={:.6g}s theta={:.6g}s "
        "Kp={:.6g} Ti={:.6g}s Td={:.6g}s → PM={} deg GM={} dB",
        k, tau, theta, kp, ti, td, pm_deg, gm_db,
    )
    return {
        "pm_deg": float(pm_deg),
        "gm_db": float(gm_db),
        "gain_crossover_rad_s": float(gc_freq),
        "phase_crossover_rad_s": float(pc_freq),
    }
