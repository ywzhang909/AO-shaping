"""保光量迭代离线逻辑（纯 NumPy，可离线测试）。

实现设计文档第四节四条：
1. 保光损失 L光 = λ([max(0,ρ−u)]² + [max(0,ρ−v)]²) 与逐像素解析梯度；
2. 实测反馈阻尼：h=min(1, M/M₀, Q/Q₀)，阻尼档 d∈{1, 1/2, 1/4}，
   支持区内振幅乘 R^(0.58·h·d)、区外乘 0.75^(h·d)，平方后归一化，
   峰值学习率改为 0.35·h·d，末端比例不变；
3. 试探与回退：拒收恢复状态并把 d 减半，连续三次失败即停，
   任意饱和按硬停处理，拒收计入 8 次试探预算，保留全部试探帧；
4. 选轮：零饱和 ∧ SNR≥10 ∧ M≥ρM₀ ∧ Q≥ρQ₀ 的闭环候选中，
   优先原全部单帧条件，再按原分降序、轮次升序选取，无候选返回空。

本模块只做数值与状态计算，不接触硬件，不修改冻结判据；
历史回放中回退之后缺少新相位实测帧的位置，由调用方标记轨迹不可观测。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_RHO = 0.90
DEFAULT_LAMBDA = 1.0
GAIN = 0.58
BASE_LR = 0.35
R_CLIP = (0.55, 1.80)
AMP_OUTSIDE_RATIO = 0.75
D_STEPS = (1.0, 0.5, 0.25)
MAX_PROBES = 8
MAX_CONSECUTIVE_FAILURES = 3
SNR_GATE = 10.0
PEARSON_GATE = 0.75
CV_GATE = 0.35
EE_GATE = 0.35


# ----------------------------------------------------------------------
# 1. 保光损失与梯度
# ----------------------------------------------------------------------


def light_retention_loss_and_grad(
    j_pred: np.ndarray,
    j0_pred: np.ndarray,
    core_mask: np.ndarray,
    support_mask: np.ndarray,
    *,
    rho: float = DEFAULT_RHO,
    lam: float = DEFAULT_LAMBDA,
) -> tuple[float, float, float, np.ndarray, bool]:
    """保光损失及其对预测强度的逐像素解析梯度。

    u = mean(J[C]) / mean(J₀[C])，v = sum(J[S]) / sum(J₀[S])，
    L = λ([max(0,ρ−u)]² + [max(0,ρ−v)]²)。梯度逐像素为
    −2λ[max(0,ρ−u)·1_C / sum(J₀[C]) + max(0,ρ−v)·1_S / sum(J₀[S])]。

    返回 (loss, u, v, grad, denom_valid)；denom_valid=False 表示分母非正，
    按设计“分母非正即停”，梯度以零占位。
    """
    j = np.asarray(j_pred, dtype=np.float64)
    j0 = np.asarray(j0_pred, dtype=np.float64)
    core = np.asarray(core_mask, dtype=bool)
    support = np.asarray(support_mask, dtype=bool)
    if not (j.ndim == 2 and j.shape == j0.shape == core.shape == support.shape):
        raise ValueError("j_pred/j0_pred/core_mask/support_mask 须为同形二维数组")
    zero = np.zeros_like(j)
    sum_j0_c = float(j0[core].sum(dtype=np.float64))
    sum_j0_s = float(j0[support].sum(dtype=np.float64))
    if not (sum_j0_c > 0.0 and sum_j0_s > 0.0):
        return 0.0, math.nan, math.nan, zero, False
    mean_j0_c = sum_j0_c / float(core.sum())
    u = float(j[core].mean(dtype=np.float64)) / mean_j0_c
    v = float(j[support].sum(dtype=np.float64)) / sum_j0_s
    du = max(0.0, rho - u)
    dv = max(0.0, rho - v)
    loss = lam * (du * du + dv * dv)
    grad = zero
    if du > 0.0:
        grad[core] -= 2.0 * lam * du / sum_j0_c
    if dv > 0.0:
        grad[support] -= 2.0 * lam * dv / sum_j0_s
    return loss, u, v, grad, True


# ----------------------------------------------------------------------
# 2. 实测反馈阻尼
# ----------------------------------------------------------------------


def feedback_damping(
    m: float | None,
    m0: float | None,
    q: float | None,
    q0: float | None,
    *,
    d: float = 1.0,
) -> tuple[float, float, bool]:
    """实测反馈阻尼系数。

    h=min(1, M/M₀, Q/Q₀)。返回 (h, lr_peak, valid)。
    valid=False 表示参考缺失或非正（M₀/Q₀ 缺一或 ≤0），按设计即停止；
    h≤0 同样要求调用方停止。lr_peak = 0.35·h·d。
    """
    if m is None or q is None or m0 is None or q0 is None or m0 <= 0.0 or q0 <= 0.0:
        return 0.0, 0.0, False
    h = min(1.0, m / m0, q / q0)
    if h <= 0.0:
        return h, 0.0, False
    return h, BASE_LR * h * d, True


def damped_amplitude_factors(
    r_pixel: np.ndarray,
    support_mask: np.ndarray,
    *,
    h: float,
    d: float = 1.0,
    gain: float = GAIN,
    r_min: float = R_CLIP[0],
    r_max: float = R_CLIP[1],
    outside_ratio: float = AMP_OUTSIDE_RATIO,
) -> np.ndarray:
    """逐像素振幅因子：支持区内 clip(R,0.55,1.80)^(0.58·h·d)，区外 0.75^(h·d)。"""
    r = np.clip(np.asarray(r_pixel, dtype=np.float64), r_min, r_max)
    factors = np.full_like(r, float(outside_ratio) ** (float(h) * float(d)))
    factors[support_mask] = r[support_mask] ** (gain * float(h) * float(d))
    return factors


def square_normalize_target(
    eff_target: np.ndarray,
    amp_factor: np.ndarray,
    support_mask: np.ndarray,
    *,
    target_support_sum: float,
) -> np.ndarray:
    """振幅因子平方后归一化：新目标 = 原目标·factor²，再缩放使支持区总和不变。"""
    t = np.asarray(eff_target, dtype=np.float64)
    f = np.asarray(amp_factor, dtype=np.float64)
    new_t = t * (f * f)
    cur = float(new_t[support_mask].sum(dtype=np.float64))
    if cur <= 1e-12 or target_support_sum <= 0.0:
        return new_t
    return new_t * (float(target_support_sum) / cur)


# ----------------------------------------------------------------------
# 3. 试探与回退状态机
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """单次试探的结果判定。decision 取值见 LightRetentionRollback。"""

    decision: str
    d: float
    probes_used: int
    consecutive_failures: int
    reason: str = ""


class LightRetentionRollback:
    """试探与回退状态机（纯状态，不解算相位）。

    状态：阻尼档 d、剩余预算（8 次试探）、连续失败计数、终止原因。
    每次试探通过 trial() 提交实测 M/Q/SNR 与饱和标志；接受则 d 归 1、
    连续失败清零；拒收则 d 减半、连续失败加一；连续三次失败即停；
    任意饱和即硬停；接受与拒收都计入预算。回退后的实际恢复（相位、
    有效目标、优化器状态）由调用方执行，本机只负责判定与状态推进。
    """

    DECISIONS = ("accepted", "rejected", "hard_stop_saturation", "stopped", "unobservable")

    def __init__(
        self,
        *,
        rho: float = DEFAULT_RHO,
        m0: float,
        q0: float,
        snr_gate: float = SNR_GATE,
        max_probes: int = MAX_PROBES,
        max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
    ) -> None:
        if max_probes <= 0 or max_consecutive_failures <= 0:
            raise ValueError("max_probes/max_consecutive_failures 须为正整数")
        self.rho = float(rho)
        self.m0 = float(m0)
        self.q0 = float(q0)
        self.snr_gate = float(snr_gate)
        self.max_probes = int(max_probes)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.d = 1.0
        self.probes_used = 0
        self.consecutive_failures = 0
        self.stopped_reason: str | None = None

    def propose(self) -> Verdict | None:
        """返回 None 表示可继续试探；否则返回终止判定（不推进状态）。"""
        if self.stopped_reason is not None:
            return Verdict("stopped", self.d, self.probes_used, self.consecutive_failures, self.stopped_reason)
        return None

    def trial(
        self,
        *,
        observable: bool = True,
        saturated: bool = False,
        m: float | None = None,
        q: float | None = None,
        snr: float | None = None,
    ) -> Verdict:
        """提交一次试探的实测结果并推进状态。

        observable=False 表示该位置没有对应新相位实测帧（历史回放场景），
        不能作为新试探，立即把轨迹标记为不可观测。终止后可继续调用，
        返回 stopped 判定且不再推进。
        """
        pre = self.propose()
        if pre is not None:
            return pre
        if not observable:
            # 该位置没有对应新相位实测帧：不消耗试探预算，只把轨迹标记为不可观测。
            self.stopped_reason = "trajectory_unobservable"
            return Verdict(self.DECISIONS[4], self.d, self.probes_used, self.consecutive_failures, self.stopped_reason)
        self.probes_used += 1
        if saturated:
            self.stopped_reason = "saturation_hard_stop"
            return Verdict(self.DECISIONS[2], self.d, self.probes_used, self.consecutive_failures, self.stopped_reason)
        if m is None or q is None or snr is None:
            raise ValueError("observable 试探需要 m/q/snr")
        if m < self.rho * self.m0 or q < self.rho * self.q0 or snr < self.snr_gate:
            self.consecutive_failures += 1
            self._halve_d()
            reason = "rejected"
            if self.consecutive_failures >= self.max_consecutive_failures:
                self.stopped_reason = "three_failures_stopped"
                reason = self.stopped_reason
            elif self.probes_used >= self.max_probes:
                self.stopped_reason = "budget_exhausted"
                reason = self.stopped_reason
            return Verdict(self.DECISIONS[1], self.d, self.probes_used, self.consecutive_failures, reason)
        self.d = 1.0
        self.consecutive_failures = 0
        reason = "accepted"
        if self.probes_used >= self.max_probes:
            self.stopped_reason = "budget_exhausted"
            reason = self.stopped_reason
        return Verdict(self.DECISIONS[0], self.d, self.probes_used, self.consecutive_failures, reason)

    def reference_invalid(self) -> Verdict:
        """参考缺失或 h≤0：按设计立即停止，不消耗试探预算。"""
        if self.stopped_reason is None:
            self.stopped_reason = "reference_invalid"
        return Verdict("stopped", self.d, self.probes_used, self.consecutive_failures, self.stopped_reason)

    def _halve_d(self) -> None:
        idx = D_STEPS.index(self.d) if self.d in D_STEPS else 0
        if idx + 1 < len(D_STEPS):
            self.d = D_STEPS[idx + 1]


# ----------------------------------------------------------------------
# 4. 选轮
# ----------------------------------------------------------------------


def dual_bound_count(
    rounds: list[dict[str, float | int]],
    *,
    m0: float,
    q0: float,
    rho: float = DEFAULT_RHO,
) -> int:
    """双下界计数：零饱和 ∧ M≥ρM₀ ∧ Q≥ρQ₀ 的轮数（不含 SNR，供敏感性并列）。"""
    return sum(
        1
        for r in rounds
        if int(r["saturated_px"]) == 0
        and float(r["core_mean_bgsub"]) >= rho * float(m0)
        and float(r["box_excess"]) >= rho * float(q0)
    )


def select_round(
    rounds: list[dict[str, float | int]],
    *,
    m0: float,
    q0: float,
    rho: float = DEFAULT_RHO,
    snr_gate: float = SNR_GATE,
    pearson_gate: float = PEARSON_GATE,
    cv_gate: float = CV_GATE,
    ee_gate: float = EE_GATE,
) -> tuple[list[tuple[int, float]], list[int]]:
    """选轮。

    rounds 为逐轮指标字典，键须含 round、saturated_px、core_mean_bgsub、
    box_excess、roi_snr、target_pearson_roi、core_cv_bgsub、ee_window、
    composite_score。候选 = 零饱和 ∧ SNR≥10 ∧ M≥ρM₀ ∧ Q≥ρQ₀；
    在候选中优先原全部单帧条件（Pearson/CV/EE 下界与零饱和），
    再按原分降序、轮次升序。

    返回 (选轮结果, 候选轮号列表)；无候选返回 ([], [])。候选仅供诊断，
    未全达标的候选不能替代交错复测。
    """
    cands = sorted(
        int(r["round"])
        for r in rounds
        if int(r["saturated_px"]) == 0
        and float(r["roi_snr"]) >= snr_gate
        and float(r["core_mean_bgsub"]) >= rho * float(m0)
        and float(r["box_excess"]) >= rho * float(q0)
    )
    by_round = {int(r["round"]): r for r in rounds}
    full: list[tuple[int, float]] = []
    for rid in cands:
        row = by_round[rid]
        score = float(row["composite_score"])
        if not (
            float(row["target_pearson_roi"]) >= pearson_gate
            and float(row["core_cv_bgsub"]) <= cv_gate
            and float(row["ee_window"]) >= ee_gate
        ):
            continue
        full.append((rid, score))
    full.sort(key=lambda item: (-item[1], item[0]))
    return full, cands
