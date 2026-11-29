"""Fixed-exposure paired decisions with an explicit measured acceptance metric."""
from __future__ import annotations

import math
from collections.abc import Sequence

#: 实测单帧 `measured_score` 标准差: 同相位 3 帧 × 14 相位, dof=28,
#: 会话 `data/debug/closed_loop_timing_20261128_fix_validation` (#254, 2026-11-28)。
MEASURED_SCORE_FRAME_STD = 0.0458

#: 单次配对的最小可分辨效应系数: (z_{α/2}+z_β)·sqrt(2) = (1.96+0.84)·sqrt(2),
#: α=0.05 双侧、power=0.8 的常规组合 —— 对"两组各自取均值再比较"的配对差。
MDE_COEFF = (1.96 + 0.84) * math.sqrt(2.0)


def mde_min_margin(sigma_frame: float = MEASURED_SCORE_FRAME_STD) -> float:
    """配对判据的实测下限: 低于它的 `margin` 等于用噪声做硬币 (#254 行动项)。

    ``MDE_COEFF * sigma`` 在本仓实测 σ 下 = 0.1814…, 与 #254 2026-11-28 评论
    的 MDE(1)=0.1815 一致 (差为舍入)。`paired_decision` 的缺省容差保持 0.0 不
    变 (历史 ABBA 产物的逐位复现钉), 但任何**新**配对验收的 `abs_tol`/
    `auto_accept_margin` 应 ≥ 本值, 且每组 ≥3 轮、同相位 3 帧取均值。
    """
    if sigma_frame <= 0.0:
        raise ValueError("sigma_frame must be positive")
    return MDE_COEFF * float(sigma_frame)


def abba_schedule(pairs: Sequence[tuple[str, str]]) -> list[str]:
    """把若干 (A, B) 对展开成逐对连续的 ``A-B-B-A`` 采集序列。

    每对占用 4 个连续帧位: 两次 A 夹住两次 B, 于是同一对内部的漂移可以用
    :func:`paired_decision` 的 ``drift`` 项度量。序列是纯标签表, 与设备无关。

    Args:
        pairs: ``(a_label, b_label)`` 对列表。

    Returns:
        长度 ``4 * len(pairs)`` 的标签列表, 每对形如 ``[a, b, b, a]``。
    """
    order: list[str] = []
    for a, b in pairs:
        order.extend([a, b, b, a])
    return order


def pair_window(order: Sequence[str], a: str, b: str) -> tuple[int, int, int, int]:
    """在 ``order`` 里定位某一对的连续 ``[a, b, b, a]`` 窗口下标。

    Args:
        order: :func:`abba_schedule` 产出的采集顺序。
        a: 基线标签。
        b: 候选标签。

    Returns:
        ``(i_a1, i_b1, i_b2, i_a2)`` 四个帧位下标, 与 :func:`paired_decision`
        的四个位置参数一一对应。

    Raises:
        RuntimeError: 顺序里找不到该对的连续窗口。
    """
    needle = [a, b, b, a]
    for i in range(len(order) - 3):
        if list(order[i : i + 4]) == needle:
            return (i, i + 1, i + 2, i + 3)
    raise RuntimeError(f"ABBA window {a}/{b} not found in schedule {list(order)}")


def paired_decision(a1, b1, b2, a2, *, metric="loss",
                    rel_tol: float = 0.0, abs_tol: float = 0.0):
    """A-B-B-A 四帧配对判定: 候选均值须领先基线超过 drift + tolerance。

    ``abs_tol`` 的实测下限见 :func:`mde_min_margin` —— 低于 MDE 的容差判据
    不可分辨噪声 (#254 2026-11-28: margin 0 曾把 1.5σ 与 0.13σ 当结论)。
    """
    if metric not in {"loss", "cv"}:
        raise ValueError("acceptance metric must be loss or cv")
    values = [float(row["metrics"]["cv"] if metric == "cv" else row["loss"])
              for row in (a1, b1, b2, a2)]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("nonfinite paired metric")
    if rel_tol < 0 or abs_tol < 0:
        raise ValueError("tolerances must be non-negative")
    baseline = .5*(values[0]+values[3])
    candidate = .5*(values[1]+values[2])
    drift = abs(values[3]-values[0])
    tolerance = max(abs(baseline) * float(rel_tol), float(abs_tol))
    return dict(accept_metric=metric, baseline=baseline, candidate=candidate,
                drift=drift, tolerance=tolerance,
                accepted=candidate < baseline - drift - tolerance)
