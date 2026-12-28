"""保光量迭代离线逻辑与历史回放的定向测试（纯离线，不需要硬件）。

覆盖：
1. 保光损失 L光 与解析梯度（含数值梯度对照、λ/ρ 敏感性、分母非正）；
2. 反馈阻尼 h、学习率、振幅因子与归一化；
3. 试探与回退状态机（d 减半、三次失败停、8 次预算、饱和硬停、
   缺帧不可观测、参考无效）；
4. 选轮规则（候选门槛、原单帧条件优先、原分降序、轮次升序、空返回）；
5. 历史 16 帧回放与 record.json / signals.csv 一致性、A/B 并列判定、
   均匀度门与 8 轮独立筛选敏感性。

运行（仓库根目录）：
.venv\\Scripts\\python.exe -m pytest <本文件> -c NUL --noconftest -p no:cacheprovider -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LANE_OUT = Path(__file__).resolve().parent
REPO_ROOT = LANE_OUT.parents[4]
for _p in (str(LANE_OUT), str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from light_retention_logic import (  # noqa: E402
    LightRetentionRollback,
    damped_amplitude_factors,
    dual_bound_count,
    feedback_damping,
    light_retention_loss_and_grad,
    select_round,
    square_normalize_target,
)
from replay_offline_verify import (  # noqa: E402
    HISTORY_DEFAULT,
    RHO_SWEEP,
    SIGNALS_DEFAULT,
    TOLERANCES,
    ReplayResult,
    _consistency_ok,
    run_replay,
)


# ----------------------------------------------------------------------
# 1. 保光损失与梯度
# ----------------------------------------------------------------------


def _small_problem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    shape = (10, 12)
    j0 = rng.uniform(0.5, 2.0, size=shape)
    j = 0.5 * j0  # u = v = 0.5
    core = np.zeros(shape, dtype=bool)
    core[2:6, 3:8] = True
    support = np.zeros(shape, dtype=bool)
    support[1:9, 1:11] = True
    return j, j0, core, support


def test_light_loss_formula_and_gradient_matches_numeric() -> None:
    j, j0, core, support = _small_problem()
    loss, u, v, grad, valid = light_retention_loss_and_grad(
        j, j0, core, support, rho=0.9, lam=1.0
    )
    assert valid is True
    assert u == pytest.approx(0.5, rel=1e-12)
    assert v == pytest.approx(0.5, rel=1e-12)
    assert loss == pytest.approx(1.0 * (0.4**2 + 0.4**2), rel=1e-12)

    # 解析梯度与逐像素中心差分对照
    eps = 1e-5
    num = np.zeros_like(j)
    for r in range(j.shape[0]):
        for c in range(j.shape[1]):
            jp = j.copy()
            jm = j.copy()
            jp[r, c] += eps
            jm[r, c] -= eps
            lp = light_retention_loss_and_grad(jp, j0, core, support, rho=0.9, lam=1.0)[0]
            lm = light_retention_loss_and_grad(jm, j0, core, support, rho=0.9, lam=1.0)[0]
            num[r, c] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(grad, num, rtol=1e-4, atol=1e-8)


def test_light_loss_gradient_formula_explicit() -> None:
    j, j0, core, support = _small_problem()
    rho, lam = 0.9, 2.5
    loss, u, v, grad, valid = light_retention_loss_and_grad(
        j, j0, core, support, rho=rho, lam=lam
    )
    assert valid
    assert loss == pytest.approx(lam * ((rho - u) ** 2 + (rho - v) ** 2))
    sum_c = float(j0[core].sum())
    sum_s = float(j0[support].sum())
    expected = np.zeros_like(j)
    expected[core] -= 2.0 * lam * (rho - u) / sum_c
    expected[support] -= 2.0 * lam * (rho - v) / sum_s
    np.testing.assert_allclose(grad, expected, rtol=1e-12, atol=1e-15)
    assert grad[~support].max() == 0.0 and grad[~support].min() == 0.0


def test_light_loss_zero_when_retention_met() -> None:
    j, j0, core, support = _small_problem()
    loss, u, v, grad, valid = light_retention_loss_and_grad(
        j0, j0, core, support, rho=0.9, lam=1.0
    )
    assert valid
    assert (u, v) == pytest.approx((1.0, 1.0))
    assert loss == 0.0
    assert np.all(grad == 0.0)


def test_light_loss_lambda_scaling_and_rho_monotonic() -> None:
    j, j0, core, support = _small_problem()
    l1 = light_retention_loss_and_grad(j, j0, core, support, rho=0.9, lam=1.0)
    l4 = light_retention_loss_and_grad(j, j0, core, support, rho=0.9, lam=4.0)
    l0 = light_retention_loss_and_grad(j, j0, core, support, rho=0.9, lam=0.0)
    assert l4[0] == pytest.approx(4.0 * l1[0])
    np.testing.assert_allclose(l4[3], 4.0 * l1[3])
    assert l0[0] == 0.0 and np.all(l0[3] == 0.0)
    losses = [
        light_retention_loss_and_grad(j, j0, core, support, rho=rho, lam=1.0)[0]
        for rho in RHO_SWEEP
    ]
    assert losses == sorted(losses) and losses[0] < losses[-1]


def test_light_loss_invalid_denominator_and_shape() -> None:
    j, j0, core, support = _small_problem()
    j0_bad = j0.copy()
    j0_bad[core] = 0.0
    loss, _u, _v, grad, valid = light_retention_loss_and_grad(
        j, j0_bad, core, support, rho=0.9, lam=1.0
    )
    assert valid is False and loss == 0.0 and np.all(grad == 0.0)
    with pytest.raises(ValueError):
        light_retention_loss_and_grad(j, j0[:5], core, support)


# ----------------------------------------------------------------------
# 2. 实测反馈阻尼
# ----------------------------------------------------------------------


def test_feedback_damping_h_and_lr() -> None:
    h, lr, ok = feedback_damping(150.0, 100.0, 1500.0, 1000.0)
    assert ok and h == pytest.approx(1.0) and lr == pytest.approx(0.35)
    h, lr, ok = feedback_damping(75.0, 100.0, 1200.0, 1000.0)
    assert ok and h == pytest.approx(0.75) and lr == pytest.approx(0.35 * 0.75)
    h, lr, ok = feedback_damping(200.0, 100.0, 500.0, 1000.0)
    assert ok and h == pytest.approx(0.5) and lr == pytest.approx(0.35 * 0.5)
    h, lr, ok = feedback_damping(75.0, 100.0, 1200.0, 1000.0, d=0.5)
    assert ok and lr == pytest.approx(0.35 * 0.75 * 0.5)
    h, lr, ok = feedback_damping(75.0, 100.0, 1200.0, 1000.0, d=0.25)
    assert ok and lr == pytest.approx(0.35 * 0.75 * 0.25)


@pytest.mark.parametrize(
    "m,m0,q,q0",
    [
        (10.0, None, 10.0, 10.0),
        (10.0, 10.0, None, 10.0),
        (10.0, 0.0, 10.0, 10.0),
        (10.0, 10.0, 10.0, 0.0),
        (0.0, 10.0, 10.0, 10.0),
        (-1.0, 10.0, 10.0, 10.0),
    ],
)
def test_feedback_damping_invalid_reference_or_nonpositive_h(
    m: float, m0: float | None, q: float, q0: float | None
) -> None:
    h, lr, ok = feedback_damping(m, m0, q, q0)
    assert ok is False and lr == 0.0 and h <= 0.0


def test_damped_amplitude_factors_and_normalization() -> None:
    support = np.zeros((2, 3), dtype=bool)
    support[0, :2] = True
    r = np.array([[0.10, 1.00, 3.00], [0.55, 1.80, 0.80]])
    f = damped_amplitude_factors(r, support, h=1.0, d=1.0)
    assert f[0, 0] == pytest.approx(0.55**0.58)
    assert f[0, 1] == pytest.approx(1.0)
    for cell in ((0, 2), (1, 0), (1, 1), (1, 2)):
        assert f[cell] == pytest.approx(0.75)

    f_half = damped_amplitude_factors(r, support, h=0.5, d=0.5)
    assert f_half[0, 0] == pytest.approx(0.55 ** (0.58 * 0.25))
    assert f_half[0, 2] == pytest.approx(0.75**0.25)

    eff = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    tsum = float(eff[support].sum())
    new_t = square_normalize_target(eff, f, support, target_support_sum=tsum)
    assert float(new_t[support].sum()) == pytest.approx(tsum, rel=1e-12)
    raw = eff * f * f
    np.testing.assert_allclose(new_t, raw * (tsum / raw[support].sum()))


# ----------------------------------------------------------------------
# 3. 试探与回退状态机
# ----------------------------------------------------------------------


def _rollback(**kwargs: float) -> LightRetentionRollback:
    opts: dict[str, float] = {"rho": 0.9, "m0": 100.0, "q0": 1000.0, "snr_gate": 10.0}
    opts.update(kwargs)
    return LightRetentionRollback(**opts)  # type: ignore[arg-type]


def test_rollback_accept_boundary_and_reset() -> None:
    sm = _rollback()
    v = sm.trial(m=90.0, q=900.0, snr=10.0)
    assert v.decision == "accepted" and v.reason == "accepted"
    assert sm.d == 1.0 and sm.consecutive_failures == 0 and sm.probes_used == 1

    assert sm.trial(m=89.99, q=900.0, snr=20.0).decision == "rejected"
    assert sm.d == 0.5 and sm.consecutive_failures == 1
    v_acc = sm.trial(m=100.0, q=1000.0, snr=20.0)
    assert v_acc.decision == "accepted"
    assert sm.d == 1.0 and sm.consecutive_failures == 0 and sm.probes_used == 3


@pytest.mark.parametrize(
    "m,q,snr",
    [(90.0, 899.9, 20.0), (90.0, 1000.0, 9.999), (89.0, 900.0, 20.0)],
)
def test_rollback_rejects_each_condition(m: float, q: float, snr: float) -> None:
    sm = _rollback()
    v = sm.trial(m=m, q=q, snr=snr)
    assert v.decision == "rejected" and v.reason == "rejected"
    assert sm.d == 0.5 and sm.consecutive_failures == 1


def test_rollback_three_consecutive_failures_stop() -> None:
    sm = _rollback()
    v1 = sm.trial(m=10.0, q=10.0, snr=1.0)
    v2 = sm.trial(m=10.0, q=10.0, snr=1.0)
    v3 = sm.trial(m=10.0, q=10.0, snr=1.0)
    assert v1.d == 0.5 and v2.d == 0.25 and v3.d == 0.25
    assert v3.reason == "three_failures_stopped"
    assert sm.stopped_reason == "three_failures_stopped"
    assert sm.probes_used == 3
    pre = sm.propose()
    assert pre is not None and pre.decision == "stopped"
    again = sm.trial(m=100.0, q=1000.0, snr=99.0)
    assert again.decision == "stopped" and sm.probes_used == 3


def test_rollback_budget_counts_rejections_and_accepts() -> None:
    sm = _rollback()
    for i in range(8):
        if i % 2 == 0:
            v = sm.trial(m=1.0, q=1.0, snr=1.0)
            assert v.decision == "rejected"
        else:
            v = sm.trial(m=100.0, q=1000.0, snr=20.0)
            assert v.decision == "accepted"
    assert sm.probes_used == 8
    assert sm.stopped_reason == "budget_exhausted"
    assert sm.propose() is not None

    sm2 = _rollback()
    last = None
    for _ in range(7):
        last = sm2.trial(m=100.0, q=1000.0, snr=20.0)
        assert last.decision == "accepted"
    last = sm2.trial(m=1.0, q=1.0, snr=1.0)
    assert last is not None and last.decision == "rejected"
    assert last.reason == "budget_exhausted"
    assert sm2.probes_used == 8 and sm2.stopped_reason == "budget_exhausted"


def test_rollback_saturation_hard_stop() -> None:
    sm = _rollback()
    v = sm.trial(saturated=True)
    assert v.decision == "hard_stop_saturation"
    assert sm.stopped_reason == "saturation_hard_stop"
    assert sm.probes_used == 1
    v2 = sm.trial(m=100.0, q=1000.0, snr=20.0)
    assert v2.decision == "stopped" and sm.probes_used == 1


def test_rollback_unobservable_does_not_consume_budget() -> None:
    sm = _rollback()
    v = sm.trial(observable=False)
    assert v.decision == "unobservable" and v.reason == "trajectory_unobservable"
    assert sm.stopped_reason == "trajectory_unobservable"
    assert sm.probes_used == 0
    v2 = sm.trial(m=100.0, q=1000.0, snr=20.0)
    assert v2.decision == "stopped" and sm.probes_used == 0


def test_rollback_reference_invalid_and_ctor_validation() -> None:
    sm = _rollback()
    v = sm.reference_invalid()
    assert v.decision == "stopped" and sm.stopped_reason == "reference_invalid"
    assert sm.probes_used == 0
    with pytest.raises(ValueError):
        LightRetentionRollback(m0=100.0, q0=1000.0, max_probes=0)
    with pytest.raises(ValueError):
        LightRetentionRollback(m0=100.0, q0=1000.0, max_consecutive_failures=0)


# ----------------------------------------------------------------------
# 4. 选轮
# ----------------------------------------------------------------------


def _round_row(
    rid: int,
    score: float,
    *,
    pearson: float = 0.90,
    cv: float = 0.20,
    ee: float = 0.50,
    snr: float = 20.0,
    m: float = 95.0,
    q: float = 950.0,
    sat: int = 0,
) -> dict[str, float | int]:
    return {
        "round": rid,
        "saturated_px": sat,
        "core_mean_bgsub": m,
        "box_excess": q,
        "roi_snr": snr,
        "target_pearson_roi": pearson,
        "core_cv_bgsub": cv,
        "ee_window": ee,
        "composite_score": score,
    }


def test_select_round_prefers_full_single_frame_condition() -> None:
    rows = [
        _round_row(0, 2.0, cv=0.40),  # 原分更高但 CV 超限
        _round_row(1, 1.5, cv=0.30),
    ]
    selected, candidates = select_round(rows, m0=100.0, q0=1000.0, rho=0.9)
    assert candidates == [0, 1]
    assert selected == [(1, 1.5)]


def test_select_round_sort_by_score_desc_then_round_asc() -> None:
    rows = [
        _round_row(2, 1.7),
        _round_row(1, 1.7),
        _round_row(0, 1.9),
    ]
    selected, _ = select_round(rows, m0=100.0, q0=1000.0, rho=0.9)
    assert [r for r, _ in selected] == [0, 1, 2]


def test_select_round_candidate_filters_and_empty() -> None:
    rows = [
        _round_row(0, 1.0, snr=9.9),
        _round_row(1, 1.0, m=89.0),
        _round_row(2, 1.0, q=899.0),
        _round_row(3, 1.0, sat=1),
        _round_row(4, 1.0, pearson=0.70),  # 候选但单帧条件不全
    ]
    selected, candidates = select_round(rows, m0=100.0, q0=1000.0, rho=0.9)
    assert candidates == [4]
    assert selected == []
    assert select_round(rows[:4], m0=100.0, q0=1000.0, rho=0.9) == ([], [])


def test_dual_bound_count_ignores_snr() -> None:
    rows = [
        _round_row(0, 1.0, snr=1.0, m=90.0, q=900.0),
        _round_row(1, 1.0, snr=1.0, m=89.0, q=900.0),
        _round_row(2, 1.0, snr=99.0, m=100.0, q=1000.0, sat=1),
    ]
    assert dual_bound_count(rows, m0=100.0, q0=1000.0, rho=0.9) == 1
    assert dual_bound_count(rows, m0=100.0, q0=1000.0, rho=0.6) == 2


# ----------------------------------------------------------------------
# 5. 历史 16 帧回放
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def replay() -> ReplayResult:
    if not (HISTORY_DEFAULT / "record.json").exists():
        pytest.skip(f"历史记录缺失: {HISTORY_DEFAULT}")
    return run_replay(HISTORY_DEFAULT, SIGNALS_DEFAULT)


def test_replay_labels_roles_and_order(replay: ReplayResult) -> None:
    assert len(replay.labels) == 16
    roles = list(replay.roles.values())
    assert roles.count("align") == 1
    assert roles.count("open_baseline") == 1
    assert roles.count("closed_round") == 8
    assert roles.count("abba_open") == 3
    assert roles.count("abba_closed") == 3
    assert replay.gates["b_labels"] == [
        "abba_h75_B1",
        "abba_h75_B2",
        "abba_h75_B5",
    ]


def test_replay_matches_record_and_signals(replay: ReplayResult) -> None:
    assert _consistency_ok(replay)
    for fld in (
        "target_pearson_roi",
        "core_cv_bgsub",
        "ee_window",
        "roi_snr",
        "core_mean_bgsub",
        "rel_l2",
    ):
        assert replay.max_abs[fld] <= TOLERANCES[fld]
    assert replay.max_abs["peak"] == 0.0
    assert replay.max_abs["saturated_px"] == 0.0
    assert replay.max_abs["cv_drop_ratio"] <= TOLERANCES["cv_drop_ratio"]
    # 开环初值与记录一致
    assert replay.metrics["open_h75"]["core_mean_bgsub"] == pytest.approx(
        15.4735, abs=TOLERANCES["core_mean_bgsub"]
    )
    assert replay.metrics["open_h75"]["roi_snr"] == pytest.approx(
        10.4367, abs=TOLERANCES["roi_snr"]
    )


def test_replay_means_gates_match_record(replay: ReplayResult) -> None:
    assert replay.means["a"]["core_cv_bgsub"] == pytest.approx(0.7315, abs=5e-4)
    assert replay.means["b"]["core_cv_bgsub"] == pytest.approx(0.3988, abs=5e-4)
    assert replay.gates["cv_drop"] == pytest.approx(0.454906, abs=1e-6)
    assert replay.gates["shaping_gate"] is False
    assert replay.gates["uniformity_gate"] is True
    rec = replay.gates["record"]
    assert rec["shaping_gate"] is False
    assert rec["uniformity_gate"] is True
    assert rec["tier_pass"] is False
    assert rec["zero_saturated"] is True
    # 全幅无饱和，B 帧逐帧均未达冻结成形门
    assert not any(replay.full_saturated.values())
    for label in replay.gates["b_labels"]:
        assert replay.passes_frozen[label] is False


def test_replay_best_round_matches_closed_best(replay: ReplayResult) -> None:
    best = replay.best_round
    assert best["round"] == 3
    assert best["matches_closed_best"] is True
    assert best["core_mean"] == pytest.approx(9.403, abs=5e-4)
    assert best["roi_snr"] == pytest.approx(6.3422, abs=5e-4)
    assert best["composite"] > 1.82


def test_replay_rho_sweep_sensitivity(replay: ReplayResult) -> None:
    expected_counts = {0.60: 4, 0.75: 2, 0.90: 0, 0.95: 0}
    assert set(replay.per_rho) == set(RHO_SWEEP)
    for rho, count in expected_counts.items():
        entry = replay.per_rho[rho]
        assert entry["dual_bound_count"] == count
        assert entry["candidates"] == []
        assert entry["selected"] == []
        # 历史第 0 轮即被拒收；回退后无新相位实测帧 → 轨迹不可观测
        assert entry["verdicts"] == ["rej", "unobs"]


def test_replay_diagnostics_roles_and_verdicts(replay: ReplayResult) -> None:
    rows = {r["label"]: r for r in replay.diagnostics_rows}
    assert len(rows) == 16
    for label, row in rows.items():
        for tag in ("gate060", "gate075", "gate090", "gate095"):
            if replay.roles[label] == "closed_round":
                assert isinstance(row[tag], bool)
            else:
                assert row[tag] == "na"
        if replay.roles[label] != "closed_round":
            assert row["verdict090"] == "na"
    assert rows["closed_h75_r0"]["verdict090"] == "rej"
    assert rows["closed_h75_r1"]["verdict090"] == "unobs"
    assert rows["closed_h75_r0"]["gate090"] is False
    assert rows["open_h75"]["h_diag"] == pytest.approx(1.0, abs=1e-4)
    assert math.isfinite(rows["abba_h75_B1"]["m_ratio"])
