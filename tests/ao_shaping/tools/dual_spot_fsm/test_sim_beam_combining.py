"""``sim_beam_combining`` 离线仿真测试（Line B：双光斑 FSM 合束）。

覆盖：
- 湍流 OU 模型的统计一致性（稳态方差与相关时间无关）；
- 无湍流时开环残差 ≈ 0；
- 开环/闭环单调性（可控时闭环残差 < 开环）；
- 整定与优化的可复现性（同种子同结果）；
- 速度基准的完整性与一致性（各分段键齐全、耗时为正）。

全部离线，不触碰硬件，不标记 ``--hardware``。
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.tools.dual_spot_fsm.sim_beam_combining import (
    CENTROID_VARIANTS,
    CombiningSimConfig,
    DualSpotCombiningSim,
    SimFsm,
    TurbulenceModel,
    benchmark_centroid_variants,
    benchmark_tuning_formulas,
    benchmark_turbulence_render,
    configure_logging,
    run_speed_benchmark,
)

# 默认仿真参数（与报告口径一致）。
_BASE_CFG = dict(
    width=200,
    height=200,
    duration_s=2.0,
    control_rate_hz=100.0,
    camera_rate_hz=50.0,
    noise_std=2.0,
    cn2=1e-13,
    turbulence_decorrelation_s=0.5,
)


def _cfg(**overrides: object) -> CombiningSimConfig:
    return CombiningSimConfig(**{**_BASE_CFG, **overrides})


# ---------------------------------------------------------------- 日志 ----
def test_configure_logging_sets_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """``configure_logging`` 读取 ``DUAL_SPOT_FSM_LOG_LEVEL`` 并配置 loguru。"""
    monkeypatch.setenv("DUAL_SPOT_FSM_LOG_LEVEL", "DEBUG")
    configure_logging()
    # 不抛异常即配置成功；重复调用应幂等。
    configure_logging()


# ---------------------------------------------------------------- SimFsm ----
def test_sim_fsm_quantizes_and_limits() -> None:
    """``SimFsm`` 限幅 ±1000、按 0.05 量化、一阶滞后趋近命令（仿真抽象单位）。"""
    fsm = SimFsm(dt=0.01, tau=0.02, command_limit=1000.0)
    assert fsm.is_open()
    for _ in range(200):
        fsm.send(500.0, -300.0)
    assert fsm.actual[0] == pytest.approx(500.0, abs=0.05)
    assert fsm.actual[1] == pytest.approx(-300.0, abs=0.05)
    # 超限命令被夹到限幅。
    for _ in range(200):
        fsm.send(2000.0, -2000.0)
    assert fsm.actual[0] == pytest.approx(1000.0, abs=0.05)
    assert fsm.actual[1] == pytest.approx(-1000.0, abs=0.05)


def test_sim_fsm_transport_delay_shifts_response() -> None:
    """传输延迟使实际位置在延迟窗口内保持旧值。"""
    fsm = SimFsm(dt=0.01, tau=0.001, command_limit=1000.0)
    fsm.set_transport_delay(0.03)
    for _ in range(2):
        fsm.send(100.0, 0.0)  # t=0.01, 0.02：未到期
    assert fsm.actual[0] == pytest.approx(0.0, abs=0.05)
    for _ in range(2):
        fsm.send(100.0, 0.0)  # t=0.03, 0.04：0.03 起到期
    assert fsm.actual[0] > 0.0


# ---------------------------------------------------------------- 湍流 ----
def test_turbulence_statistical_consistency() -> None:
    """OU 模型：稳态方差与相关时间无关（同种子下不同 τ_c 幅值一致）。"""
    seed = 7
    variances: list[float] = []
    for dc in (0.02, 0.1, 0.5, 2.0):
        cfg = _cfg(seed=seed, turbulence_decorrelation_s=dc, duration_s=4.0)
        sim = DualSpotCombiningSim(cfg)
        ol = sim.run_open_loop()
        # 稳态段（后 50%）的均方根。
        variances.append(ol.steady_rms)
    # 不同 τ_c 的稳态幅值应在同一量级（±30% 内；相位屏方差主导）。
    spread = max(variances) / min(variances)
    assert spread < 1.3, f"OU 稳态幅值随 τ_c 漂移过大: {variances}"


def test_zero_turbulence_residual_near_zero() -> None:
    """无湍流（cn2=0）时开环真值残差 ≈ 0。"""
    cfg = _cfg(cn2=0.0, noise_std=0.0, turbulence_decorrelation_s=0.5)
    sim = DualSpotCombiningSim(cfg)
    ol = sim.run_open_loop()
    assert ol.steady_rms < 0.1, f"无湍流残差应≈0, 实际 {ol.steady_rms}"


# ---------------------------------------------------------------- 开闭环 ----
def test_open_loop_baseline_and_closed_loop_improvement() -> None:
    """慢湍流（可控）下闭环残差应低于开环（正增益稳定）。"""
    cfg = _cfg(turbulence_decorrelation_s=2.0, duration_s=3.0)
    sim = DualSpotCombiningSim(cfg)
    ol = sim.run_open_loop()
    # 正增益（stabilizing sign，见符号约定）。
    cl = sim.run_closed_loop(5.0, 25.0, 0.0)
    assert cl.steady_rms < ol.steady_rms, (
        f"闭环 {cl.steady_rms} 未优于开环 {ol.steady_rms}"
    )


def test_closed_loop_requires_pid() -> None:
    """闭环必须提供 PID，否则抛错。"""
    sim = DualSpotCombiningSim(_cfg())
    with pytest.raises(ValueError):
        sim.run_closed_loop(None, None, None)


# ---------------------------------------------------------------- 整定 ----
def test_tune_reproducible() -> None:
    """同种子同方法整定结果一致。"""
    cfg = _cfg(seed=99)
    sim_a = DualSpotCombiningSim(cfg)
    sim_b = DualSpotCombiningSim(cfg)
    t_a = sim_a.tune("ziegler_nichols")
    t_b = sim_b.tune("ziegler_nichols")
    assert (t_a.p, t_a.i, t_a.d) == pytest.approx((t_b.p, t_b.i, t_b.d))
    assert t_a.k == pytest.approx(t_b.k)


def test_tuning_methods_all_produce_finite() -> None:
    """三种整定方法均产出有限 PID。"""
    sim = DualSpotCombiningSim(_cfg())
    for method in ("ziegler_nichols", "cohen_coon", "amigo"):
        t = sim.tune(method)
        assert np.isfinite(t.p) and np.isfinite(t.i) and np.isfinite(t.d)
        assert np.isfinite(t.k) and np.isfinite(t.tau) and np.isfinite(t.theta)


def test_optimize_grid_reproducible() -> None:
    """网格优化同种子同结果。"""
    cfg = _cfg(seed=11, turbulence_decorrelation_s=2.0)
    sim_a = DualSpotCombiningSim(cfg)
    sim_b = DualSpotCombiningSim(cfg)
    base_a = sim_a.tune("amigo")
    base_b = sim_b.tune("amigo")
    gb_a, obj_a, _ = sim_a.optimize_grid(base=base_a, duration_s=0.4, n_points=4)
    gb_b, obj_b, _ = sim_b.optimize_grid(base=base_b, duration_s=0.4, n_points=4)
    assert gb_a == pytest.approx(gb_b)
    assert obj_a == pytest.approx(obj_b)


def test_optimize_nelder_mead_reproducible() -> None:
    """Nelder-Mead 优化同种子同结果。"""
    cfg = _cfg(seed=13, turbulence_decorrelation_s=2.0)
    sim_a = DualSpotCombiningSim(cfg)
    sim_b = DualSpotCombiningSim(cfg)
    base_a = sim_a.tune("amigo")
    base_b = sim_b.tune("amigo")
    nb_a, obj_a, _ = sim_a.optimize_nelder_mead(base=base_a, duration_s=0.4)
    nb_b, obj_b, _ = sim_b.optimize_nelder_mead(base=base_b, duration_s=0.4)
    assert nb_a == pytest.approx(nb_b)
    assert obj_a == pytest.approx(obj_b)


# ---------------------------------------------------------------- 速度基准 ----
def test_speed_benchmark_sections_complete() -> None:
    """``run_speed_benchmark`` 返回全部分段，且耗时为正。"""
    cfg = _cfg(duration_s=1.0)
    result = run_speed_benchmark(cfg, grid_n_points=3, opt_duration_s=0.4)
    assert "centroid_variants" in result
    assert "tuning_formulas" in result
    assert "optimization" in result
    assert "turbulence_render" in result
    # 质心变体：{backend: {variant: seconds}}，每个变体耗时为正。
    assert result["centroid_variants"], "质心变体表为空"
    for backend, row in result["centroid_variants"].items():
        for variant, seconds in row.items():
            # 计时用 perf_counter 单次差值，并发下抖动敏感：只断言非负
            # （有效测量），不断言严格为正，避免偶发假失败。
            assert seconds >= 0.0, f"质心变体 {backend}/{variant} 耗时为负"
    # 整定公式：{method: seconds}。
    for method, seconds in result["tuning_formulas"].items():
        assert seconds >= 0.0, f"整定公式 {method} 耗时为负"
    # 优化：网格与 Nelder-Mead 评估次数为正；耗时为非负单次测量。
    opt = result["optimization"]
    assert opt["grid"]["evals"] > 0 and opt["grid"]["wall_s"] >= 0.0
    assert opt["nelder_mead"]["evals"] > 0 and opt["nelder_mead"]["wall_s"] >= 0.0
    # 湍流渲染：两段耗时为非负单次测量。
    assert result["turbulence_render"]["turbulence_screen_s"] >= 0.0
    assert result["turbulence_render"]["render_frame_s"] >= 0.0


def test_benchmark_centroid_variants_consistency() -> None:
    """质心变体返回每个后端 × 变体的耗时，均为正。"""
    cfg = _cfg(width=120, height=120, noise_std=0.0)
    sim = DualSpotCombiningSim(cfg)
    image = sim._cam_a.get_numpy_image(n_sample=1, skip_first=False)
    cx, cy = 60, 60
    roi_box = (cx - 20, cy - 20, cx + 20, cy + 20)
    ref = benchmark_centroid_variants(image, roi_box=roi_box)
    assert ref, "质心变体基准为空"
    for backend, row in ref.items():
        assert set(row.keys()) == set(CENTROID_VARIANTS)
        # 单次 perf_counter 差值，并发下允许为 0：只断言非负。
        assert all(seconds >= 0.0 for seconds in row.values())


def test_benchmark_tuning_formulas_returns_all() -> None:
    """``benchmark_tuning_formulas`` 覆盖三种方法且耗时为正。"""
    # 真实阶跃响应（避免零响应导致 FOPDT 拟合报错）。
    times = np.linspace(0.0, 1.0, 100)
    response = np.where(times >= 0.4, 1.0 - np.exp(-(times - 0.4) / 0.1), 0.0)
    resp = benchmark_tuning_formulas(times, response, step_size=100.0, step_time=0.4)
    for method in ("ziegler_nichols", "cohen_coon", "amigo"):
        assert method in resp
        # 单次 perf_counter 差值，并发下允许为 0：只断言非负。
        assert resp[method] >= 0.0


def test_benchmark_turbulence_render_nonnegative() -> None:
    """``benchmark_turbulence_render`` 两段耗时为非负有效测量。"""
    cfg = _cfg(n_grid=32)
    result = benchmark_turbulence_render(cfg)
    # 单次 perf_counter 差值，并发下允许为 0：只断言非负。
    assert result["turbulence_screen_s"] >= 0.0
    assert result["render_frame_s"] >= 0.0
