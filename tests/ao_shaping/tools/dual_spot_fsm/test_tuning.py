"""dual_spot_fsm 自动 PID 整定的离线测试。

覆盖：已知 FOPDT 的理论整定公式、噪声 / 采样率鲁棒性、继电交叉验证、
``tune`` CLI 与模拟相机 + 假串口全链路注入。所有用例都不访问硬件；
实验设备整定接口仅留一个 ``@pytest.mark.hardware`` 占位用例（默认跳过）。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ao_shaping.tools.dual_spot_fsm.__main__ import (
    main,
    run_tuning,
    run_tuning_full_chain,
)
from ao_shaping.tools.dual_spot_fsm.tuning import (
    ALL_TUNING_METHODS,
    RELAY_TUNING_METHODS,
    TUNING_METHODS,
    amigo,
    cohen_coon,
    fit_fopdt,
    fit_fopdt_detailed,
    imc,
    list_methods,
    simc,
    simulate_fopdt,
    simulate_relay_fopdt,
    stability_margins,
    tune_from_relay,
    tune_from_step_response,
    tyreus_luyben,
    ziegler_nichols,
    ziegler_nichols_closed,
)

# K=-0.5, τ=1.0, θ=0.2 的解析整定值（标准 Kp/Ti/Td，再换算成增量式 P/I/D）。
# SIMC / IMC 默认旋钮 τc=θ、λ=θ。
_K, _TAU, _THETA = -0.5, 1.0, 0.2
_EXPECTED_PID = {
    "ziegler_nichols": (-12.0, -30.0, -1.2),
    "cohen_coon": (-13.833333, -30.416667, -0.954128),
    "amigo": (-4.9, -8.352941, -0.462264),
    "simc": (-5.0, -5.0, -0.454545),
    "imc": (-5.5, -5.0, -0.5),
}


def _assert_pid(actual, expected: tuple[float, float, float], rel: float = 1e-3) -> None:
    for got, want in zip((actual.p, actual.i, actual.d), expected, strict=True):
        assert got == pytest.approx(want, rel=rel)


def test_fit_fopdt_recovers_known_plant() -> None:
    """无噪声阶跃响应应把 FOPDT 三参数恢复到真值附近。"""
    times = np.arange(0.0, 6.0, 0.005)
    step_time = 1.0
    response = simulate_fopdt(
        times, _K, _TAU, _THETA, 100.0, step_time=step_time
    )
    fit = fit_fopdt_detailed(times, response, 100.0, step_time=step_time)

    assert fit.k == pytest.approx(_K, rel=0.02)
    assert fit.tau == pytest.approx(_TAU, rel=0.03)
    assert fit.theta == pytest.approx(_THETA, abs=0.01)
    assert fit.residual < 0.01
    assert fit.n_samples == times.size

    k, tau, theta = fit_fopdt(times, response, 100.0, step_time=step_time)
    assert (k, tau, theta) == pytest.approx((fit.k, fit.tau, fit.theta))


@pytest.mark.parametrize("method", TUNING_METHODS)
def test_tuning_formulas_match_reference(method: str) -> None:
    """三种经典公式按带符号 K 换算为增量式 PID，数值对齐解析解。"""
    kp, ti, td = {
        "ziegler_nichols": ziegler_nichols,
        "cohen_coon": cohen_coon,
        "amigo": amigo,
        "simc": simc,
        "imc": imc,
    }[method](_K, _TAU, _THETA)
    expected_kp, expected_ti, expected_td = {
        "ziegler_nichols": (1.2 * _TAU / (_K * _THETA), 2 * _THETA, 0.5 * _THETA),
        "cohen_coon": (
            (1 / _K) * (_TAU / _THETA) * (4 / 3 + _THETA / (4 * _TAU)),
            _THETA * (32 + 6 * _THETA / _TAU) / (13 + 8 * _THETA / _TAU),
            4 * _THETA / (11 + 2 * _THETA / _TAU),
        ),
        "amigo": (
            (1 / _K) * (0.2 + 0.45 * _TAU / _THETA),
            (0.4 * _THETA + 0.8 * _TAU) / (_THETA + 0.1 * _TAU) * _THETA,
            0.5 * _THETA * _TAU / (0.3 * _THETA + _TAU),
        ),
        "simc": (
            _TAU / (_K * (2 * _THETA)),
            min(_TAU, 4 * (2 * _THETA)),
            _TAU * _THETA / (2 * _TAU + _THETA),
        ),
        "imc": (
            (2 * _TAU + _THETA) / (2 * _K * (2 * _THETA)),
            _TAU + _THETA / 2.0,
            _TAU * _THETA / (2 * _TAU + _THETA),
        ),
    }[method]
    assert (kp, ti, td) == pytest.approx(
        (expected_kp, expected_ti, expected_td), rel=1e-12
    )

    times = np.arange(0.0, 6.0, 0.005)
    step_time = 1.0
    response = simulate_fopdt(
        times, _K, _TAU, _THETA, 100.0, step_time=step_time
    )
    fitted = tune_from_step_response(
        times, response, 100.0, method=method, step_time=step_time
    )
    assert fitted.method == method
    assert fitted.source == "step"
    _assert_pid(fitted, _EXPECTED_PID[method], rel=0.03)


@pytest.mark.parametrize(
    ("fps", "noise_std", "seed"),
    [(200.0, 0.0, 0), (100.0, 0.0, 1), (200.0, 1.0, 3), (500.0, 2.0, 11)],
)
def test_fit_robust_to_noise_and_sample_rate(
    fps: float, noise_std: float, seed: int
) -> None:
    """噪声与采样率变化下 FOPDT 参数仍稳定，整定符号保持为负。"""
    out = run_tuning(
        k=-0.5,
        tau=0.5,
        theta=0.05,
        fps=fps,
        noise_std=noise_std,
        seed=seed,
    )
    fit = out["fit"]
    assert fit["k"] == pytest.approx(-0.5, rel=0.05)
    assert fit["tau"] == pytest.approx(0.5, rel=0.1)
    assert abs(fit["theta"] - 0.05) < 0.02
    assert fit["residual"] < 0.06
    assert fit["dt"] == pytest.approx(1.0 / fps)
    for pid in out["tunings"].values():
        assert pid.p < 0.0  # K<0 的对象整定出负 P，与 command += P*error 一致


def test_relay_cross_check() -> None:
    """继电反馈给出与开环同号的临界增益与 ZN 闭环整定。"""
    times = np.arange(0.0, 8.0, 0.002)
    y, u = simulate_relay_fopdt(
        times, -0.5, 0.5, 0.05, 100.0, relay_sign=1.0
    )
    assert set(np.unique(u)) <= {-100.0, 100.0}
    tuned = tune_from_relay(times, y, 100.0, relay_sign=1.0)
    assert tuned.source == "relay"
    assert tuned.method == "ziegler_nichols_relay"
    assert tuned.ku is not None and tuned.ku < 0.0
    assert tuned.tu is not None and 0.0 < tuned.tu < 1.0
    assert tuned.p < 0.0
    assert tuned.i == pytest.approx(tuned.p / (tuned.tu / 2.0))
    assert tuned.d == pytest.approx(tuned.p * (tuned.tu / 8.0))

    # Tyreus-Luyben：|Kp| 约为 ZN 的一半、Ti 更长，公式解析对齐。
    tuned_tl = tune_from_relay(
        times, y, 100.0, relay_sign=1.0, method="tyreus_luyben"
    )
    assert tuned_tl.source == "relay"
    assert tuned_tl.method == "tyreus_luyben_relay"
    assert tuned_tl.ku == pytest.approx(tuned.ku)
    assert tuned_tl.p == pytest.approx(tuned.ku / 3.2)
    assert tuned_tl.i == pytest.approx(tuned_tl.p / (2.2 * tuned_tl.tu))
    assert tuned_tl.d == pytest.approx(tuned_tl.p * (tuned_tl.tu / 6.3))
    assert tuned_tl.p > tuned.p  # 负值，TL 的 Kp 更接近 0（更保守）


def test_simc_tau_c_is_robustness_knob() -> None:
    """SIMC 的 τc 越大，|Kp| 越小、闭环越保守。"""
    base = simc(_K, _TAU, _THETA)
    aggressive = simc(_K, _TAU, _THETA, tau_c=_THETA / 4.0)
    conservative = simc(_K, _TAU, _THETA, tau_c=4.0 * _THETA)
    assert abs(aggressive[0]) > abs(base[0]) > abs(conservative[0])
    # Ti = min(τ, 4(τc+θ))；τ=1.0 时该范围始终取 τ，保持 1.0。
    assert conservative[1] == pytest.approx(_TAU)
    # τ 足够大时 Ti 由 4(τc+θ) 截断：τ=4.0、τc=θ → Ti=min(4, 4·0.4)=1.6。
    _, ti_big, _ = simc(_K, 4.0, _THETA, tau_c=_THETA)
    assert ti_big == pytest.approx(4.0 * (2 * _THETA))


def test_imc_lambda_is_robustness_knob() -> None:
    """IMC 的 λ 越大，|Kp| 越小、闭环越保守；Ti/Td 与 λ 无关。"""
    base = imc(_K, _TAU, _THETA)
    aggressive = imc(_K, _TAU, _THETA, lambda_=_THETA / 4.0)
    conservative = imc(_K, _TAU, _THETA, lambda_=4.0 * _THETA)
    assert abs(aggressive[0]) > abs(base[0]) > abs(conservative[0])
    assert aggressive[1] == pytest.approx(base[1])
    assert aggressive[2] == pytest.approx(base[2])


def test_tyreus_luyben_closed_formula() -> None:
    """Tyreus-Luyben 闭环公式解析对齐，且比 ZN 更保守。"""
    ku, tu = -8.0, 0.5
    kp, ti, td = tyreus_luyben(ku, tu)
    assert kp == pytest.approx(ku / 3.2)
    assert ti == pytest.approx(2.2 * tu)
    assert td == pytest.approx(tu / 6.3)
    zn_kp, _, _ = ziegler_nichols_closed(ku, tu)
    assert abs(kp) < abs(zn_kp)


def test_list_methods_registry_complete() -> None:
    """注册表覆盖全部 5 个阶跃 + 2 个继电方法，且元信息一致。"""
    specs = list_methods()
    assert len(specs) == 7
    names = {spec.name for spec in specs}
    assert names == set(ALL_TUNING_METHODS)
    step_names = {spec.name for spec in specs if spec.source == "step"}
    relay_names = {spec.name for spec in specs if spec.source == "relay"}
    assert step_names == set(TUNING_METHODS)
    assert relay_names == set(RELAY_TUNING_METHODS)
    assert "simc" in step_names and "imc" in step_names
    assert "tyreus_luyben" in relay_names
    for spec in specs:
        assert spec.description  # 非空中文说明


def test_invalid_method_raises_value_error() -> None:
    """非法公式名对阶跃与继电路径都抛 ValueError。"""
    times = np.arange(0.0, 6.0, 0.005)
    response = simulate_fopdt(times, _K, _TAU, _THETA, 100.0, step_time=1.0)
    with pytest.raises(ValueError, match="未知阶跃整定公式"):
        tune_from_step_response(times, response, 100.0, method="bogus")
    y_relay, _ = simulate_relay_fopdt(times, _K, _TAU, _THETA, 100.0)
    with pytest.raises(ValueError, match="未知继电整定公式"):
        tune_from_relay(times, y_relay, 100.0, method="bogus")


def test_stability_margins_sane_for_simc() -> None:
    """SIMC 默认 τc=θ 给出的连续域裕度为正（稳定）。"""
    kp, ti, td = simc(_K, _TAU, _THETA)
    margins = stability_margins(_K, _TAU, _THETA, kp, ti, td)
    assert margins["pm_deg"] > 30.0
    assert margins["gm_db"] > 3.0
    assert math.isfinite(margins["gain_crossover_rad_s"])


def test_offline_cli_and_full_chain(capsys: pytest.CaptureFixture[str]) -> None:
    """``tune`` CLI 走通数字仿真 + 继电 + 全链路注入，且不访问硬件。"""
    code = main(
        [
            "tune",
            "--relay",
            "--full-chain",
            "--method",
            "cohen_coon",
            "--cameras",
            "1",
            "--frames",
            "8",
            "--hardware",
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "offline digital FOPDT" in text
    assert "预留参数" in text
    assert "cohen_coon" in text
    assert "全链路注入" in text

    tuning = run_tuning(relay=True, duration=2.0)
    chain = run_tuning_full_chain(
        tuning, method="amigo", cameras=1, frames=8, width=120
    )
    assert chain["method"] == "amigo"
    assert chain["done"] >= 8
    assert chain["commands"] > 0
    assert chain["sent_frames"] > 0
    assert chain["warnings"] == []


def test_cli_list_methods(capsys: pytest.CaptureFixture[str]) -> None:
    """``tune --list-methods`` 列出全部方法并以退出码 0 结束。"""
    code = main(["tune", "--list-methods"])
    assert code == 0
    text = capsys.readouterr().out
    assert "=== 可用整定方法" in text
    for name in ("ziegler_nichols", "cohen_coon", "amigo", "simc", "imc",
                 "ziegler_nichols_relay", "tyreus_luyben"):
        assert name in text


@pytest.mark.hardware
def test_hardware_tuning_reserved() -> None:
    """实验设备整定接口占位：当前版本只做离线整定，显式跳过且绝不碰串口。"""
    pytest.skip("实验设备整定接口保留，当前版本不访问硬件")
