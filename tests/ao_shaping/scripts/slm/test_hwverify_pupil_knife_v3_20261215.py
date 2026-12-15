"""离线单元测试：旋转后光瞳中心刀口复测 v3（2026-12-15）。

覆盖：多窗口半宽联合拟合的 R–s 可分离性、测量设计门 G1–G6 的判定、
``--simulate --fast`` 端到端验证（含 s=100 时 G6 如实失败）。纯离线，不接触设备。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v3_20261215.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("hwverify_pupil_knife_v3_20261215", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


v3 = _load_script()

R_PLANT = 262.0
S_PLANT = 30.0
CENTRE_PLANT = (v3.CENTRE_PRIOR[0] + 5.0, v3.CENTRE_PRIOR[1] - 3.0)


def _windows(*, R: float = R_PLANT, s: float = S_PLANT,
             halves: tuple[int, ...] = v3.HALVES, noise: float = 20.0,
             seed: int = 20261215, fast: bool = False,
             rng: np.random.Generator | None = None
             ) -> tuple[list[tuple[str, np.ndarray, np.ndarray]],
                        list[tuple[str, np.ndarray, np.ndarray]]]:
    """调用主脚本 ``simulate_windows``，与主仿真共用同一数据生成路径。"""
    return v3.simulate_windows(
        R=R, s=s, centre=CENTRE_PLANT, halves=halves,
        noise=noise, fast=fast, seed=seed, rng=rng,
    )


def _kwargs(n: int = 294, *, exposure: float = 200.0, leaked: bool = True,
            halves: tuple[int, ...] = (32, 64, 96)) -> dict[str, object]:
    return {
        "stats_x": v3._ok_stats(n), "stats_y": v3._ok_stats(n),
        "fo_x": v3._fo_ok(), "fo_y": v3._fo_ok(),
        "ref_x": v3._ref_ok(), "ref_y": v3._ref_ok(),
        "exposure_us_x": exposure, "exposure_us_y": exposure,
        "frame_count_x": 1, "frame_count_y": 1,
        "half_widths_x": halves, "half_widths_y": halves,
        "zero_leak_subtracted": leaked,
    }


def test_multi_window_fit_recovers_R_and_s():
    """三半宽联合拟合可恢复植入参数，R/s 不再退化。"""
    wx, wy = _windows()
    fit = v3.multi_window_joint_fit(wx + wy)
    assert fit["converged"]
    assert fit["R_shared"] == pytest.approx(R_PLANT, abs=8.0)
    assert fit["s"] == pytest.approx(S_PLANT, abs=3.0)
    assert fit["n_windows"] == 6
    assert np.isfinite(fit["corr_Rs"])
    assert abs(fit["corr_Rs"]) < v3.CORR_GATE
    assert fit["se_R"] < 300.0
    assert fit["se_R"] * 100.0 < 11912.0  # 远小于 r1 的 11912 px


def test_gates_all_pass_with_design():
    """设计条件下 G1-G6 全通过，进入 V1-V8 判定。"""
    wx, wy = _windows()
    res = v3.evaluate_v3(wx, wy, **_kwargs())
    assert all(res["gates"].values()), res["gates"]
    assert res["criteria_judged"]
    assert res["design_x"]["samples_per_W"] >= v3.SAMPLES_PER_W_MIN
    assert res["design_y"]["samples_per_W"] >= v3.SAMPLES_PER_W_MIN


def test_gates_fail_as_expected():
    """单项破坏设计条件时对应闸门失败；G6 在 s=100 时如实失败。"""
    wx, wy = _windows()
    base = _kwargs()

    bad = dict(base, zero_leak_subtracted=False)
    assert v3.evaluate_v3(wx, wy, **bad)["gates"]["G4_zero_leak_subtracted"] is False

    bad = dict(base, exposure_us_x=150.0, exposure_us_y=200.0)
    assert v3.evaluate_v3(wx, wy, **bad)["gates"]["G5_same_window_exposure_frames"] is False

    one_x, one_y = _windows(halves=(64,))
    bad = dict(
        base,
        half_widths_x=(64,),
        half_widths_y=(64,)
    )
    res1 = v3.evaluate_v3(one_x, one_y, **bad)
    assert res1["gates"]["G3_multi_half"] is False
    assert res1["criteria_judged"] is False

    wx100, wy100 = _windows(s=100.0)
    res100 = v3.evaluate_v3(wx100, wy100, **_kwargs())
    assert res100["gates"]["G6_R_s_separable"] is False
    assert abs(res100["fit"]["corr_Rs"]) > v3.CORR_GATE
    assert res100["fit"]["s"] > v3.S_ENVELOPE[1]
    assert res100["criteria_judged"] is False
    assert res100["verdict"] == v3.VERDICT_GATE_FAILED


def test_cli_simulate_fast_separability(tmp_path: Path):
    """``--simulate --fast`` 端到端：三植入点均满足可分离性并进入 V1-V8。"""
    out = tmp_path / "sim"
    cmd = [
        sys.executable, str(SCRIPT), "simulate", "--fast",
        "--s-values", "10", "30", "60",
        "--out", str(out), "--noise", "20",
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert cp.returncode == 0, cp.stderr
    data = json.loads((out / "pupil_knife_v3_sim.json").read_text(encoding="utf-8"))
    assert data["all_ok"]
    for key, entry in data["results"].items():
        fit = entry
        assert abs(fit["corr_Rs"]) < v3.CORR_GATE, key
        assert fit["se_R"] < 300.0, key
        assert fit["verdict"] == v3.VERDICT_CONSISTENT, key
        assert all(fit["gates"].values()), key


def test_sweep_matches_prereg_design():
    """扫描设计常数与草稿预注册一致。"""
    assert v3.MARGIN == 1172.0
    assert v3.HALVES == (32, 64, 96)
    assert v3.PRIMARY_HALF == v3.FIRST_ORDER_HALF == 64
    ex = v3.sweep_edges(v3.CENTRE_PRIOR[0])
    assert ex.size == 294
    assert ex[0] == pytest.approx(1050.0 - v3.MARGIN)
    assert ex[-1] >= 1050.0 + v3.MARGIN - 1e-9
