# -*- coding: utf-8 -*-
"""方向响应重拟合原语的定向单测（2026-12-08）。

覆盖七项离线纯数值契约（不读数据、不占设备、不写仓库内文件）：

- ``f_test``：嵌套模型的 F 单调性、无改善、自由度守卫、零残差；
- ``cosine_from_rss``：``[0,1]`` 下界、SSy 阈值、非有限输入；
- ``ls_coefficients``：系数/残差恢复、dof、SSy；
- ``candidate_design``：常数+模板(+模糊)(+像差) 的列数；
- ``flat_top_model``：中心高/外缘低、对称、各向同性、形状；
- ``fit_template``：合成模糊下选中已知 σ；
- ``fit_template``：改善不足 ``GAIN_EPS`` 时 ``sigma=None``。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.slm import direction_response_refit_20261208 as refit


# --------------------------------------------------------------------------- #
# 合成模板与工具
# --------------------------------------------------------------------------- #
def _gaussian_template(size: int = 16, sigma: float = 2.5) -> np.ndarray:
    """窗内高斯模板（圆对称，非平坦）；用于可辨识的模糊拟合。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    yc, xc = (size - 1) / 2.0, (size - 1) / 2.0
    r2 = (yy - yc) ** 2 + (xx - xc) ** 2
    return np.exp(-r2 / (2.0 * sigma * sigma))


# --------------------------------------------------------------------------- #
# 1. f_test
# --------------------------------------------------------------------------- #
def test_f_test_monotone_in_rss_reduction() -> None:
    """同自由度差：超集 RSS 越小 → F 越大、p 越小。"""
    loose = refit.f_test(100.0, 30, 50.0, 20)
    tighter = refit.f_test(100.0, 30, 10.0, 20)
    assert loose["F"] == pytest.approx(2.0)
    assert tighter["F"] == pytest.approx(18.0)
    assert tighter["F"] > loose["F"]
    assert 0.0 <= tighter["p"] < loose["p"] <= 1.0
    assert loose["delta_dof"] == tighter["delta_dof"] == 10.0


def test_f_test_no_improvement_is_zero() -> None:
    result = refit.f_test(100.0, 30, 100.0, 20)
    assert result["F"] == 0.0
    assert 0.0 <= result["p"] <= 1.0


def test_f_test_guards() -> None:
    """自由度不增 → nan；超集残差为零 → F=inf, p=0。"""
    bad = refit.f_test(50.0, 20, 100.0, 10)
    assert math.isnan(bad["F"]) and math.isnan(bad["p"])
    perfect = refit.f_test(100.0, 30, 0.0, 20)
    assert perfect["F"] == float("inf") and perfect["p"] == 0.0


def test_f_test_finite_for_richer_model() -> None:
    """回归：超集 dof 更小是常态（T1 比 T0 多一列），F 必须有限而非 nan。"""
    result = refit.f_test(100.0, 62, 90.0, 61)
    assert result["delta_dof"] == 1.0
    assert math.isfinite(result["F"]) and result["F"] == pytest.approx(10.0 / (90.0 / 61))
    assert 0.0 <= result["p"] <= 1.0


# --------------------------------------------------------------------------- #
# 2. cosine_from_rss
# --------------------------------------------------------------------------- #
def test_cosine_from_rss_bounds() -> None:
    assert refit.cosine_from_rss(0.0, 100.0) == pytest.approx(1.0)
    assert refit.cosine_from_rss(100.0, 100.0) == pytest.approx(0.0)
    # RSS > SSy 不能给出负余弦（下界钳到 0）。
    assert refit.cosine_from_rss(200.0, 100.0) == pytest.approx(0.0)
    assert refit.cosine_from_rss(50.0, 100.0) == pytest.approx(math.sqrt(0.5))


def test_cosine_from_rss_guards() -> None:
    assert math.isnan(refit.cosine_from_rss(1.0, 1e-15))  # SSy 低于下限
    assert math.isnan(refit.cosine_from_rss(float("nan"), 100.0))
    assert math.isnan(refit.cosine_from_rss(1.0, float("inf")))


# --------------------------------------------------------------------------- #
# 3. ls_coefficients
# --------------------------------------------------------------------------- #
def test_ls_coefficients_recovers_exact_solution() -> None:
    rng = np.random.default_rng(0)
    design = rng.standard_normal((40, 3))
    truth = np.array([2.0, -1.5, 0.75])
    y = design @ truth
    fit = refit.ls_coefficients(y, design)
    assert fit["coef"] == pytest.approx(truth, abs=1e-10)
    assert fit["rss"] == pytest.approx(0.0, abs=1e-18)
    assert fit["ssy"] == pytest.approx(float(y @ y))
    assert fit["dof"] == 40 - 3


def test_ls_coefficients_empty_design() -> None:
    y = np.array([1.0, -2.0, 3.0])
    fit = refit.ls_coefficients(y, np.zeros((3, 0)))
    assert fit["coef"].size == 0
    assert fit["rss"] == pytest.approx(float(y @ y))
    assert fit["dof"] == 3


# --------------------------------------------------------------------------- #
# 4. candidate_design
# --------------------------------------------------------------------------- #
def test_candidate_design_column_counts() -> None:
    template = _gaussian_template(8)
    pixels = template.size
    base = refit.candidate_design(template)
    blurred = refit.candidate_design(template, 1.0)
    with_aberration = refit.candidate_design(template, 1.0, ("laplacian", "mixed"))
    assert base.shape == (pixels, 2)  # 常数 + 模板
    assert blurred.shape == (pixels, 3)  # + 模糊降维
    assert with_aberration.shape == (pixels, 2 + 1 + 2)
    # 常数列全 1、模板列等于展平模板。
    assert np.allclose(base[:, 0], 1.0)
    assert np.allclose(base[:, 1], template.ravel())


def test_candidate_design_aberration_columns_are_finite() -> None:
    """smirnov 列曾因权重形状与差分不同形而抛 ValueError；三条像差列须同形可算。"""
    template = _gaussian_template(8)
    aberr = refit.aberration_columns(template)
    assert set(aberr) == set(refit.ABERRATION_TERMS)
    for name, column in aberr.items():
        assert column.shape == template.shape, name
        assert np.all(np.isfinite(column)), name
    design = refit.candidate_design(template, 1.0, refit.ABERRATION_TERMS)
    assert design.shape == (template.size, 2 + 1 + len(refit.ABERRATION_TERMS))
    assert np.all(np.isfinite(design))


# --------------------------------------------------------------------------- #
# 5. flat_top_model
# --------------------------------------------------------------------------- #
def test_flat_top_model_center_high_corner_low() -> None:
    model = refit.flat_top_model((16, 16), r_frac=0.5, mu=2.0, eta=0.0)
    assert model.shape == (16, 16)
    assert np.all(np.isfinite(model))
    # 中心（小半径）高于外缘（大半径）。
    assert model[7, 7] > model[0, 0]


def test_flat_top_model_symmetric_and_isotropic() -> None:
    """eta=0 时值只依赖半径：关于中心对称且旋转不变。"""
    model = refit.flat_top_model((16, 16), r_frac=0.5, mu=2.0, eta=0.0)
    # 关于中心 (7.5, 7.5) 的点对。
    assert model[7, 7] == pytest.approx(model[8, 8])
    assert model[7, 8] == pytest.approx(model[8, 7])
    assert model[3, 7] == pytest.approx(model[7, 3])


# --------------------------------------------------------------------------- #
# 6. fit_template：合成模糊下选中已知 σ
# --------------------------------------------------------------------------- #
def test_fit_template_selects_injected_sigma() -> None:
    template = _gaussian_template(16, sigma=3.0)
    sigma_star = 2.0
    blurred = refit.blurreduce_column(template, sigma_star).ravel()
    flat = template.ravel()
    # 构造 y 恰好落在 T1(σ_star) 的设计张成内：常数 + 模板 + 该 σ 的模糊降维。
    y = 0.5 + 0.4 * flat + 0.8 * blurred
    fit = refit.fit_template(y, template)
    assert fit["T1"]["sigma"] == pytest.approx(sigma_star)
    # 精确张成内 → T1 余弦接近 1，且 T0 因缺模糊分量而较低。
    assert fit["T1"]["cosine"] > 0.999
    assert fit["T0"]["cosine"] < fit["T1"]["cosine"]


# --------------------------------------------------------------------------- #
# 7. fit_template：改善不足 GAIN_EPS → sigma=None
# --------------------------------------------------------------------------- #
def test_fit_template_returns_none_when_gain_below_epsilon() -> None:
    """把噪声构造成与每个 σ 的模糊列都正交：任何 σ 都无法改善 RSS。"""
    template = _gaussian_template(16, sigma=3.0)
    flat = template.ravel()
    columns = [np.ones(flat.size), flat]
    columns += [refit.blurreduce_column(template, s).ravel() for s in refit.SIGMA_GRID]
    span = np.column_stack(columns)
    rng = np.random.default_rng(7)
    raw = rng.standard_normal(flat.size)
    # 去掉落在 span 内的分量，得到一个与所有模糊列正交的残差向量。
    residual = raw - span @ np.linalg.lstsq(span, raw, rcond=None)[0]
    y = 0.5 + 0.4 * flat + 0.3 * residual
    fit = refit.fit_template(y, template)
    assert fit["T1"]["sigma"] is None
    assert fit["T1"]["improvement"] < refit.GAIN_EPS
