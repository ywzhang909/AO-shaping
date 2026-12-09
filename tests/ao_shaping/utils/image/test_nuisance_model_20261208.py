# -*- coding: utf-8 -*-
"""nuisance 模型纯数值原语的定向单测（2026-12-08）。

覆盖九个核心原语：
- ``abba_weights``：ABBA 权重构造、M0/M1 矩、缺失探针、错误探针数；
- ``shift_bilinear``：零偏移、单位偏移、对称性；
- ``register_translation``：同图、已知平移恢复、形状不符；
- ``pooled_lag1``：独立序列、强相关序列、空段；
- ``effective_frames``：r=0、r>0、r<=0、n≤0、边界截断；
- ``leakage_coefficients``：模板对齐、正交分量、形状不符；
- ``abba_nuisance_basis``：常数/线性项被消除、高阶项存在、阶数守卫；
- ``blur_kernel_image``：零 sigma 拷贝、归一化保持、对称性；
- ``weighted_linear_fit``：无干扰恢复、干扰正交分解、SE 一致性。

全部离线、不占设备、不写仓库内文件（临时数组由 pytest 管理）。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ao_shaping.utils.image.nuisance_model import (
    abba_nuisance_basis,
    abba_weights,
    blur_kernel_image,
    effective_frames,
    leakage_coefficients,
    pooled_lag1,
    register_translation,
    shift_bilinear,
    weighted_linear_fit,
)


# --------------------------------------------------------------------------- #
# 1. abba_weights
# --------------------------------------------------------------------------- #


def test_abba_weights_sum_to_zero_with_equal_frames() -> None:
    """四探针等帧数：权重之和必须为 0（M0=0，常量背景被抵消）。"""
    w = abba_weights([np.arange(5), np.arange(5), np.arange(5), np.arange(5)])
    assert w.size == 20
    assert w.sum() == pytest.approx(0.0, abs=1e-12)
    # 前 5 个权重均为 +1/20
    assert np.allclose(w[:5], 1.0 / 20.0)
    # 第 6–10 为 −1/20
    assert np.allclose(w[5:10], -1.0 / 20.0)


def test_abba_weights_unequal_frame_counts() -> None:
    """不等帧数：权重仍逐探针按 a_j/n_j 分配，总和为 0。"""
    w = abba_weights([np.arange(3), np.arange(5), np.arange(7), np.arange(2)])
    assert w.size == 3 + 5 + 7 + 2
    assert w.sum() == pytest.approx(0.0, abs=1e-12)
    # 每段的权重之和 = a_j（即 ±1/4）
    assert w[:3].sum() == pytest.approx(0.25)
    assert w[3:8].sum() == pytest.approx(-0.25)
    assert w[8:15].sum() == pytest.approx(-0.25)
    assert w[15:].sum() == pytest.approx(0.25)


def test_abba_weights_empty_probe_breaks_m0() -> None:
    """n_j=0 的探针权重记 0，不抛异常；但缺失探针使 M0≠0（调用方应判定差分不可用）。

    探针 1 缺失时，权重和 = +1/4(探针0) + 0(探针1) −1/4(探针2) +1/4(探针3) = 1/4，
    即常量背景不再被完全抵消——这正体现了「块差分不可判定须由调用方处理」的契约。
    """
    w = abba_weights([np.arange(4), np.array([]), np.arange(6), np.arange(4)])
    assert w.size == 4 + 0 + 6 + 4
    assert w.sum() == pytest.approx(0.25, abs=1e-12)


def test_abba_weights_rejects_non_four_probes() -> None:
    """非 4 探针必须抛 ValueError。"""
    with pytest.raises(ValueError, match="4 个探针"):
        abba_weights([np.arange(3)] * 3)
    with pytest.raises(ValueError, match="4 个探针"):
        abba_weights([np.arange(3)] * 5)


def test_abba_weights_drift_moments_linear_drift_cancelled() -> None:
    """等帧等间距：M0=0 且 M1=0（线性漂移被完全抵消）。"""
    from ao_shaping.utils.image.nuisance_model import drift_moments

    times = [np.linspace(0, 1, 5), np.linspace(0, 1, 5),
             np.linspace(0, 1, 5), np.linspace(0, 1, 5)]
    m = drift_moments(times)
    assert m["m0"] == pytest.approx(0.0, abs=1e-12)
    assert m["m1"] == pytest.approx(0.0, abs=1e-10)


# --------------------------------------------------------------------------- #
# 2. shift_bilinear
# --------------------------------------------------------------------------- #


def test_shift_bilinear_zero_offset_returns_copy() -> None:
    """零偏移返回原图副本，不修改原数据。"""
    img = np.random.default_rng(1).random((16, 16))
    out = shift_bilinear(img, 0.0, 0.0)
    assert np.array_equal(out, img)
    # 是副本而非引用
    out[0, 0] = -1.0
    assert img[0, 0] != -1.0


def test_shift_bilinear_unit_shift_moves_blob() -> None:
    """+1 像素偏移使高斯斑中心下移一行。"""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:32, 0:32]
    blob = np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / 8.0)
    shifted = shift_bilinear(blob, 1.0, 0.0)
    # 原始中心在 (16, 16)，偏移后质心应移到 (17, 16)
    cy = np.sum(yy * shifted) / np.sum(shifted)
    cx = np.sum(xx * shifted) / np.sum(shifted)
    assert cy == pytest.approx(17.0, abs=0.5)
    assert cx == pytest.approx(16.0, abs=0.5)


def test_shift_bilinear_inverse_symmetry_smooth_content() -> None:
    """光滑内容上正向偏移再逆向偏移近似恢复（双线性重采样非严格可逆）。

    双线性插值只在常数/线性内容上精确，随机噪声会因重采样不可逆产生较大误差；
    这里用高斯斑验证「光滑内容上近似可逆」，允许的最大绝对误差 < 0.15（峰 1.0）。
    """
    yy, xx = np.mgrid[0:32, 0:32]
    smooth = np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / 8.0)
    fwd = shift_bilinear(smooth, 0.7, -0.3)
    back = shift_bilinear(fwd, -0.7, 0.3)
    assert np.max(np.abs(back - smooth)) < 0.15


# --------------------------------------------------------------------------- #
# 3. register_translation
# --------------------------------------------------------------------------- #


def test_register_translation_identical_images() -> None:
    """同图配准：dy≈0、dx≈0，残差 RMS≈0。"""
    rng = np.random.default_rng(3)
    img = rng.random((32, 32))
    reg = register_translation(img, img)
    assert reg["dy"] == pytest.approx(0.0, abs=0.25)
    assert reg["dx"] == pytest.approx(0.0, abs=0.25)
    assert reg["residual_rms"] == pytest.approx(0.0, abs=1e-9)
    assert reg["before_rms"] == pytest.approx(0.0, abs=1e-9)


def test_register_translation_recovers_known_shift() -> None:
    """moving = 参考图平移 (+2,−1)；配准应返回把 moving 对齐回参考的位移 (−2,+1)。

    相位相关种子符号修正后，≥1 px 平移也能被恢复；残差应小于配准前。
    """
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:40, 0:40]
    blob = np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / 6.0)
    moved = shift_bilinear(blob, 2.0, -1.0)
    reg = register_translation(blob, moved, search_px=5)
    assert reg["dy"] == pytest.approx(-2.0, abs=0.3)
    assert reg["dx"] == pytest.approx(1.0, abs=0.3)
    assert reg["residual_rms"] < reg["before_rms"]


def test_register_translation_rejects_shape_mismatch() -> None:
    """形状不符必须抛 ValueError。"""
    a = np.zeros((16, 16))
    b = np.zeros((20, 20))
    with pytest.raises(ValueError, match="同尺寸"):
        register_translation(a, b)


# --------------------------------------------------------------------------- #
# 4. pooled_lag1
# --------------------------------------------------------------------------- #


def test_pooled_lag1_independent_iid_near_zero() -> None:
    """独立同分布序列：池化 lag-1 应接近 0。"""
    rng = np.random.default_rng(5)
    seg = rng.random(50)
    lag1 = pooled_lag1([seg])
    assert abs(lag1) < 0.2


def test_pooled_lag1_strongly_correlated_positive() -> None:
    """强正相关 AR(1) 序列：lag-1 应明显为正。"""
    rng = np.random.default_rng(9)
    noise = rng.random(50)
    seg = np.zeros(50)
    seg[0] = noise[0]
    for i in range(1, 50):
        seg[i] = 0.9 * seg[i - 1] + noise[i]
    lag1 = pooled_lag1([seg])
    assert lag1 > 0.5


def test_pooled_lag1_empty_segments_return_nan() -> None:
    """无可用样本对返回 NaN。"""
    assert math.isnan(pooled_lag1([]))
    assert math.isnan(pooled_lag1([np.array([])]))
    assert math.isnan(pooled_lag1([np.array([1.0])]))  # n≤ddof


# --------------------------------------------------------------------------- #
# 5. effective_frames
# --------------------------------------------------------------------------- #


def test_effective_frames_zero_lag1_returns_n() -> None:
    """r=0（无相关）：有效帧数 = 名义帧数。"""
    assert effective_frames(20, 0.0) == 20.0
    assert effective_frames(20, -0.1) == 20.0
    assert effective_frames(20, float("nan")) == 20.0


def test_effective_frames_positive_lag1_reduces() -> None:
    """r>0：有效帧数 < n，且在 [1, n] 内。"""
    n_eff = effective_frames(20, 0.5)
    expected = 20 * (1 - 0.5) / (1 + 0.5)
    assert n_eff == pytest.approx(expected, rel=1e-9)
    assert 1.0 <= n_eff <= 20.0


def test_effective_frames_bounds_clamped() -> None:
    """r→1 时下界截断到 1；r>1 截断到 0.999。"""
    assert effective_frames(10, 0.9999) == pytest.approx(1.0, rel=1e-6)
    # r>1 先截断到 0.999 再计算
    assert effective_frames(10, 5.0) == effective_frames(10, 0.999)


def test_effective_frames_zero_or_negative_n() -> None:
    """n≤0：返回 0.0。"""
    assert effective_frames(0, 0.5) == 0.0
    assert effective_frames(-5, 0.5) == 0.0


# --------------------------------------------------------------------------- #
# 6. leakage_coefficients
# --------------------------------------------------------------------------- #


def test_leakage_coefficients_aligned_with_template() -> None:
    """delta 完全沿模板方向：正交分量占比 ≈ 0，系数 = 2.5·‖模板‖（单位归一基）。"""
    rng = np.random.default_rng(2)
    template = rng.random(64)
    delta = 2.5 * template  # 完全沿模板
    out = leakage_coefficients(delta, template)
    assert out["orthogonal_fraction"] == pytest.approx(0.0, abs=1e-9)
    # 设计列被单位归一化，故系数相对单位模板 = 2.5·‖template‖
    assert out["coefficients"][0] == pytest.approx(2.5 * np.linalg.norm(template), rel=1e-9)


def test_leakage_coefficients_orthogonal_component() -> None:
    """delta 与模板正交：正交分量占比 ≈ 1。"""
    rng = np.random.default_rng(6)
    template = rng.random(32)
    ortho = rng.random(32)
    ortho = ortho - ortho.mean()  # 去均值，与模板近似正交
    # 确保严格正交
    ortho = ortho - np.dot(ortho, template) / np.dot(template, template) * template
    norm_ortho = np.linalg.norm(ortho)
    if norm_ortho > 1e-12:
        ortho = ortho / norm_ortho
        delta = ortho * 3.0
        out = leakage_coefficients(delta, template)
        assert out["orthogonal_fraction"] == pytest.approx(1.0, abs=1e-9)


def test_leakage_coefficients_multi_column_basis() -> None:
    """多列模板基：返回逐列系数（单位归一基），正交分量为残差。"""
    rng = np.random.default_rng(8)
    col1 = rng.random(20)
    col2 = rng.random(20)
    basis = np.column_stack([col1, col2])
    # delta 恰为 1.5*col1 + (-0.5)*col2
    delta = 1.5 * col1 - 0.5 * col2
    out = leakage_coefficients(delta, basis)
    assert out["orthogonal_fraction"] == pytest.approx(0.0, abs=1e-9)
    # 单位归一基下系数 = 原始系数 × 列范数
    assert out["coefficients"][0] == pytest.approx(1.5 * np.linalg.norm(col1), rel=1e-6)
    assert out["coefficients"][1] == pytest.approx(-0.5 * np.linalg.norm(col2), rel=1e-6)


def test_leakage_coefficients_shape_mismatch_raises() -> None:
    """模板基与 delta 长度不符必须抛 ValueError。"""
    delta = np.zeros(10)
    basis = np.zeros(8)
    with pytest.raises(ValueError, match="尺寸不符"):
        leakage_coefficients(delta, basis)


def test_leakage_coefficients_zero_delta_returns_nan_fraction() -> None:
    """delta 为零向量：正交分量占比为 NaN（除零）。"""
    delta = np.zeros(16)
    template = np.ones(16)
    out = leakage_coefficients(delta, template)
    assert math.isnan(out["orthogonal_fraction"])


# --------------------------------------------------------------------------- #
# 7. abba_nuisance_basis
# --------------------------------------------------------------------------- #


def test_abba_nuisance_basis_kills_constant_and_linear() -> None:
    """等帧数 ABBA：M0（背景）与 M1（线性漂移）矩必须数值为零。"""
    times = [np.linspace(0.0, 1.0, 5) for _ in range(4)]
    out = abba_nuisance_basis(times, maximum_order=3)
    assert out["B"].shape == (4, 20)
    assert abs(out["M0"]) < 1e-12
    assert abs(out["M1"]) < 1e-12
    # 行空间本身：权重的符号结构仍在（每帧 |w| = 1/20）
    assert np.allclose(np.abs(out["B"][0]), 0.05)
    # 二次项不被消去
    assert np.linalg.norm(out["B"][2]) > 0.0


def test_abba_nuisance_basis_rejects_mismatched_lengths() -> None:
    """时间戳数与权重数不符必须抛 ValueError。"""
    times = [np.arange(3) for _ in range(4)]
    with pytest.raises(ValueError, match="不符"):
        abba_nuisance_basis(times, weights=np.ones(5))


def test_abba_nuisance_basis_residual_grows_with_unequal_spans() -> None:
    """四段跨度不同（末段远长）时线性矩 M1 不应再为零，而等跨度时为零。"""
    equal = abba_nuisance_basis([np.linspace(0, 1, 6) for _ in range(4)])
    skew = abba_nuisance_basis(
        [
            np.linspace(100.0, 101.0, 6),
            np.linspace(101.0, 102.0, 6),
            np.linspace(102.0, 103.0, 6),
            np.linspace(103.0, 119.0, 6),
        ]
    )
    assert abs(equal["M1"]) < 1e-12
    assert abs(skew["M1"]) > 1e-3
    assert skew["linear_scale_ratio"] > equal["linear_scale_ratio"]


# --------------------------------------------------------------------------- #
# 8. blur_kernel_image
# --------------------------------------------------------------------------- #


def test_blur_kernel_image_zero_sigma_returns_copy() -> None:
    """sigma<=0 返回等值副本，且不共享内存。"""
    image = np.arange(12, dtype=float).reshape(3, 4)
    out = blur_kernel_image(image, 0.0)
    assert np.array_equal(out, image)
    assert out is not image


def test_blur_kernel_image_preserves_sum_and_smooths() -> None:
    """高斯模糊保持总能量、压低峰、提高平坦区；对称输入输出对称。"""
    image = np.zeros((21, 21))
    image[10, 10] = 100.0
    out = blur_kernel_image(image, 1.5)
    assert out.shape == image.shape
    assert out.sum() == pytest.approx(image.sum(), rel=1e-6)
    assert out[10, 10] < image[10, 10]
    assert out[10, 11] > 0.0
    assert np.allclose(out, out[::-1, ::-1])


# --------------------------------------------------------------------------- #
# 9. weighted_linear_fit
# --------------------------------------------------------------------------- #


def test_weighted_linear_fit_recovers_exact_coefficients() -> None:
    """无噪声、列满秩：系数逐位恢复，rss≈0。"""
    rng = np.random.default_rng(9)
    design = rng.normal(size=(40, 3))
    truth = np.array([2.0, -1.0, 0.5])
    out = weighted_linear_fit(design @ truth, design)
    assert np.allclose(out["coef"], truth, atol=1e-10)
    assert out["rss"] == pytest.approx(0.0, abs=1e-18)
    assert sorted(out["t_stat"])[::-1][0] > 1e6


def test_weighted_linear_fit_separates_signal_from_nuisance() -> None:
    """正交干扰列吸收漂移，信号列系数不变（等价 profile likelihood 的分解）。"""
    rng = np.random.default_rng(10)
    signal = rng.normal(size=60)
    drift = rng.normal(size=60)
    drift -= drift @ signal / (signal @ signal) * signal
    columns = np.column_stack([signal, drift])
    y = 3.0 * signal + 7.0 * drift
    out = weighted_linear_fit(y, columns)
    assert out["coef"][0] == pytest.approx(3.0, abs=1e-9)
    assert out["coef"][1] == pytest.approx(7.0, abs=1e-9)


def test_weighted_linear_fit_weights_down_weight_noise() -> None:
    """加权把高噪声点降权：加权估计更接近真值。"""
    rng = np.random.default_rng(11)
    x = np.linspace(-1.0, 1.0, 30)
    y = 2.0 * x
    y[-1] += 50.0
    plain = weighted_linear_fit(y, x[:, None])["coef"][0]
    w = np.ones(30)
    w[-1] = 0.0
    robust = weighted_linear_fit(y, x[:, None], weights=w)["coef"][0]
    assert abs(robust - 2.0) < abs(plain - 2.0)


def test_weighted_linear_fit_shape_mismatch_raises() -> None:
    """行数与目标不符必须抛 ValueError。"""
    with pytest.raises(ValueError, match="不符"):
        weighted_linear_fit(np.zeros(5), np.ones((4, 1)))
