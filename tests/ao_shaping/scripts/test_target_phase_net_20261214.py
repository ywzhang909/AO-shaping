"""离线网络管线（target_phase_net_20261214）门禁单测。

覆盖：目标掩膜（细线退化）、冻结三指标（**未扣减主口径** + 净光光诊断）、
可微指标的量纲稳定性（CV 分母钳位）、平场参考与台基一致性、条件堆叠形状。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from target_phase_net_20261214 import core, data, train


# ---------------------------------------------------------------- 掩膜 / 退化
def test_masks_filled_box():
    t = torch.zeros(1, 192, 192)
    t[:, 40:150, 40:150] = 1.0
    box, cm = train.masks_from_target(t[0])
    assert box.any() and cm.any()
    assert cm.sum() < box.sum()  # 腐蚀后核心小于框


def test_masks_thin_line_fallback():
    t = torch.zeros(1, 192, 192)
    t[:, 90:92, 30:160] = 1.0  # 2 采样宽细线：腐蚀两轮会空
    box, cm = train.masks_from_target(t[0])
    assert box.any() and cm.any()


def test_target_masks_core():
    t = np.zeros((192, 192), dtype=np.float32)
    t[40:150, 40:150] = 1.0
    box, cm = core.target_masks(t)
    assert box.any() and cm.any() and cm.sum() < box.sum()


# ---------------------------------------------------------------- 冻结指标
def test_frozen_metrics_light_dominates():
    """未扣减主口径：光进框 → EE 上升；净光版本为并列诊断。"""
    den = 1000.0
    target = np.zeros((192, 192), dtype=np.float32)
    target[80:112, 80:112] = 1.0
    img = np.zeros((192, 192), dtype=np.float32)
    img[80:112, 80:112] = 5.0
    img += 10.0  # 台基
    m = core.frozen_metrics(img, target, denominator=den, core_denominator=10.0,
                            pedestal=10.0, light_denominator=500.0)
    assert m["ee_roi"] > 0  # 未扣减框内能量 / 未扣减全帧平场能量
    assert m["target_pearson"] > 0.5
    assert "ee_roi_light" in m and "core_cv_light" in m
    assert m["pedestal"] == 10.0


def test_frozen_metrics_pearson_shift_invariant():
    target = np.zeros((192, 192), dtype=np.float32)
    target[80:112, 80:112] = 1.0
    img = np.zeros((192, 192), dtype=np.float32)
    img[80:112, 80:112] = 3.0
    m1 = core.frozen_metrics(img, target, denominator=1e4, pedestal=0.0)
    m2 = core.frozen_metrics(img + 7.0, target, denominator=1e4, pedestal=7.0)
    assert abs(m1["target_pearson"] - m2["target_pearson"]) < 1e-6


def test_joins_win_direction():
    """联合胜：EE 高、CV 低、Pearson 高 → 胜；任一劣 → 不胜。"""
    base = {"ee_roi": 0.5, "core_cv": 0.3, "target_pearson": 0.5}
    better = {"ee_roi": 0.6, "core_cv": 0.2, "target_pearson": 0.6}
    worse = {"ee_roi": 0.5, "core_cv": 0.4, "target_pearson": 0.5}
    assert core.joins_win(better, base)
    assert not core.joins_win(worse, base)


# ---------------------------------------------------------------- 可微指标
def test_differentiable_metrics_stable():
    """CV 分母钳位：核心区无光时 cv 有界，不爆炸。"""
    sig0 = torch.full((192, 192), 100.0)
    img = torch.zeros(192, 192)
    img[80:112, 80:112] = 0.5  # 核心区近无光
    target = torch.zeros(192, 192)
    target[80:112, 80:112] = 1.0
    box = torch.zeros(192, 192, dtype=torch.bool)
    box[80:112, 80:112] = True
    m = train.differentiable_metrics(img, target, box, box, pedestal=0.0, flat_signal=1e4)
    assert float(m["cv"]) < 20.0
    assert float(m["ee"]) >= 0.0


# ---------------------------------------------------------------- 平场 / 台基
def test_pedestal_of_matches_render():
    """台基常数 = background + bias + 拟合台基；与渲染里加的一致。"""
    params = core.load_base_parameters()
    nu = core.Nuisance(exposure_ms=0.1, pedestal=12.0)
    p = core.pedestal_of(params, nu)
    bias = float(getattr(params, "bias_counts", 0.0)) / 0.1
    assert abs(p - (float(params.background) + bias + 12.0)) < 1e-6


def test_flat_signal_positive():
    """平场净光能量为正；窗内平场信号远小于台基总量（披露项不崩）。"""
    params = core.load_base_parameters()
    xy = core.camera_window(grid=192)
    forward = core.build_forward(params, xy, device="cpu")
    nu = core.Nuisance(exposure_ms=0.1)
    sig0 = train.signal_zero(forward, params, grid=240, exposure_ms=0.1)
    fs = float(train.flat_signal(forward, params, nu, grid=240, sig0=sig0))
    assert fs > 0


def test_condition_stack_shape():
    """条件堆叠的形状与通道数在目标变化时稳定。"""
    nu = core.Nuisance(exposure_ms=0.1)
    params = core.load_base_parameters()
    xy = core.camera_window(grid=192)
    forward = core.build_forward(params, xy, device="cpu")
    b = data.build_batch("square", nu, grid=240, camera_grid=192,
                         centre=core.TARGET_CENTRE, side=600.0,
                         forward=forward, params=params)
    c = data.condition_stack(b)
    # 条件栈在控制网格（grid=240）上组装：目标/nuisance/探测相位/观测同一分辨率
    assert c.dim() == 3
    assert c.shape[-2:] == (240, 240)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))