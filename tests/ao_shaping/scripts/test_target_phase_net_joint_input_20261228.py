"""新输入口径（当前 SLM 相位盘 + 该相位下远场帧 + 目标）与留出形状族门禁单测。

覆盖：13 通道顺序与语义、当前相位盘决定观测帧、预处理确定性、留出族整族留出
披露、六边形/环形目标栅格、一次前向与冻结三指标可用性。
"""

from __future__ import annotations

import numpy as np
import torch

from target_phase_net_20261214 import core, data, holdout_family
from target_phase_net_20261214.model import PhaseGenerator

GRID = 240       # 冻结前向的控制网格（240×240）
CAMERA_GRID = 192


def _cpu_forward():
    params = core.load_base_parameters()
    xy = core.camera_window(grid=CAMERA_GRID)
    forward = core.build_forward(params, xy, device="cpu")
    return params, forward, xy


def test_channel_order_has_13_channels():
    assert len(data.CHANNEL_ORDER) == 13
    assert data.CHANNEL_ORDER[0] == "target_mask"
    assert data.CHANNEL_ORDER[10:13] == ("current_phase_cos", "current_phase_sin",
                                         "far_field_frame")


def test_condition_stack_semantics():
    grid = 16  # 只需通道拼装，不经过冻结前向
    nu = core.Nuisance(exposure_ms=0.1)
    phase = np.linspace(-1.0, 1.0, grid * grid, dtype=np.float32).reshape(grid, grid)
    obs = np.ones((grid, grid), dtype=np.float32) * 3.0
    target = np.zeros((grid, grid), dtype=np.float32)
    target[2:6, 2:6] = 1.0
    batch = data.build_batch("triangle", nu, grid=grid, camera_grid=grid,
                             centre=core.TARGET_CENTRE, side=600.0,
                             current_phase=phase, observation=obs, target_camera=target)
    cond = data.condition_stack(batch)
    assert tuple(cond.shape) == (13, grid, grid)
    assert torch.allclose(cond[10], torch.cos(torch.as_tensor(phase)))
    assert torch.allclose(cond[11], torch.sin(torch.as_tensor(phase)))
    expected_nu = torch.as_tensor(nu.to_vector())[:, None, None].expand(-1, grid, grid)
    assert torch.allclose(cond[1:10], expected_nu)
    # 观测通道：面积重采样 + 峰值归一化到 [0, 1]
    assert float(cond[12].min()) >= 0.0 and float(cond[12].max()) <= 1.000001
    assert abs(float(cond[12].max()) - 1.0) < 1e-5


def test_current_phase_drives_observation():
    params, forward, _ = _cpu_forward()
    nu = core.Nuisance(exposure_ms=0.1)
    zeros = torch.zeros(GRID, GRID)
    probe = core.probe_phase(GRID, device="cpu")
    frame_zero = data.render_current_phase(forward, zeros, nu, params=params, grid=GRID)
    frame_probe = data.render_current_phase(forward, probe, nu, params=params, grid=GRID)
    assert not np.allclose(frame_zero, frame_probe)
    # 零相位盘下的帧就是冻结前向对零相位的渲染
    with torch.no_grad():
        ref = core.render(forward, zeros, nu, params=params, grid=GRID).numpy()
    assert np.allclose(frame_zero, ref, atol=1e-5)


def test_preprocess_deterministic():
    params, forward, xy = _cpu_forward()
    nu = core.Nuisance(exposure_ms=0.1, relative_gain=1.03, pedestal=7.0, zero_amp=4.0)
    target = core.make_target(xy, "triangle", centre=core.TARGET_CENTRE, side=600.0)
    phase = np.zeros((GRID, GRID), dtype=np.float32)
    kwargs = dict(grid=GRID, camera_grid=CAMERA_GRID, centre=core.TARGET_CENTRE, side=600.0,
                  current_phase=phase, target_camera=target, forward=forward, params=params)
    b1 = data.build_batch("triangle", nu, **kwargs)
    b2 = data.build_batch("triangle", nu, **kwargs)
    assert torch.equal(data.condition_stack(b1), data.condition_stack(b2))
    assert torch.equal(b1.observation, b2.observation)
    assert float(b1.observation.min()) >= 0.0 and float(b1.observation.max()) <= 1.0


def test_holdout_family_strict_disclosure():
    assert holdout_family.HOLDOUT_FAMILY == ("triangle", "hexagon", "ring")
    report = holdout_family.holdout_disjoint_report()
    assert report["triangle"]["strictly_unseen_family"] is True
    assert report["hexagon"]["strictly_unseen_family"] is True
    # 环形的标准形状名 annular 出现在旧训练常量里，必须如实标为非严格未见
    assert report["ring"]["strictly_unseen_family"] is False
    assert "annular" in report["ring"]["legacy_train_overlap"]
    assert "annular" in core.TRAIN_SHAPES


def test_holdout_targets_nonempty_and_ring_has_hole():
    xy = core.camera_window(grid=CAMERA_GRID)
    for shape in holdout_family.HOLDOUT_FAMILY:
        target = holdout_family.make_holdout_target(xy, shape, centre=core.TARGET_CENTRE,
                                                    side=600.0)
        assert target.shape == (CAMERA_GRID, CAMERA_GRID)
        assert float((target > 0.5).sum()) > 50
    ring = holdout_family.make_holdout_target(xy, "ring", centre=core.TARGET_CENTRE, side=600.0)
    assert float(ring[CAMERA_GRID // 2, CAMERA_GRID // 2]) < 0.5  # 中心空心


def test_oneshot_forward_and_frozen_metrics():
    model = PhaseGenerator(grid=GRID, features=(8, 16))
    model.eval()
    params, forward, xy = _cpu_forward()
    nu = core.Nuisance(exposure_ms=0.1)
    target = holdout_family.make_holdout_target(xy, "hexagon", centre=core.TARGET_CENTRE,
                                                side=600.0)
    batch = data.build_batch("hexagon", nu, grid=GRID, camera_grid=CAMERA_GRID,
                             centre=core.TARGET_CENTRE, side=600.0,
                             target_camera=target, forward=forward, params=params)
    cond = data.condition_stack(batch)
    with torch.no_grad():
        phase = model(cond)
    assert tuple(phase.shape) == (GRID, GRID) and torch.isfinite(phase).all()
    image = core.render(forward, phase, nu, params=params, grid=GRID).detach().cpu().numpy()
    metrics = core.frozen_metrics(image, target, denominator=1e6, core_denominator=10.0,
                                  pedestal=0.0, light_denominator=1e5)
    for key in ("ee_roi", "core_cv", "target_pearson", "ee_roi_light", "core_cv_light"):
        assert key in metrics
        assert np.isfinite(metrics[key])
