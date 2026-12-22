"""#266 双权重闭环离线验证（纯离线，CPU，秒级，不碰任何设备）。

设计口径见 ``report/beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md`` §5.1、
§7。本文件把两个"能立即做（纯离线）"的动作落成**可运行、不 skip** 的单测：

* **A 权单测**：``run_accept_policy`` 在冻结前向上跑，验证可微收敛（CV 下降）且
  未锁定偏移受 ``cap`` 约束。此前 ``test_optimizer_decreases_cv_on_model_prediction``
  只在缺失的 ``uniformity_refit_20261022_r1`` 检查点上跑、本机一律 skip；
  ``run_accept_policy`` 本身没有任何专属测试。
* **回灌闭环模拟**：S0 载入 → S1（A 权）产生相位 → S2 用冻结前向把该相位"合成"
  一次实测远场 → S3（B 权）把该实测回灌给同一优化器 → S4 判据，验证
  「A 产相位 → 实测 → B 回灌 → 判据」的端到端数据流在**无设备**下可跑通。

> 台架实测（S2 真实采集）受 G1（SLM #1 物理缺席，``-10002``）与光瞳门控约束，
> 归 #254/#247 放行后另行立采集计划；本文件的 S2 用冻结前向合成，明确标注为
> **数据流验证**，不是实测替代。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (  # noqa: E402
    ACCEPT_POLICIES,
    DifferentiableUniformityOptimizer,
    FrozenDefocusForward,
    FrozenDefocusParameters,
    UniformityObjective,
    run_accept_policy,
)


def _small_forward() -> FrozenDefocusForward:
    """CPU 友好的小型冻结前向（32 网格 / FFT 64 / 13×13 相机窗）。

    与 ``test_differentiable_defocus_uniformity._small_forward`` 同构，但本文件
    **自带**定义，避免依赖缺失的 ``uniformity_refit_20261022_r1`` 检查点。
    """
    params = FrozenDefocusParameters(
        defocus_diopter=-0.1,
        origin_xy=(1360.0, 1020.0),
        amplitude_center_xy=(960.0, 600.0),
        amplitude_width_xy=(400.0, 300.0),
        residual_noll_radians={5: 0.3},
        gain=25.0,
        background=1.0,
        sigma_ccd_px=2.0,
        ramp_matrix=((8000.0, 0.0), (0.0, -8000.0)),
        fft_size=64,
        pixel_samples=1,
        grid_size=32,
    )
    offsets = np.arange(-12, 13, 2.0)
    xx, yy = np.meshgrid(1360.0 + offsets, 1020.0 + offsets, indexing="xy")
    camera_xy = np.stack([xx, yy], axis=-1)
    return FrozenDefocusForward(params, camera_xy, device="cpu")


def _small_masks() -> tuple[np.ndarray, np.ndarray]:
    box = np.zeros((13, 13), dtype=bool)
    box[2:11, 2:11] = True
    core = np.zeros((13, 13), dtype=bool)
    core[4:9, 4:9] = True
    return box, core


def _seed() -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal((32, 32)) * 0.1).astype(np.float32)


# --------------------------------------------------------------------------- A 权


@pytest.mark.parametrize("arm", [a for a in ACCEPT_POLICIES])
def test_a_weight_run_accept_policy_converges(arm: str) -> None:
    """A 权：``run_accept_policy`` 每个 accept 策略下 CV 下降且记账自洽。

    收敛判据（可微性）：走完全部步数后的 CV 严格小于起点 CV；
    记账判据：未锁定偏移 ``weighted_rms(delta - accepted) <= cap``（投影参照锚点）。
    """
    fwd = _small_forward()
    box, core = _small_masks()
    objective = UniformityObjective(box, core, w_phase=0.0)

    trace = run_accept_policy(
        fwd,
        objective,
        _seed(),
        cap=0.05,
        lr=0.05,
        arm=arm,
        iters=12,
        device="cpu",
    )

    cv = trace.cv_after
    assert len(cv) == trace.iters + 1, "cv_after 应为 iters+1 项（含起点与收尾）"
    assert cv[-1] < cv[0], f"{arm}: CV 未下降 起点={cv[0]:.6g} 终点={cv[-1]:.6g}"
    assert np.isfinite(trace.total_rms)
    # 投影参照锚点 => 未锁定偏移恒 <= cap（float32 累加留绝对余量）
    assert trace.unlocked_rms <= trace.cap + 1e-5, (
        f"{arm}: 未锁定偏移 {trace.unlocked_rms:.6g} 越过 cap {trace.cap:.6g}"
    )


def test_a_weight_cumulative_never_accepts() -> None:
    """``cumulative`` 策略从不 accept：锚点恒为起点，accept 计数保持 0。"""
    fwd = _small_forward()
    box, core = _small_masks()
    objective = UniformityObjective(box, core, w_phase=0.0)
    trace = run_accept_policy(
        fwd, objective, _seed(), cap=0.05, lr=0.05, arm="cumulative", iters=8, device="cpu"
    )
    assert trace.accepts == 0
    assert all(flag is False for flag in trace.accepted_flags)


# ----------------------------------------------------------------- 回灌闭环 S0–S4


def test_closed_loop_a_phase_feeds_back_through_forward_and_update() -> None:
    """S0→S4 数据流：A 产相位 → 前向合成"实测" → B 回灌 → 判据有限。

    * S0：小型冻结前向 + 掩膜目标 + 起点相位。
    * S1（A 权）：``DifferentiableUniformityOptimizer`` 逐 step ``update()+accept()``，
      取 ``accepted_phase`` 作为 A 的输出相位。
    * S2（数据流替身，**非实测**）：用同一冻结前向把 A 相位"合成"一次远场强度，
      充当本应来自台架的实测帧（G1 放行前没有真实采集）。
    * S3（B 权回灌）：把合成实测回灌 ``update(measured_intensity=...)``，验证
      「以实测为目标的更新」可正常计算，不抛错。
    * S4 判据：闭环后 CV 与增量 RMS 均有限，且 accepted 相位不越界。
    """
    fwd = _small_forward()
    box, core = _small_masks()
    objective = UniformityObjective(box, core, w_phase=0.0)
    seed = _seed()

    opt = DifferentiableUniformityOptimizer(
        fwd, objective, seed, lr=0.05, step_rms_cap=0.05, device="cpu"
    )
    for _ in range(6):
        opt.update()
        opt.accept()
    phase_a = np.asarray(opt.accepted_phase, dtype=np.float32)
    assert phase_a.shape == (32, 32)
    assert np.all(np.isfinite(phase_a))

    # S2：合成"实测"远场（数据流替身，不是真实采集）
    with torch.no_grad():
        synth_measured = fwd.predict(torch.tensor(phase_a))[0].detach().cpu().numpy()
    assert synth_measured.shape == (13, 13)
    assert np.all(np.isfinite(synth_measured))

    # S3：回灌——以合成为目标再走一步 update(measured_intensity=...)
    opt.update(measured_intensity=synth_measured)
    rec = opt.loss_history[-1]

    # S4：闭环后判据有限
    assert np.isfinite(float(rec["l_cv"]))
    assert np.isfinite(float(opt.weighted_rms(opt.delta_phase)))
    assert np.isfinite(float(opt.weighted_rms(opt.delta_phase - opt.accepted_phase)))
