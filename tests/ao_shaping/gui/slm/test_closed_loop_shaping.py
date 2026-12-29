"""实测闭环整形的离线契约（不打开 SLM / CCD / 激光）。

钉住的都是"错了会静默给出好看结论"的地方：

* **门禁先于判断**：饱和、低信号、曝光不符、质心跳变的帧不得进入指标比较，更不得
  因为"分数 0 看起来最好"而被接受；
* **分数只比形状**：实测与目标各自按均值归一化，换曝光不整体平移轮次分数；
  窗口内能量占比单独报告，不混进接受判据；
* **回滚是真的回滚**：候选被拒或门禁失败后，设备上留下的是最后确认过的相位；
* **训练样本只来自被接受的轮次**，且验证族按事先声明的规则划分；
* **没有开场标定就不适配**：`insufficient`，不是降低门槛。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ao_shaping.gui.slm import closed_loop_shaping as _cl_module
from ao_shaping.gui.slm.closed_loop_warm_start import (
    DEFAULT_MAX_DRIFT_PX,
    DEFAULT_MIN_SIMILARITY,
    WarmStart,
    WarmStartVerdict,
    judge_warm_start,
    load_warm_start,
    resample_phase_grid,
)
from ao_shaping.gui.slm.closed_loop_shaping import (
    AdaptationPolicy,
    CapturedFrame,
    ClosedLoopConfig,
    ClosedLoopRunner,
    FrameGate,
    GateThresholds,
    LoopEvent,
    LoopState,
    OnlineTransferAdapter,
    RoundRecord,
    analysis_grid,
    candidate_digest,
    check_frame,
    compare_to_target,
    describe_gate,
    forward_bias,
    matching_rejected_candidate,
    measured_frame_bias,
    promotion_decision,
    refine_phase,
    reference_ring_mean,
    sample_on_grid,
    score_from_metrics,
    target_field,
    window_contrast_diagnosis,
    window_fraction,
    zero_order_removal_measurement,
)

# --------------------------------------------------------------------------- #
# 测试替身：传感器 40x40，分析窗口 5x5 位于 (8..12, 8..12)
# --------------------------------------------------------------------------- #

_SPAN = 4
_WINDOW = 5
_SENSOR = 40
_CENTRE = (10.0, 10.0)


def _xy() -> np.ndarray:
    return analysis_grid(_CENTRE, _SPAN)


def _target() -> np.ndarray:
    # 采样步长 2 px：±2 px 恰好覆盖 3x3 个采样点。
    return target_field(_xy(), half_width=2.0, half_height=2.0)


def _embed(pattern: np.ndarray) -> np.ndarray:
    """把窗口图案散到取景框的**采样点**上，其余像素为 0。

    闭环只在这批采样点上取强度（``sample_on_grid``），所以画满整个 9x9 物理像素
    会造出"窗口内有一半能量落在非采样点"的假泄漏。
    """
    frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
    grid = _xy()
    rows = grid[..., 1].astype(int)
    cols = grid[..., 0].astype(int)
    frame[rows, cols] = pattern
    return frame


def _blob(offset: float = 1.6) -> np.ndarray:
    """一个偏心的高斯斑：形状与目标明显不符，但峰值足够、不过曝。"""
    grid = _xy()
    gy = grid[..., 1] - _CENTRE[1]
    gx = grid[..., 0] - _CENTRE[0]
    return (
        60.0 * np.exp(-((gx - offset) ** 2 + (gy + offset) ** 2) / (2 * 0.9**2)) + 4.0
    )


def _good() -> np.ndarray:
    return 60.0 * _target() + 6.0


class _Bench:
    """假光路: 第 n 次下发得到的帧由 ``frames(n)`` 决定（n 从 1 开始）。"""

    def __init__(self, frames) -> None:
        self.applied: list[np.ndarray] = []
        self._frames = frames
        self._frame_id = 0
        self.closed = False
        self.opened = 0
        self.calls: list[str] = []
        self.phase_purposes: list[str] = []
        self.frame_purposes: list[str] = []
        self.exposure_ms = 1.0
        self.full_scale = 255.0

    def open(self) -> None:
        self.opened += 1
        self.calls.append("open")

    def describe(self) -> dict:
        self.calls.append("describe")
        return {"name": "fake", "sensor": _SENSOR}

    def apply_phase(self, phase: np.ndarray, *, purpose: str = "candidate") -> str:
        self.calls.append("apply_phase")
        self.phase_purposes.append(purpose)
        self.applied.append(np.array(phase, dtype=np.float64, copy=True))
        return f"phase-{len(self.applied)}"

    def capture(self, *, purpose: str = "candidate") -> CapturedFrame:
        self.calls.append("capture")
        self.frame_purposes.append(purpose)
        self._frame_id += 1
        return CapturedFrame(
            frame=np.asarray(self._frames(len(self.applied)), dtype=np.float64),
            frame_id=self._frame_id,
            exposure_ms=self.exposure_ms,
            full_scale=self.full_scale,
            monotonic_ns=self._frame_id,
        )

    def close(self) -> None:
        self.closed = True


class _ScaledExposureBench(_Bench):
    """帧强度随曝光线性变化，用来验证"前处理改曝光后门禁跟着改口径"。"""

    def __init__(self, frames, *, base_exposure_ms: float = 0.2) -> None:
        super().__init__(frames)
        self.exposure_ms = base_exposure_ms
        self.base_exposure_ms = base_exposure_ms

    def set_exposure(self, exposure_ms: float) -> float:
        self.exposure_ms = float(exposure_ms)
        return self.exposure_ms

    def capture(self) -> CapturedFrame:
        frame = super().capture()
        scale = self.exposure_ms / self.base_exposure_ms
        data = np.clip(np.asarray(frame.frame, dtype=np.float64) * scale, 0.0, 255.0)
        return CapturedFrame(
            frame=data,
            frame_id=frame.frame_id,
            exposure_ms=self.exposure_ms,
            full_scale=frame.full_scale,
            monotonic_ns=frame.monotonic_ns,
        )


class _SquareForward:
    """够用的假物理预测模型：把控制网格池化到分析网格。

    真实 ``FrozenDefocusForward`` 吃 (grid, grid) 相位、吐 (H, W) 相机采样强度，
    两者尺度不同；这个替身用自适应池化复现该映射，好让信赖域测试量的真是控制网格。
    """

    def __init__(self, target: np.ndarray) -> None:
        self.grid_shape = np.asarray(target).shape

    def predict(self, phase, exposure_ms=None):
        import torch
        import torch.nn.functional as F

        p = phase if torch.is_tensor(phase) else torch.as_tensor(np.asarray(phase))
        if p.ndim == 2:
            p = p[None]
        pooled = F.adaptive_avg_pool2d(p, self.grid_shape)
        return 0.5 + 0.5 * torch.tanh(pooled)  # (1, H, W)，取值 0..1


def _config(**overrides) -> ClosedLoopConfig:
    base = dict(
        xy=_xy(),
        target=_target(),
        start_phase=np.zeros((8, 8), dtype=np.float64),
        max_rounds=2,
        candidate_policy="auto",
        adapt=True,
        exposure_ms=1.0,
    )
    base.update(overrides)
    return ClosedLoopConfig(**base)


# --------------------------------------------------------------------------- #
# 门禁
# --------------------------------------------------------------------------- #


def test_gate_accepts_a_clean_frame() -> None:
    gate = check_frame(_embed(_good()), full_scale=255.0, exposure_ms=1.0)
    assert gate.ok, gate.reasons
    assert gate.saturation_pixels == 0
    assert "通过" in describe_gate(gate)


def test_gate_rejects_saturated_frame() -> None:
    frame = _embed(_good())
    frame[5, 5] = 255.0
    gate = check_frame(frame, full_scale=255.0, exposure_ms=1.0)
    assert not gate.ok
    assert gate.reasons == ("saturated",)


def test_gate_rejects_low_signal() -> None:
    gate = check_frame(_embed(_target()) * 5.0, full_scale=255.0, exposure_ms=1.0)
    assert not gate.ok
    assert "low_signal" in gate.reasons


def test_gate_rejects_exposure_mismatch_and_invalid() -> None:
    assert (
        "exposure_mismatch"
        in check_frame(
            _embed(_good()), full_scale=255.0, exposure_ms=3.0, expected_exposure_ms=1.0
        ).reasons
    )
    assert (
        "exposure_invalid"
        in check_frame(_embed(_good()), full_scale=255.0, exposure_ms=0.0).reasons
    )


def test_gate_flags_centroid_jump() -> None:
    frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
    frame[30, 30] = 80.0
    gate = check_frame(
        frame,
        full_scale=255.0,
        exposure_ms=1.0,
        previous_centroid=(2.0, 2.0),
        thresholds=GateThresholds(max_centroid_jump_px=5.0),
    )
    assert "centroid_jump" in gate.reasons
    assert not gate.ok


def test_gate_rejects_empty_and_nonfinite() -> None:
    assert (
        "empty_frame"
        in check_frame(np.zeros((0, 0)), full_scale=255.0, exposure_ms=1.0).reasons
    )
    bad = _embed(_good())
    bad[0, 0] = np.nan
    assert "nonfinite" in check_frame(bad, full_scale=255.0, exposure_ms=1.0).reasons


# --------------------------------------------------------------------------- #
# 网格、目标与分数
# --------------------------------------------------------------------------- #


def test_analysis_grid_matches_transfer_geometry() -> None:
    grid = analysis_grid((100.0, 50.0), 3)
    expected_y, expected_x = np.mgrid[-3:4:2, -3:4:2]
    assert grid.shape == (4, 4, 2)
    np.testing.assert_array_equal(grid[..., 0], expected_x + 100)
    np.testing.assert_array_equal(grid[..., 1], expected_y + 50)


def test_target_field_shapes() -> None:
    rect = _target()
    assert rect.shape == (_WINDOW, _WINDOW)
    assert rect.sum() == 9  # 中心 3x3
    ring = target_field(_xy(), half_width=2.0, half_height=2.0, shape="ring")
    assert ring[2, 2] == 0.0  # 环内挖空
    assert ring.sum() < 10


def test_target_field_rejects_empty_target() -> None:
    with pytest.raises(ValueError):
        target_field(_xy(), half_width=0.1, half_height=0.1, centre_xy=(50.0, 50.0))


def test_score_is_scale_invariant() -> None:
    measured = _good()
    target = _target()
    base = compare_to_target(measured, target)
    scaled = compare_to_target(measured * 7.0, target)
    assert base["correlation"] == pytest.approx(scaled["correlation"])
    assert score_from_metrics(base) == pytest.approx(score_from_metrics(scaled))


def test_score_prefers_the_matching_shape() -> None:
    target = _target()
    good = score_from_metrics(compare_to_target(_good(), target))
    bad = score_from_metrics(compare_to_target(_blob(), target))
    assert good < bad


def test_compare_rejects_degenerate_inputs() -> None:
    with pytest.raises(ValueError):
        compare_to_target(np.zeros_like(_target()), _target())
    with pytest.raises(ValueError):
        compare_to_target(_good()[:2], _target())


def test_compare_subtracts_bias_before_normalising() -> None:
    """偏置是常数平台：不减掉它，relative_l2 下限就是常数场的 0.8000。

    2026-11-28 首轮闭环 9 轮未达标正是这个口径：``predicted platform``
    ≈ 1.4e3 counts 压过窗口均值的 70.7，形状判据被平台钉死。
    """
    target = _target()
    measured = 60.0 * target + 1000.0
    raw = compare_to_target(measured, target)
    clean = compare_to_target(measured, target, bias=1000.0)

    assert raw["relative_l2"] > 0.5  # 平台主导：形状判据不可达
    assert clean["relative_l2"] == pytest.approx(0.0, abs=1e-9)
    assert clean["correlation"] == pytest.approx(1.0, abs=1e-9)
    assert clean["clipped_fraction"] == 0.0


def test_compare_flat_field_branch_is_still_judgeable() -> None:
    """平场不能因为 corr 是 nan 就"跳过"判据：必须落在可判定的低分。"""
    flat = np.full_like(_target(), 7.0)
    entry = compare_to_target(flat, _target())

    assert entry["correlation"] == 0.0
    assert entry["relative_l2"] == pytest.approx(0.8, abs=1e-3)  # 9/25 掩膜
    assert entry["cv_field"] == 0.0
    assert entry["cv_target"] == pytest.approx(np.sqrt(0.36 * 0.64) / 0.36)


def test_compare_reports_cv_field_and_target_semantics() -> None:
    """``cv_field`` 是实测场；``cv_target`` 是目标掩膜。旧键名语义已修正。"""
    measured = _good()
    entry = compare_to_target(measured, _target())

    assert entry["cv_field"] == pytest.approx(measured.std() / measured.mean())
    assert entry["cv_target"] == pytest.approx(np.sqrt(0.36 * 0.64) / 0.36)
    # 兼容别名：旧读法不会拿到"实测 CV"，而是同一口径下的新语义。
    assert entry["cv_prediction"] == pytest.approx(entry["cv_field"])
    assert entry["cv_measured"] == pytest.approx(entry["cv_target"])


def test_compare_reports_clipped_fraction() -> None:
    measured = 60.0 * _target() + 10.0
    measured[0, 0] = 2.0  # 唯一低于偏置的像素
    entry = compare_to_target(measured, _target(), bias=5.0)
    assert entry["clipped_fraction"] == pytest.approx(1.0 / float(measured.size))


def test_forward_bias_reads_params_and_exposure() -> None:
    forward = SimpleNamespace(
        params=SimpleNamespace(background=138.85, bias_counts=1231.09),
        exposure_ms=0.05,
    )
    assert forward_bias(forward) == pytest.approx(138.85 + 1231.09 / 0.05)
    assert forward_bias(forward, 1.0) == pytest.approx(138.85 + 1231.09)
    assert forward_bias(None) == 0.0
    assert forward_bias(SimpleNamespace()) == 0.0


def test_measured_frame_bias_reads_the_frame_itself() -> None:
    """帧本底从帧本身量：8-bit 帧全帧中位 0，模型偏置却是上千 counts/ms。"""
    assert measured_frame_bias(np.zeros((8, 8))) == 0.0
    assert measured_frame_bias(np.full((8, 8), 12.0)) == 12.0

    sparse = np.zeros((8, 8))
    sparse[3:5, 3:5] = 200.0  # 少量亮像素：低分位避开它们
    assert measured_frame_bias(sparse, quantile=25.0) == 0.0


def test_measured_frame_bias_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        measured_frame_bias(np.zeros((8, 8)), quantile=101.0)
    with pytest.raises(ValueError):
        measured_frame_bias(np.zeros((0, 8)))
    with pytest.raises(ValueError):
        measured_frame_bias(np.zeros(8))


def _round_with_cv(cv_field: float, cv_target: float) -> RoundRecord:
    return RoundRecord(
        round_index=0,
        phase_id="p",
        frame_id=0,
        exposure_ms=0.05,
        gate=FrameGate(
            ok=True,
            reasons=(),
            peak=100.0,
            full_scale=255.0,
            saturation_pixels=0,
            centroid_xy=(0.0, 0.0),
            exposure_ms=0.05,
        ),
        metrics={"cv_field": cv_field, "cv_target": cv_target},
    )


def test_window_contrast_diagnosis_reports_large_gap() -> None:
    """窗口 CV 远低于目标 CV 时给出「窗口对比度不足」诊断（报告 §4.6.3）。"""
    rounds = [_round_with_cv(0.61, 1.68)]
    diagnosis = window_contrast_diagnosis(rounds)
    assert diagnosis is not None
    assert "窗口对比度不足" in diagnosis
    assert "0.61" in diagnosis
    assert "1.68" in diagnosis


def test_window_contrast_diagnosis_returns_none_when_reachable() -> None:
    """目标 CV 与窗口 CV 接近时（可达），不误报诊断。"""
    rounds = [_round_with_cv(1.50, 1.68)]
    assert window_contrast_diagnosis(rounds) is None


def test_window_contrast_diagnosis_ignores_metricless_rounds() -> None:
    """无对比度指标的轮次不触发诊断，也不抛错。"""
    gate = FrameGate(
        ok=True,
        reasons=(),
        peak=100.0,
        full_scale=255.0,
        saturation_pixels=0,
        centroid_xy=(0.0, 0.0),
        exposure_ms=0.05,
    )
    rounds = [
        RoundRecord(
            round_index=0, phase_id="p", frame_id=0, exposure_ms=0.05, gate=gate
        )
    ]
    assert window_contrast_diagnosis(rounds) is None


def test_frame_bias_regression_for_the_model_unit_bug() -> None:
    """模型偏置是 counts/ms 速率：减到 8-bit 实测帧上会把整帧裁到 0。"""
    fake = SimpleNamespace(
        params=SimpleNamespace(
            background=138.85016937363386,
            bias_counts=61.55436093324461,
        ),
    )
    assert forward_bias(fake, 0.05) == pytest.approx(1369.94, abs=0.01)

    frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
    grid = _xy()
    frame[grid[..., 1].astype(int), grid[..., 0].astype(int)] = np.array(
        [
            [54.0, 58.0, 62.0, 66.0, 71.0],
            [60.0, 68.0, 78.0, 88.0, 96.0],
            [65.0, 74.0, 86.0, 99.0, 111.0],
            [58.0, 66.0, 75.0, 84.0, 92.0],
            [54.0, 57.0, 61.0, 64.0, 68.0],
        ]
    )
    measured = sample_on_grid(frame, grid)
    target = _target()

    entry = compare_to_target(measured, target, bias=measured_frame_bias(frame))
    assert np.isfinite(entry["relative_l2"])
    assert entry["clipped_fraction"] <= 0.1

    with pytest.raises(ValueError, match="no signal above bias"):
        compare_to_target(measured, target, bias=forward_bias(fake, 0.05))


def test_window_fraction_reports_leakage() -> None:
    frame = _embed(_good())
    fraction = window_fraction(frame, _xy())
    assert fraction == pytest.approx(1.0)
    frame[0, 0] = 500.0  # 窗口外漏光
    assert window_fraction(frame, _xy()) < 1.0


def test_sample_on_grid_rejects_out_of_bounds_window() -> None:
    with pytest.raises(ValueError):
        sample_on_grid(np.zeros((8, 8)), analysis_grid((10.0, 10.0), 4))


# --------------------------------------------------------------------------- #
# 晋级判据与候选生成
# --------------------------------------------------------------------------- #


def test_promotion_requires_a_real_margin() -> None:
    assert promotion_decision(0.50, 0.52, margin=0.01)[0]
    assert not promotion_decision(0.515, 0.52, margin=0.01)[0]
    assert not promotion_decision(0.52, 0.52, margin=0.01)[0]
    assert not promotion_decision(float("nan"), 0.5, margin=0.01)[0]
    assert not promotion_decision(None, 0.5, margin=0.01)[0]


def test_refine_phase_respects_the_trust_region() -> None:
    proposal = refine_phase(
        _SquareForward(_target()),
        _target(),
        np.zeros((8, 8)),
        iterations=5,
        lr=0.5,
        max_step_rad=0.2,
        phase_rms_cap=0.3,
    )
    assert proposal.phase.shape == (8, 8)
    assert len(proposal.history) == 5
    assert proposal.max_step_rad <= 0.2 + 1e-6
    assert proposal.rms_rad <= 0.3 + 1e-6
    assert np.isfinite(proposal.predicted_score)
    assert not np.allclose(proposal.phase, 0.0)


def test_refine_phase_rejects_a_wrong_sized_prediction() -> None:
    class _Mismatch:
        def predict(self, phase, exposure_ms=None):
            import torch

            return torch.zeros((1, 2, 2))

    with pytest.raises(ValueError, match="analysis grid"):
        refine_phase(_Mismatch(), _target(), np.zeros((8, 8)), iterations=2)


def test_refine_phase_follows_the_forward_device() -> None:
    """候选优化器的输入必须落在物理预测模型同一设备上。

    模型在 cuda 而 ``init`` / ``target`` 留在 CPU 时，``_pearson`` 第一次就会抛
    "Expected all tensors to be on the same device"；2026-11-28 的 cuda 口径闭环
    重测第一轮候选正是这样 fault 的。调用方不传 ``device`` 时必须跟随 ``forward``。
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    target = _target()

    class _CudaBoundForward:
        device = torch.device("cuda")

        def predict(self, phase, exposure_ms=None):
            # 只断言设备，不做真实光路计算：这里要钉的是设备，不是数值。
            import torch.nn.functional as F

            assert phase.device.type == "cuda", f"phase on {phase.device}"
            return F.adaptive_avg_pool2d((phase * phase)[None, None], target.shape)[0]

    proposal = refine_phase(_CudaBoundForward(), target, np.zeros((8, 8)), iterations=3)
    assert proposal.phase.shape == (8, 8)
    assert np.isfinite(proposal.predicted_score)


def test_config_allows_control_grid_different_from_analysis_grid() -> None:
    # SLM 控制网格 (grid_size) 与相机分析窗口 (span) 尺度不同，不能要求同形。
    cfg = _config(start_phase=np.zeros((8, 8)))
    assert cfg.start_phase.shape == (8, 8)
    assert cfg.xy.shape[:2] == (_WINDOW, _WINDOW)
    with pytest.raises(ValueError, match="2-D control-grid"):
        _config(start_phase=np.zeros((2, 8, 8)))
    with pytest.raises(ValueError, match="candidate_policy"):
        _config(candidate_policy="maybe")
    with pytest.raises(ValueError, match="exposure_ms"):
        _config(exposure_ms=0.0)


# --------------------------------------------------------------------------- #
# 编排：接受、回滚、门禁、确认
# --------------------------------------------------------------------------- #


def test_runner_accepts_only_a_measured_improvement() -> None:
    bench = _Bench(lambda n: _embed(_blob()) if n == 1 else _embed(_good()))
    runner = ClosedLoopRunner(
        bench, config=_config(max_rounds=1), forward=_SquareForward(_target())
    )
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    baseline, round_one = summary.rounds
    assert baseline.decision == "baseline"
    assert round_one.decision == "auto"
    assert round_one.measured_score is not None
    assert round_one.measured_score < baseline.measured_score
    assert round_one.predicted_score is not None  # 模型估计与实测分开留档
    assert summary.applied_score == pytest.approx(round_one.measured_score)
    assert bench.closed


def test_runner_keeps_flat_and_best_frames_from_real_frames() -> None:
    """平相位起点: 基准轮给 F0 帧, 被接受且更好的候选轮同步刷新最优帧。"""
    bench = _Bench(lambda n: _embed(_blob()) if n == 1 else _embed(_good()))
    runner = ClosedLoopRunner(
        bench, config=_config(max_rounds=1), forward=_SquareForward(_target())
    )
    summary = runner.run()

    baseline, round_one = summary.rounds
    assert summary.flat_frame is not None
    assert summary.flat_frame_id == baseline.frame_id
    assert summary.flat_frame.shape == (_SENSOR, _SENSOR)
    assert summary.best_frame is not None
    assert summary.best_frame_id == round_one.frame_id
    assert not np.shares_memory(summary.best_frame, summary.flat_frame)


def test_runner_does_not_replace_best_frame_with_a_rejected_candidate() -> None:
    """候选实测没改善 -> 拒绝, 最优帧仍是被接受的那一轮 (这里就是基准轮)。"""
    bench = _Bench(lambda n: _embed(_good()) if n == 1 else _embed(_blob()))
    runner = ClosedLoopRunner(
        bench, config=_config(max_rounds=1), forward=_SquareForward(_target())
    )
    summary = runner.run()

    baseline, round_one = summary.rounds
    assert round_one.decision == "reject"
    assert summary.best_frame_id == baseline.frame_id
    assert summary.flat_frame_id == baseline.frame_id


def test_runner_does_not_treat_a_nonzero_start_phase_as_flate_frame() -> None:
    """非全零起点不是平相位, 不能当 F0; 最优帧照常保存。"""
    bench = _Bench(lambda n: _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=2, start_phase=np.full((8, 8), 0.3)),
        forward=_SquareForward(_target()),
    )
    summary = runner.run()

    assert summary.flat_frame is None
    assert summary.flat_frame_id is None
    assert summary.best_frame is not None
    assert summary.best_frame_id == summary.rounds[0].frame_id


def test_runner_auto_expose_updates_gate_exposure_and_reports_probe() -> None:
    """前处理把曝光挪走后，门禁必须按**生效曝光**判定，不能仍拿请求值。"""
    bench = _ScaledExposureBench(lambda n: _embed(_good()))
    events: list = []
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=1,
            adapt=False,
            exposure_ms=0.2,
            auto_expose=True,
            auto_expose_target_fraction=0.8,
            auto_expose_band=0.15,
        ),
        forward=_SquareForward(_target()),
        on_event=events.append,
    )
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    assert summary.rounds[0].gate.ok, summary.rounds[0].gate.reasons
    assert "exposure_mismatch" not in summary.rounds[0].gate.reasons
    assert summary.rounds[0].exposure_ms == pytest.approx(0.8 * 255.0 / (66.0 / 0.2))
    exposure_events = [event for event in events if event.kind == "exposure"]
    assert len(exposure_events) == 1
    assert exposure_events[0].payload["ok"] is True


def test_runner_auto_expose_failure_faults_before_baseline() -> None:
    bench = _ScaledExposureBench(lambda n: _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=1,
            adapt=False,
            auto_expose=True,
            auto_expose_target_fraction=0.8,
            auto_expose_max_steps=1,
        ),
        forward=_SquareForward(_target()),
    )
    summary = runner.run()

    assert summary.state is LoopState.FAULT
    assert "自动曝光未取得可用工作点" in summary.reason
    assert summary.rounds == []
    assert bench.closed


def test_runner_opens_the_bench_before_any_device_call() -> None:
    """设备必须先 open 再 describe/下发/采集: 真实 HardwareBench 的硬契约。"""
    bench = _Bench(lambda n: _embed(_good()))
    runner = ClosedLoopRunner(
        bench, config=_config(max_rounds=1), forward=_SquareForward(_target())
    )
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    assert bench.opened == 1
    assert bench.calls[0] == "open"
    assert bench.calls.count("open") == 1
    # 所有设备调用都排在 open 之后 (没有第二次 open 混在中间)。
    assert bench.calls.index("describe") > bench.calls.index("open")
    assert bench.closed


def test_runner_reports_a_failed_open_without_touching_the_device() -> None:
    """open 失败要落成可读故障, 且不得再下发相位或采集。"""

    class _NoDeviceBench(_Bench):
        def open(self) -> None:
            super().open()
            raise RuntimeError("SLM 驱动板无应答")

    bench = _NoDeviceBench(lambda n: _embed(_good()))
    runner = ClosedLoopRunner(
        bench, config=_config(max_rounds=1), forward=_SquareForward(_target())
    )
    summary = runner.run()

    assert summary.state is LoopState.FAULT
    assert "SLM 驱动板无应答" in summary.reason
    assert bench.applied == []
    assert "apply_phase" not in bench.calls
    assert "capture" not in bench.calls
    assert bench.closed


def test_runner_rolls_back_a_worse_candidate() -> None:
    start = np.zeros((8, 8), dtype=np.float64)
    # 基线是好形状（低分），每个候选都更差（blob，高分）→ 全部拒绝。
    bench = _Bench(lambda n: _embed(_good()) if n == 1 else _embed(_blob()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=5, max_rounds_without_improvement=2),
        forward=_SquareForward(_target()),
    )
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    assert "未被接受" in summary.reason
    assert [r.decision for r in summary.rounds[1:]] == ["reject", "reject"]
    assert np.allclose(summary.applied_phase, start)
    # 每轮候选之后都重新下发已确认相位：最后落在起始相位上。
    assert np.allclose(bench.applied[-1], start)


def test_runner_dedupes_a_rejected_candidate_instead_of_burning_rounds() -> None:
    """被拒候选下一轮又被生成时必须不下发，而不是静默消耗轮次。

    2026-11-28 实测：冻结 forward + 回滚到同一 best ⇒ 每轮 ``refine_phase`` 输入
    完全相同 ⇒ 候选相位逐字节相同，8 轮里 7 轮重复下发同一张相位，采集时间全被
    浪费。这里钉住三件事：命中后不落帧、只发 ``duplicate_candidate``、连续 3 次
    以非 FAULT 结束（交给会话的人工重试/跳过）。
    """
    start = np.zeros((8, 8), dtype=np.float64)
    bench = _Bench(lambda n: _embed(_blob()))  # 每轮都同形状 ⇒ 每轮都被拒
    events: list[LoopEvent] = []
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=8,
            auto_accept_margin=1e-6,
            reject_duplicate_candidates=True,
            max_consecutive_duplicate_candidates=3,
        ),
        forward=_SquareForward(_target()),
        on_event=events.append,
    )
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    assert "连续 3 次候选与已被拒相位相同" in summary.reason
    # 基线 + 第一轮有帧/记录；重复轮次不下发、不采集。回滚恢复写入同样配帧
    # （每次 SLM 写入须配 CCD 帧），所以捕获 = 基线 1 + 候选 1 + 回滚 1。
    assert [r.decision for r in summary.rounds] == ["baseline", "reject"]
    assert bench.calls.count("capture") == 3
    assert bench.phase_purposes == ["candidate", "candidate", "rollback"]
    assert bench.frame_purposes == ["candidate", "candidate", "rollback"]
    duplicates = [e for e in events if e.kind == "duplicate_candidate"]
    assert [e.payload["consecutive"] for e in duplicates] == [1, 2, 3]
    assert duplicates[0].payload["phase_sha256"] == candidate_digest(bench.applied[1])
    assert duplicates[0].payload["matches_round"] == 1
    assert np.allclose(summary.applied_phase, start)


def test_runner_pairs_every_rollback_write_with_a_frame() -> None:
    """硬约束「每次 SLM 写入须配 CCD 帧并落盘」覆盖回滚恢复写入。

    回滚（reject 后恢复已确认相位）也是一次真实 SLM 写入，不是候选观测；
    但它同样必须配帧，使审计能按 phase/frame 逐条 1:1 配对。这里钉住：
    每个 ``apply_phase`` 都有且只有一个对应 ``capture``，且 ``purpose``
    逐条一致（candidate 候选观测 / rollback 恢复现场）。
    """
    bench = _Bench(lambda n: _embed(_blob()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=3, auto_accept_margin=1e-6, max_rounds_without_improvement=9
        ),
        forward=_SquareForward(_target()),
    )
    runner.run()

    # 写入与配帧严格 1:1；purpose 逐条对应（含回滚的 rollback 标记）。
    assert len(bench.phase_purposes) == len(bench.frame_purposes)
    assert bench.phase_purposes == bench.frame_purposes
    assert "rollback" in bench.phase_purposes  # 至少发生一次回滚
    # 每个候选写入后跟一次候选帧；回滚写入后跟一次回滚帧。
    for purpose in bench.phase_purposes:
        assert purpose in ("candidate", "rollback")
    """去重是显式开关：默认关闭时必须保留旧行为（每次都下发）。"""
    bench = _Bench(lambda n: _embed(_blob()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=3, auto_accept_margin=1e-6, max_rounds_without_improvement=9
        ),
        forward=_SquareForward(_target()),
    )
    summary = runner.run()

    assert [r.decision for r in summary.rounds] == [
        "baseline",
        "reject",
        "reject",
        "reject",
    ]
    # 每次候选写入配帧（4 轮），每次 reject 回滚恢复也配帧（3 次）。
    assert bench.calls.count("capture") == 7
    assert bench.phase_purposes == [
        "candidate",
        "candidate",
        "rollback",
        "candidate",
        "rollback",
        "candidate",
        "rollback",
    ]
    assert bench.frame_purposes == bench.phase_purposes


def test_tolerance_match_accepts_near_duplicates_and_rejects_distinct_phases() -> None:
    """容差判等只吞「回滚同一 best 后的数值噪声」，不吞真不同的候选。"""
    base = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    near = (base + np.float32(5.0e-4)).astype(np.float32)
    near[3, 3] += np.float32(5.0e-4)
    digest = candidate_digest(base)
    hashes = {digest: 7}
    phases = {digest: base}

    match = matching_rejected_candidate(near, hashes, phases, 0.01)
    assert match is not None
    assert match[0] == digest
    assert match[1] == 7
    assert match[2] == pytest.approx(1.0e-3, abs=1e-6)
    # 逐字节指纹漏掉的正是这种情形（2026-11-30 实测 sha256 不同、corr 1.0000）。
    assert candidate_digest(near) != digest

    assert (
        matching_rejected_candidate(base + np.float32(0.2), hashes, phases, 0.01)
        is None
    )
    # 容差 0 退化为逐字节判等，旧行为不变。
    assert matching_rejected_candidate(near, hashes, phases, 0.0) is None
    assert matching_rejected_candidate(base, hashes, phases, 0.0) is None


def test_runner_dedupes_a_near_identical_rejected_candidate_within_tolerance() -> None:
    """被拒候选重新生成时只差 ≤1.2e-3 rad（实测），容差判等必须认得出来。

    2026-11-30 会话里第 3–8 轮的候选与首轮被拒候选 ``max|Δ| ≤ 1.2e-3`` rad，
    逐字节 sha256 判等全部漏判，6 轮设备时间被静默烧掉。
    """
    probe_bench = _Bench(lambda n: _embed(_blob()))
    probe = ClosedLoopRunner(
        probe_bench,
        config=_config(
            max_rounds=2, auto_accept_margin=1e-6, max_rounds_without_improvement=9
        ),
        forward=_SquareForward(_target()),
    )
    probe.run()
    candidate = np.asarray(probe_bench.applied[1], dtype=np.float32)

    noisy = (candidate + np.float32(5.0e-4)).astype(np.float32)
    noisy_digest = candidate_digest(noisy)
    assert candidate_digest(candidate) != noisy_digest
    bench = _Bench(lambda n: _embed(_blob()))
    events: list[LoopEvent] = []
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=8,
            auto_accept_margin=1e-6,
            max_rounds_without_improvement=9,
            reject_duplicate_candidates=True,
            max_consecutive_duplicate_candidates=3,
            rejected_candidate_hashes={noisy_digest: 7},
            rejected_candidate_phases={noisy_digest: noisy},
        ),
        forward=_SquareForward(_target()),
        on_event=events.append,
    )
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    assert [r.decision for r in summary.rounds] == ["baseline"]
    assert bench.calls.count("capture") == 1
    duplicates = [e for e in events if e.kind == "duplicate_candidate"]
    assert [e.payload["consecutive"] for e in duplicates] == [1, 2, 3]
    assert duplicates[0].payload["matched_phase_sha256"] == noisy_digest
    assert duplicates[0].payload["phase_sha256"] != noisy_digest
    assert duplicates[0].payload["matches_round"] == 7
    assert duplicates[0].payload["max_abs_delta_rad"] == pytest.approx(5.0e-4, rel=0.05)


def test_runner_refuses_to_accept_a_gate_failed_frame() -> None:
    def frames(n: int) -> np.ndarray:
        if n == 1:
            return _embed(_good())
        saturated = _embed(_good())
        saturated[2, 2] = 255.0
        return saturated

    bench = _Bench(frames)
    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=8, max_consecutive_gate_failures=2),
        forward=_SquareForward(_target()),
    )
    summary = runner.run()

    assert summary.state is LoopState.FAULT
    assert "帧门禁" in summary.reason
    failed = [r for r in summary.rounds if r.decision == "gate_fail"]
    assert len(failed) == 2
    assert all(r.measured_score is None for r in failed)
    # 门禁失败后回滚：设备上的最后一个相位仍是起点相位。
    assert np.allclose(bench.applied[-1], summary.applied_phase)


def test_runner_faults_when_the_baseline_frame_fails_the_gate() -> None:
    saturated = _embed(_good())
    saturated[0, 0] = 255.0
    bench = _Bench(lambda n: saturated)
    references = []
    forward = _SquareForward(_target())
    forward.align_reference_frame = lambda frame: references.append(frame)
    runner = ClosedLoopRunner(bench, config=_config(), forward=forward)
    summary = runner.run()

    assert summary.state is LoopState.FAULT
    assert "起点相位" in summary.reason
    assert summary.applied_phase is None
    assert bench.closed
    assert not references


@pytest.mark.parametrize("flat_start", [True, False])
def test_runner_only_aligns_origin_from_zero_phase_reference(flat_start: bool) -> None:
    references = []
    forward = _SquareForward(_target())
    forward.align_reference_frame = lambda frame: references.append(np.array(frame))
    frame = _embed(_blob())
    runner = ClosedLoopRunner(
        _Bench(lambda n: frame),
        config=_config(
            start_phase=np.zeros((8, 8)) if flat_start else np.ones((8, 8)),
            max_rounds=1,
        ),
        forward=forward,
    )
    summary = runner.run()
    assert summary.state is not LoopState.FAULT
    assert len(references) == int(flat_start)
    if flat_start:
        np.testing.assert_array_equal(references[0], summary.flat_frame)


def test_runner_waits_for_operator_confirmation() -> None:
    bench = _Bench(lambda n: _embed(_blob()) if n == 1 else _embed(_good()))
    holder: dict[str, ClosedLoopRunner] = {}

    def on_event(event) -> None:
        if event.kind == "awaiting_decision":
            holder["runner"].request_accept()

    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=1, candidate_policy="confirm"),
        forward=_SquareForward(_target()),
        on_event=on_event,
    )
    holder["runner"] = runner
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    assert summary.rounds[1].decision == "accept"


def test_runner_stop_during_confirmation_keeps_the_applied_phase() -> None:
    bench = _Bench(lambda n: _embed(_blob()) if n == 1 else _embed(_good()))
    holder: dict[str, ClosedLoopRunner] = {}

    def on_event(event) -> None:
        if event.kind == "awaiting_decision":
            holder["runner"].request_stop()

    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=1, candidate_policy="confirm"),
        forward=_SquareForward(_target()),
        on_event=on_event,
    )
    holder["runner"] = runner
    summary = runner.run()

    assert summary.state is LoopState.STOPPED
    assert "停止" in summary.reason
    assert np.allclose(bench.applied[-1], summary.applied_phase)


def test_runner_registers_training_samples_only_from_accepted_rounds() -> None:
    class _SpyAdapter:
        def __init__(self) -> None:
            self.added: list[dict] = []

        def ready(self) -> bool:
            return False

        def refit(self):  # pragma: no cover - ready() 恒 False
            raise AssertionError("adapter must not refit while not ready")

        def add_round(self, **kwargs):
            self.added.append(kwargs)
            return "sample_0000.npz"

        def forward(self, xy):
            return None

    spy = _SpyAdapter()
    # 基线差 → 第 1 轮好（接受）→ 第 2 轮差（拒绝）。
    bench = _Bench(lambda n: _embed(_blob()) if n in {1, 3} else _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=2, validation_every=0),
        forward=_SquareForward(_target()),
        adapter=spy,
    )
    summary = runner.run()

    assert [r.decision for r in summary.rounds[1:]] == ["auto", "reject"]
    assert len(spy.added) == 1
    assert spy.added[0]["split"] == "train"
    assert spy.added[0]["label"] == "round_01"
    assert spy.added[0]["full_scale"] == pytest.approx(255.0)


def test_runner_registers_gate_passed_rejected_rounds_when_enabled() -> None:
    """开关打开后，门禁通过但被拒的轮次也登记；下发仍回滚到已确认相位。"""

    class _SpyAdapter:
        def __init__(self) -> None:
            self.added: list[dict] = []

        def ready(self) -> bool:
            return False

        def refit(self):  # pragma: no cover - ready() 恒 False
            raise AssertionError("adapter must not refit while not ready")

        def add_round(self, **kwargs):
            self.added.append(kwargs)
            return "sample_0000.npz"

        def forward(self, xy):
            return None

    spy = _SpyAdapter()
    bench = _Bench(lambda n: _embed(_blob()) if n in {1, 3} else _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=2,
            validation_every=0,
            register_rejected_samples=True,
        ),
        forward=_SquareForward(_target()),
        adapter=spy,
    )
    summary = runner.run()

    assert [r.decision for r in summary.rounds[1:]] == ["auto", "reject"]
    assert [row["label"] for row in spy.added] == ["round_01", "rejected_round_02"]
    assert all(row["split"] == "train" for row in spy.added)
    assert np.allclose(bench.applied[-1], summary.applied_phase)


def test_export_checkpoint_handles_missing_registration(tmp_path: Path) -> None:
    """适配产物可能没有配准位移；写出 None 而不是 float(None) 抛错。

    2026-11-27 实验：适配晋级后 ``registration_value=None``，原实现
    ``float(...)`` 在写完空目录后抛 TypeError，整场闭环进入 FAULT。
    """
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path / "original",
        session_dir=tmp_path / "session",
        span=4,
        device="cpu",
    )
    comps = SimpleNamespace(
        matrix=np.zeros((2, 2)),
        old=SimpleNamespace(grid_size=2, fft_size=1024, pixel_samples=1),
        model=SimpleNamespace(registration_value=None),
    )
    entry = {"parameters": {}}

    path = adapter._export_checkpoint(entry, comps) / "frozen_parameters.json"
    assert (
        json.loads(path.read_text(encoding="utf-8"))["registration_shift_ccd_px"]
        is None
    )

    comps.model.registration_value = (1.5, -2.5)
    path = adapter._export_checkpoint(entry, comps) / "frozen_parameters.json"
    assert json.loads(path.read_text(encoding="utf-8"))[
        "registration_shift_ccd_px"
    ] == [1.5, -2.5]


def test_export_checkpoint_keeps_the_source_physical_model_configuration(
    tmp_path: Path,
) -> None:
    """布局 / 配准尺度 / 相位增益取自源检查点，entry 里的旧默认值不得覆盖。"""
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        load_frozen_parameters,
    )

    source = tmp_path / "source"
    source.mkdir()
    (source / "frozen_parameters.json").write_text(
        json.dumps(
            dict(
                defocus_diopter=0.25,
                origin=[1360.0, 1020.0],
                amplitude_center=[960.0, 600.0],
                amplitude_width=[400.0, 300.0],
                residual_noll_radians={str(j): 0.0 for j in range(5, 12)},
                gain=1.0,
                background=0.0,
                sigma_ccd_px=0.0,
                ramp_matrix=[[0.0, 1.0], [1.0, 0.0]],
                grid_size=1920,
                fft_size=2048,
                pixel_samples=3,
                command_panel_layout="center_padded",
                phase_gain=0.87,
                registration_scale=1.21,
            )
        ),
        encoding="utf-8",
    )
    old = load_frozen_parameters(source)
    adapter = OnlineTransferAdapter(
        checkpoint=source,
        session_dir=tmp_path / "session",
        span=_SPAN,
        device="cpu",
    )
    comps = SimpleNamespace(
        matrix=np.asarray(old.ramp_matrix, dtype=float),
        old=old,
        model=SimpleNamespace(registration_value=(1.5, -2.5)),
    )
    entry = {
        "parameters": dict(
            defocus_diopter=0.31,
            origin=[1.0, 2.0],
            amplitude_center=[3.0, 4.0],
            amplitude_width=[5.0, 6.0],
            residual_noll_radians={},
            gain=1.0,
            background=0.0,
            sigma_ccd_px=0.0,
            # 旧默认值：导出必须让源检查点胜出。
            command_panel_layout="control_grid",
            phase_gain=1.0,
            registration_scale=1.0,
            grid_size=128,
            fft_size=1024,
        )
    }

    promoted = adapter._export_checkpoint(entry, comps)
    exported = json.loads((promoted / "frozen_parameters.json").read_text(encoding="utf-8"))
    assert exported["command_panel_layout"] == "center_padded"
    assert exported["phase_gain"] == pytest.approx(0.87)
    assert exported["registration_scale"] == pytest.approx(1.21)
    assert exported["grid_size"] == 1920
    assert exported["fft_size"] == 2048
    assert exported["ramp_matrix"] == comps.matrix.tolist()
    # 拟合输出仍然生效，只有物理预测模型配置取自源。
    assert exported["defocus_diopter"] == pytest.approx(0.31)

    reloaded = load_frozen_parameters(promoted)
    assert reloaded.command_panel_layout == "center_padded"
    assert reloaded.registration_scale == pytest.approx(1.21)
    assert reloaded.phase_gain == pytest.approx(0.87)
    assert reloaded.grid_size == 1920
    assert reloaded.fft_size == 2048
    assert [list(row) for row in reloaded.ramp_matrix] == comps.matrix.tolist()


def test_runner_reserves_declared_validation_rounds() -> None:
    class _SpyAdapter:
        def __init__(self) -> None:
            self.splits: list[str] = []

        def ready(self) -> bool:
            return False

        def refit(self):  # pragma: no cover
            raise AssertionError

        def add_round(self, **kwargs):
            self.splits.append(kwargs["split"])
            return "x.npz"

        def forward(self, xy):
            return None

    spy = _SpyAdapter()
    bench = _Bench(lambda n: _embed(_blob()) if n == 1 else _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=2, validation_every=2),
        forward=_SquareForward(_target()),
        adapter=spy,
    )
    runner.run()
    # 第 2 个被接受的轮次留作验证族，绝不进训练。
    assert spy.splits == ["train", "validation"]


# --------------------------------------------------------------------------- #
# 在线适配器（只测磁盘契约与"没有标定就不适配"）
# --------------------------------------------------------------------------- #


def test_adapter_without_calibration_stays_insufficient(tmp_path: Path) -> None:
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path / "ckpt", session_dir=tmp_path / "session", span=_SPAN
    )
    assert not adapter.seeded
    assert not adapter.ready()
    result = adapter.refit()
    assert result.status == "insufficient"
    assert "标定" in result.detail
    assert not result.promoted


def test_adapter_seed_reports_missing_reference(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text("[]", encoding="utf-8")
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path / "ckpt",
        session_dir=tmp_path / "session",
        span=_SPAN,
        source_dataset=source,
    )
    assert not adapter.seeded
    assert adapter.seed_error is not None and "reference_start" in adapter.seed_error


def test_adapter_writes_a_replayable_dataset(tmp_path: Path) -> None:
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path / "ckpt", session_dir=tmp_path / "session", span=_SPAN
    )
    name = adapter.add_round(
        phase=np.zeros((8, 8)),
        frame=_embed(_good()),
        exposure_ms=2.0,
        spot_xy=_CENTRE,
        label="round_01",
    )
    payload = np.load(tmp_path / "session" / name)
    assert set(payload.files) == {"model_phase", "raw_frames"}
    assert payload["model_phase"].shape == (8, 8)
    assert payload["raw_frames"].shape == (1, _SENSOR, _SENSOR)
    assert payload["raw_frames"].dtype == np.uint8

    manifest = __import__("json").loads(
        (tmp_path / "session" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest[-1]["split"] == "train"
    assert manifest[-1]["exposure_ms"] == pytest.approx(2.0)
    assert adapter.counts() == (1, 0)


def test_adapter_keeps_16bit_rows_above_8bit_scale(tmp_path: Path) -> None:
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path / "ckpt", session_dir=tmp_path / "session", span=_SPAN
    )
    name = adapter.add_round(
        phase=np.zeros((8, 8)),
        frame=_embed(_good()),
        exposure_ms=1.0,
        spot_xy=_CENTRE,
        label="round_01",
        full_scale=4095.0,
    )
    payload = np.load(tmp_path / "session" / name)
    assert payload["raw_frames"].dtype == np.uint16
    rows = __import__("json").loads(
        (tmp_path / "session" / "manifest.json").read_text(encoding="utf-8")
    )
    assert rows[-1]["full_scale"] == pytest.approx(4095.0)
    # 帧按 12-bit 满量程记录（dtype=uint16 但值在 0..4095）——这是真实 Mono12
    # 采集的形状；valid 用 full_scale 作比例基准，此行必须仍然有效。
    from ao_shaping.tools.slm.transfer.fit import valid

    assert valid(rows[-1])


def test_adapter_round_files_do_not_overwrite_seeded_payloads(tmp_path: Path) -> None:
    """实测轮次必须避开种子行已占用的 ``sample_NNNN.npz`` 名字。

    2026-11-28 的 cuda 口径重测：种子标定行 sample_0000..0013 被前几轮的实测载荷
    逐个覆盖（含 reference_start 与 ramp_*），第 4 轮起 refit 失败于
    ``nonfinite validation quality``。
    """

    source = tmp_path / "source"
    source.mkdir()
    seeded: dict[str, bytes] = {}
    for index in range(2):
        name = f"sample_{index:04d}.npz"
        np.savez_compressed(
            source / name,
            model_phase=np.full((8, 8), float(index)),
            raw_frames=np.ones((1, _SENSOR, _SENSOR), dtype=np.uint8),
        )
        seeded[name] = (source / name).read_bytes()
    (source / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "file": "sample_0000.npz",
                    "label": "reference_start",
                    "split": "calibration",
                },
                {
                    "file": "sample_0001.npz",
                    "label": "ramp_x_64_-1",
                    "split": "calibration",
                },
            ]
        ),
        encoding="utf-8",
    )
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path / "ckpt",
        session_dir=tmp_path / "session",
        span=_SPAN,
        source_dataset=source,
    )
    assert adapter.seeded
    name = adapter.add_round(
        phase=np.zeros((8, 8)),
        frame=_embed(_good()),
        exposure_ms=1.0,
        spot_xy=_CENTRE,
        label="round_01",
    )
    assert name == "sample_0002.npz"
    for file, payload in seeded.items():
        assert (tmp_path / "session" / file).read_bytes() == payload


def test_adapter_rejects_bad_round_arguments(tmp_path: Path) -> None:
    adapter = OnlineTransferAdapter(
        checkpoint=tmp_path / "ckpt", session_dir=tmp_path / "session", span=_SPAN
    )
    with pytest.raises(ValueError):
        adapter.add_round(
            phase=np.zeros((8, 8)),
            frame=_embed(_good()),
            exposure_ms=0.0,
            spot_xy=_CENTRE,
            label="x",
        )
    with pytest.raises(ValueError):
        adapter.add_round(
            phase=np.zeros((8, 8)),
            frame=_embed(_good()),
            exposure_ms=1.0,
            spot_xy=_CENTRE,
            label="x",
            split="test",
        )


# --------------------------------------------------------------------------- #
# 热启动：上一次最优相位复用 + 当场判比
# --------------------------------------------------------------------------- #


def _gaussian_frame(n: int = 160, shift: float = 0.0) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    cx = n / 2.0 + shift
    cy = n / 2.0
    return 100.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 12.0**2)) + 2.0


def test_resample_phase_grid_wraps_the_seam() -> None:
    phase = np.linspace(0.0, 2 * np.pi, 16, endpoint=False).reshape(4, 4)
    small = resample_phase_grid(phase, 4)
    np.testing.assert_allclose(small, phase, atol=1e-6)
    big = resample_phase_grid(phase, 8)
    assert big.shape == (8, 8)
    assert np.isfinite(big).all()
    assert ((big >= 0) & (big < 2 * np.pi)).all()


def test_load_warm_start_fails_closed_without_sidecar(tmp_path: Path) -> None:
    loaded = load_warm_start(tmp_path, grid_size=8)
    assert not loaded.ok
    assert "没有最优相位侧车" in loaded.reason


def test_load_warm_start_resamples_phase_and_reads_reference(tmp_path: Path) -> None:
    from ao_shaping.tools.slm.transfer import optical_probe

    phase = np.linspace(0.0, 2 * np.pi, 64, endpoint=False).reshape(8, 8)
    reference = _gaussian_frame()
    assert optical_probe.save_best_phase_frame(
        tmp_path,
        phase_grid=phase,
        prediction=reference,
        exposure_ms=0.05,
        zero_xy=(80.0, 80.0),
    )
    loaded = load_warm_start(tmp_path, grid_size=16)
    assert loaded.ok, loaded.reason
    warm = loaded.warm_start
    assert warm is not None
    assert warm.phase.shape == (16, 16)
    assert warm.reference_prediction is not None
    assert warm.reference_prediction.shape == reference.shape
    assert warm.exposure_ms == 0.05
    assert warm.zero_xy == (80.0, 80.0)


def test_judge_warm_start_uses_calibrated_ncc_floor_and_drift(tmp_path: Path) -> None:
    from ao_shaping.tools.slm.transfer import optical_probe

    # 两处阈值必须同一口径（2026-12-08 真机标定值）。
    assert DEFAULT_MIN_SIMILARITY == optical_probe.DEFAULT_MIN_BEST_SIMILARITY
    assert DEFAULT_MAX_DRIFT_PX == optical_probe.DEFAULT_MAX_BEST_DRIFT_PX
    assert (DEFAULT_MIN_SIMILARITY, DEFAULT_MAX_DRIFT_PX) == (0.70, 12.0)

    reference = _gaussian_frame()
    assert optical_probe.save_best_phase_frame(
        tmp_path, phase_grid=np.zeros((8, 8)), prediction=reference
    )
    loaded = load_warm_start(tmp_path, grid_size=8)
    assert loaded.ok
    warm = loaded.warm_start
    assert warm is not None
    ok = judge_warm_start(_gaussian_frame(shift=3.0), warm)
    assert ok.ok, ok.reason
    assert ok.reference_kind == "prediction"
    assert ok.similarity is not None and ok.similarity > 0.85

    # 预测参照不验二阶矩：斑宽变大不再否决（旧门会把真机正样本全部判死）。
    yy, xx = np.mgrid[0:160, 0:160]
    broad = 100.0 * np.exp(
        -((xx - 80.0) ** 2 + (yy - 80.0) ** 2) / (2 * 30.0**2)
    ) + 2.0
    assert judge_warm_start(broad, warm).ok

    # 真正否决的是 12 px 以上的整体错位与 NCC 太低（无光帧）。
    far = judge_warm_start(_gaussian_frame(shift=16.0), warm)
    assert not far.ok
    blank = judge_warm_start(np.zeros((160, 160)), warm)
    assert not blank.ok


def test_runner_reuses_warm_phase_when_verdict_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    warm = WarmStart(phase=np.full((8, 8), 1.2), reference_prediction=_gaussian_frame())
    monkeypatch.setattr(
        _cl_module,
        "judge_warm_start",
        lambda frame, ws: WarmStartVerdict(True, "复用起点成立"),
    )
    bench = _Bench(lambda n: _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=1, warm_start=warm),
        forward=_SquareForward(_target()),
    )
    summary = runner.run()
    assert summary.state is LoopState.STOPPED
    assert summary.warm_start_detail == "复用起点成立"
    assert summary.rounds[0].frame_id == 1  # 直接复用判比帧，不再采一次基准
    np.testing.assert_allclose(bench.applied[0], warm.phase)
    assert summary.flat_frame is None  # 复用相位不是 F0，不得冒充平场基准


def test_warm_rejection_faults_when_zero_phase_cannot_be_exposed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warm = WarmStart(phase=np.full((8, 8), 1.2), reference_prediction=_gaussian_frame())
    monkeypatch.setattr(
        _cl_module, "judge_warm_start", lambda frame, ws: WarmStartVerdict(False, "光路已变")
    )
    frame = _embed(_good())
    bench = _ScaledExposureBench(lambda n: frame if np.any(bench.applied[-1]) else np.zeros_like(frame))
    events: list[LoopEvent] = []
    summary = ClosedLoopRunner(
        bench,
        config=_config(warm_start=warm, auto_expose=True, exposure_ms=0.2),
        forward=_SquareForward(_target()),
        on_event=events.append,
    ).run()

    assert [e.kind for e in events if e.kind in {"exposure", "warm_start"}] == [
        "exposure", "warm_start", "exposure"
    ]
    assert summary.state is LoopState.FAULT
    assert "自动曝光未取得可用工作点" in summary.reason
    assert summary.rounds == []
    assert not np.any(bench.applied[-1])
    assert bench.closed


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_candidate_capture_failure_restores_baseline_and_closes(cleanup_fails: bool) -> None:
    class FailingBench(_Bench):
        def close(self) -> None:
            super().close()
            if cleanup_fails:
                raise RuntimeError("关闭失败")

    def frames(n: int) -> np.ndarray:
        if n == 2:
            raise RuntimeError("候选采集失败")
        if n == 3 and cleanup_fails:
            raise RuntimeError("回滚采集失败")
        return _embed(_good())

    bench = FailingBench(frames)
    summary = ClosedLoopRunner(
        bench, config=_config(adapt=False), forward=_SquareForward(_target())
    ).run()

    assert summary.state is LoopState.FAULT
    assert "候选采集失败" in summary.reason
    assert bench.phase_purposes == bench.frame_purposes == ["candidate", "candidate", "rollback"]
    np.testing.assert_array_equal(bench.applied[-1], bench.applied[0])
    assert bench.closed


def test_runner_falls_back_to_zero_phase_and_records_flat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warm = WarmStart(phase=np.full((8, 8), 1.2), reference_prediction=_gaussian_frame())
    events: list[LoopEvent] = []
    monkeypatch.setattr(
        _cl_module,
        "judge_warm_start",
        lambda frame, ws: WarmStartVerdict(False, "光路已变"),
    )
    bench = _Bench(lambda n: _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(max_rounds=1, warm_start=warm),
        forward=_SquareForward(_target()),
        on_event=events.append,
    )
    summary = runner.run()
    assert summary.state is LoopState.STOPPED
    assert "光路已变" in summary.warm_start_detail
    assert len(bench.applied) >= 2
    np.testing.assert_allclose(bench.applied[0], warm.phase)
    np.testing.assert_allclose(bench.applied[1], np.zeros((8, 8)))
    assert summary.flat_frame is not None  # 回落后的零相位确实取得平场基准
    assert any(event.kind == "warm_start" for event in events)


# --------------------------------------------------------------------------- #
# 参考环（能量类指标的第二通道）
# --------------------------------------------------------------------------- #


def _ring_frame(centre: tuple[float, float] = _CENTRE, peak: float = 60.0) -> np.ndarray:
    """以窗口中心为 0 级的高斯帧：窗口内有信号，环区内有确定的灰度。"""
    height = width = _SENSOR
    ys, xs = np.mgrid[0:height, 0:width]
    return peak * np.exp(
        -(((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / (2 * 3.0**2))
    )


def test_reference_ring_config_requires_a_real_ring() -> None:
    with pytest.raises(ValueError, match="同时启用"):
        _config(reference_inner_px=8)
    with pytest.raises(ValueError, match="outer_px must be >"):
        _config(reference_inner_px=12, reference_outer_px=12)


def test_gate_low_signal_uses_the_reference_ring_background() -> None:
    """环均值是每像素本底：本底抬高的峰值不能冒充 32 计数下限。"""
    frame = _embed(_good())
    plain = check_frame(frame, full_scale=255.0, exposure_ms=1.0)
    assert plain.ok
    lifted = check_frame(frame, full_scale=255.0, exposure_ms=1.0, reference_mean=40.0)
    assert not lifted.ok
    assert "low_signal" in lifted.reasons
    assert lifted.reference_mean == pytest.approx(40.0)


def test_reference_ring_mean_is_the_raw_annulus_mean() -> None:
    assert reference_ring_mean(_ring_frame(), inner_px=0, outer_px=40) is None
    with_background = _ring_frame() + 7.0
    value = reference_ring_mean(
        with_background, inner_px=6, outer_px=20, window_radius_px=2
    )
    assert value is not None
    # 环区离峰足够远（6..20 px，峰宽 3 px），均值就应当被本底主导。
    assert value == pytest.approx(7.0, abs=1.0)


def test_window_fraction_subtracts_the_reference_background() -> None:
    frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
    frame[8:13, 8:13] = 60.0  # 窗口内信号
    frame[:, 16:18] = 10.0  # 窗口外漏光
    naive = window_fraction(frame + 5.0, _xy())
    corrected = window_fraction(frame + 5.0, _xy(), background_per_pixel=5.0)
    assert corrected == pytest.approx(window_fraction(frame, _xy()), rel=1e-12)
    # 不扣本底时背景摊薄了窗口占比（窗口面积 ≪ 整帧面积）。
    assert corrected > naive


def test_zero_order_removal_folds_illumination_via_the_reference_ring() -> None:
    flat = np.full((9, 9), 100.0)
    shaped = np.full((9, 9), 80.0)
    unscaled = zero_order_removal_measurement(
        flat, shaped, dark=0.0, center_xy=(4.0, 4.0), radius_px=3.0
    )
    assert unscaled["removed_over_flat_zero"] == pytest.approx(0.2)
    assert unscaled["reference_ratio"] == pytest.approx(1.0)
    # 参考环 12 → 24：整形帧整体亮 2 倍，折算回平场光照后 0 级并未变小。
    scaled = zero_order_removal_measurement(
        flat,
        shaped,
        dark=0.0,
        center_xy=(4.0, 4.0),
        radius_px=3.0,
        flat_reference=12.0,
        shaped_reference=24.0,
    )
    assert scaled["reference_ratio"] == pytest.approx(0.5)
    assert scaled["removed_over_flat_zero"] == pytest.approx(0.6)


def test_runner_carries_the_reference_ring_through_gate_and_summary() -> None:
    bench = _Bench(lambda n: _embed(_good()))
    runner = ClosedLoopRunner(
        bench,
        config=_config(
            max_rounds=1,
            reference_inner_px=6,
            reference_outer_px=20,
            reference_window_radius_px=2,
        ),
        forward=_SquareForward(_target()),
    )
    summary = runner.run()
    baseline = summary.rounds[0]
    assert baseline.reference_mean is not None
    assert baseline.gate.reference_mean == baseline.reference_mean
    assert summary.flat_reference_mean == pytest.approx(
        reference_ring_mean(
            summary.flat_frame,
            inner_px=6,
            outer_px=20,
            window_radius_px=2,
        )
    )
    assert summary.best_reference_mean is not None
