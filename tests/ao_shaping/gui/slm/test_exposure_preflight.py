"""曝光前处理的离线测试：定工作点、与门禁同口径、失败不硬跑。

历史依据（2026-11-30 上机）：按 ``--exposure-ms 0.2`` 抬起点相位，第一帧峰值
255/255、饱和 140 px，门禁直接 FAULT，10 轮闭环一轮未跑。本模块的价值就是让
"开场即饱和"在真正开跑之前被消掉，或在消不掉时明确失败。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ao_shaping.gui.slm.closed_loop_shaping import CapturedFrame, GateThresholds
from ao_shaping.gui.slm.exposure_preflight import (
    AutoExposurePolicy,
    auto_expose,
    frame_peak_and_saturation,
    next_exposure_ms,
)


class _Bench:
    """峰值随曝光线性变化的假光路；饱和时封顶在满量程。"""

    def __init__(self, *, exposure_ms: float = 0.2, slope: float = 255.0 / 0.2) -> None:
        self.exposure_ms = float(exposure_ms)
        self.slope = float(slope)
        self.applied: list[np.ndarray] = []
        self.set_calls: list[float] = []
        self._frame_id = 0

    def apply_phase(self, phase: np.ndarray) -> str:
        self.applied.append(np.asarray(phase))
        return f"slot-{len(self.applied)}"

    def set_exposure(self, exposure_ms: float) -> float:
        self.exposure_ms = float(exposure_ms)
        self.set_calls.append(self.exposure_ms)
        return self.exposure_ms

    def capture(self) -> CapturedFrame:
        self._frame_id += 1
        frame = np.zeros((8, 8), dtype=np.float64)
        frame[4, 4] = min(255.0, self.slope * self.exposure_ms)
        return CapturedFrame(
            frame=frame,
            frame_id=self._frame_id,
            exposure_ms=self.exposure_ms,
            full_scale=255.0,
            monotonic_ns=self._frame_id,
        )


def _policy(**overrides: Any) -> AutoExposurePolicy:
    values: dict[str, Any] = dict(target_peak_fraction=0.8, band=0.15)
    values.update(overrides)
    return AutoExposurePolicy(**values)


def test_policy_mirrors_gate_thresholds() -> None:
    policy = AutoExposurePolicy.from_thresholds(GateThresholds())
    assert policy.saturating_fraction == GateThresholds().saturation_fraction
    assert policy.min_peak_fraction == GateThresholds().min_peak_fraction
    assert policy.min_peak_counts == GateThresholds().min_peak_counts


def test_peak_and_saturation_uses_gate_threshold() -> None:
    frame = np.array([[0.0, 250.0, 255.0]])
    peak, saturated = frame_peak_and_saturation(
        frame, full_scale=255.0, saturating_fraction=250.0 / 255.0
    )
    assert peak == 255.0
    assert saturated == 2


def test_next_exposure_lowers_saturated_frame_and_raises_dim_one() -> None:
    policy = _policy()
    lower = next_exposure_ms(peak=255.0, full_scale=255.0, current_ms=0.2, policy=policy)
    assert lower is not None and lower < 0.2
    higher = next_exposure_ms(peak=10.0, full_scale=255.0, current_ms=0.2, policy=policy)
    assert higher is not None and higher > 0.2
    assert next_exposure_ms(
        peak=204.0, full_scale=255.0, current_ms=0.2, policy=policy
    ) is None


def test_next_exposure_never_leaves_bounds() -> None:
    policy = _policy(min_exposure_ms=0.05, max_exposure_ms=1.0)
    assert next_exposure_ms(
        peak=255.0, full_scale=255.0, current_ms=0.05, policy=policy
    ) is None
    assert next_exposure_ms(
        peak=1.0, full_scale=255.0, current_ms=1.0, policy=policy
    ) is None


def test_auto_expose_finds_unsaturated_working_point() -> None:
    bench = _Bench(exposure_ms=0.2)
    probe = auto_expose(bench, np.zeros((8, 8)), policy=_policy())

    assert probe.ok, probe.reason
    assert probe.saturation_pixels == 0
    assert probe.exposure_ms < 0.2
    assert probe.exposure_ms == pytest.approx(bench.exposure_ms)
    assert len(bench.applied) == 1  # 整个探测只写一次相位
    assert len(probe.steps) >= 2
    assert probe.steps[0].saturation_pixels > 0


def test_auto_expose_reports_failure_instead_of_running_saturated() -> None:
    # 最小曝光下仍饱和：任何"继续跑"都会把饱和帧当分数 0（看起来最好）。
    bench = _Bench(exposure_ms=1.0, slope=1000.0)
    probe = auto_expose(bench, np.zeros((8, 8)), policy=_policy(max_steps=2))

    assert not probe.ok
    assert "触顶" in probe.reason
    assert probe.saturation_pixels > 0


def test_auto_expose_fails_when_frame_is_dark() -> None:
    bench = _Bench(exposure_ms=0.001, slope=1.0)
    probe = auto_expose(bench, np.zeros((8, 8)), policy=_policy(max_steps=3))

    assert not probe.ok
    assert "低于目标工作带下限" in probe.reason
