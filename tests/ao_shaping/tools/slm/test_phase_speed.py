"""Offline tests for the SLM phase-change-speed tool (no hardware/SDK)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from ao_shaping.drivers.ccd.common import CAMERA_TYPES, register_camera
import ao_shaping.tools.slm.phase_speed as phase_speed
from ao_shaping.tools.slm.phase_speed import (
    PhaseStepResult,
    analyze_step,
    build_pattern,
    far_field_metric,
)
from ao_shaping.tools.slm.phase_speed.core import (
    combine_ratio_trace,
    dual_far_field_metric,
    first_dwell_index,
    first_slope_stable_index,
    reference_energy,
)
from ao_shaping.tools.slm.phase_speed.__main__ import main
from ao_shaping.tools.slm.phase_speed.measure import run_speed_measurement


# ── 纯算法: analyze_step ────────────────────────────────────────────────────


def test_analyze_step_response_and_settle_index_to_ms() -> None:
    # 0,0,0, 1,1,1,1,1,1 — 在 idx=3 达到 90%, idx=3 起全在 ±10% 带内.
    trace = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    result = analyze_step(trace, fps=100.0, baseline_window=3, settle_window=3)

    assert result.step_metric_before == pytest.approx(0.0)
    assert result.step_metric_after == pytest.approx(1.0)
    assert result.t_response_ms == pytest.approx(30.0)  # 3 * 1000/100
    assert result.t_settle_ms == pytest.approx(30.0)
    assert result.frames_to_settle == 3
    assert any("SLM+CCD" in note for note in result.notes)
    assert any("帧率" in note for note in result.notes)


def test_analyze_step_settle_band_requires_all_remaining_samples() -> None:
    # idx=3 短暂到位, idx=4 又跳出 10% 带, idx=5 起稳定 ⇒ settle 应在 idx=5.
    trace = [0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0]
    result = analyze_step(trace, fps=50.0, baseline_window=3, settle_window=3)

    assert result.t_response_ms == pytest.approx(60.0)  # idx=3 * 20ms
    assert result.frames_to_settle == 5
    assert result.t_settle_ms == pytest.approx(100.0)


def test_analyze_step_never_settles_returns_none() -> None:
    # 最后一个样本还在带外 ⇒ 无稳定点.
    trace = [0.0, 0.0, 0.0, 1.0, 1.0, 0.3]
    result = analyze_step(trace, fps=10.0, baseline_window=3, settle_window=3)

    assert result.t_response_ms == pytest.approx(300.0)
    assert result.t_settle_ms is None
    assert result.frames_to_settle is None
    assert any("未进入稳定带" in note for note in result.notes)


def test_analyze_step_no_transition_is_graceful() -> None:
    trace = [5.0, 5.0, 5.0, 5.0, 5.0]
    result = analyze_step(trace, fps=30.0)

    assert result.t_response_ms is None
    assert result.t_settle_ms is None
    assert result.frames_to_settle is None
    assert result.step_metric_before == pytest.approx(5.0)
    assert result.step_metric_after == pytest.approx(5.0)
    assert any("阶跃" in note for note in result.notes)


def test_analyze_step_descending_step() -> None:
    trace = [10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0]
    result = analyze_step(trace, fps=20.0, baseline_window=3, settle_window=3)

    assert result.t_response_ms == pytest.approx(150.0)  # idx=3
    assert result.frames_to_settle == 3


# ── 纯算法: far_field_metric ───────────────────────────────────────────────


def test_far_field_metric_argmax_off_center() -> None:
    frame = np.full((16, 16), 2.0)
    frame[3, 11] = 200.0  # 0 级不在帧中心
    metric = far_field_metric(frame)

    assert metric == pytest.approx(198.0)  # 200 - median(2)


def test_far_field_metric_explicit_center_and_no_background() -> None:
    frame = np.full((8, 8), 5.0)
    frame[6, 1] = 42.0

    assert far_field_metric(frame, zero_center=(6, 1)) == pytest.approx(37.0)
    assert far_field_metric(frame, zero_center=(6, 1), subtract_background=False) == 42.0


def test_far_field_metric_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        far_field_metric(np.zeros((4,)))


# ── 图案生成 ───────────────────────────────────────────────────────────────


def test_build_pattern_flat_is_raw_uint16() -> None:
    pattern = build_pattern("flat", (6, 8), 993, 16.0)
    assert pattern.dtype == np.uint16
    assert pattern.shape == (6, 8)
    assert int(pattern.min()) == int(pattern.max()) == 993


def test_build_pattern_blaze_has_period_and_is_uint16() -> None:
    pattern = build_pattern("blaze", (6, 8), 512, 4.0)
    assert pattern.dtype == np.uint16
    assert pattern.shape == (6, 8)
    # 每行相同, 且一个周期内 4 个不同灰度.
    assert np.array_equal(pattern[0], pattern[1])
    assert len(np.unique(pattern[0])) == 4


# ── 硬件后端: FakeSLM + FakeCamera ────────────────────────────────────────


class FakeSLM:
    """鸭子类型 SLM: 记录写入图案与槽位, 不接硬件."""

    def __init__(self) -> None:
        self.Panel_Res = (8, 12)  # (w, h)
        self.displayed_slot = 3
        self.writes: list[tuple[np.ndarray, int, float]] = []

    def __enter__(self) -> "FakeSLM":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def get_displayed_memory_number(self) -> int:
        return self.displayed_slot

    def display_data(
        self,
        pattern: np.ndarray,
        memory_number: int,
        wait_time_s: float = 0.0,
    ) -> None:
        self.displayed_slot = memory_number
        self.writes.append((pattern.copy(), memory_number, wait_time_s))


class FakeCamera:
    """鸭子类型相机: 预置帧序列, 逐帧返回, 记录采集参数."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.index = 0
        self.calls: list[tuple[int, bool]] = []

    def __enter__(self) -> "FakeCamera":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        self.calls.append((n_sample, skip_first))
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return frame

    def get_exposure_time_ms(self) -> float:
        return 5.0

    def effective_full_scale(self, img: np.ndarray) -> float:
        return 255.0


def _make_frames(n_baseline: int, n_steps: int) -> list[np.ndarray]:
    """基线亮度 ~2, 阶跃后亮度 ~102, 0 级固定在 (5, 9)."""
    frames: list[np.ndarray] = []
    for i in range(n_baseline + n_steps):
        peak = 2.0 if i < n_baseline else 102.0
        frame = np.full((12, 16), 2.0)
        frame[5, 9] = peak
        frames.append(frame)
    return frames


def _make_config(tmp_path: Path, **overrides: Any) -> Any:
    from ao_shaping.tools.slm.phase_speed.__main__ import SpeedConfig

    values: dict[str, Any] = dict(
        out_dir=tmp_path,
        slm_number=1,
        wavelength_nm=1064,
        cam_type="daheng",
        cam_id=0,
        exposure_ms=5.0,
        gray_a=0,
        gray_b=993,
        n_frames=8,
        settle_s=0.0,
        pattern="flat",
        period_px=16.0,
        save_frames=True,
        tag="test",
        baseline_window=3,
        settle_window=3,
        settle_fraction=0.1,
        response_fraction=0.9,
    )
    values.update(overrides)
    return SpeedConfig(**values)


def _run_with_fakes(tmp_path: Path, slm: FakeSLM, cam: FakeCamera, **overrides: Any) -> Any:
    config = _make_config(tmp_path, **overrides)
    return run_speed_measurement(
        config,
        slm_factory=lambda _cfg: slm,
        camera_factory=lambda _cfg: cam,
    )


class _RecordingLock:
    """记录 acquire/release 的假台面锁."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.path = Path("fake-bench.lock")

    def acquire(self, timeout: float = 0.0, **_kwargs: Any) -> bool:
        self.events.append(f"acquire(timeout={timeout})")
        return True

    def release(self) -> None:
        self.events.append("release")

    def holder(self) -> str:
        return "none"


def test_run_speed_measurement_takes_and_releases_the_bench_lock(tmp_path: Path) -> None:
    """真开 SLM/相机前拿台面锁, 会话结束释放 (USB 句柄独占)."""
    lock = _RecordingLock()
    config = _make_config(tmp_path)
    run_speed_measurement(
        config,
        slm_factory=lambda _cfg: FakeSLM(),
        camera_factory=lambda _cfg: FakeCamera(_make_frames(n_baseline=3, n_steps=8)),
        lock_factory=lambda: lock,
    )
    assert lock.events[0].startswith("acquire(timeout=")
    assert lock.events[-1] == "release"
    assert len(lock.events) == 2


def test_run_speed_measurement_refuses_when_the_bench_is_busy(tmp_path: Path) -> None:
    """锁拿不到就**不能**开设备: 报错而不是撞上去把 USB 状态搞坏."""

    class BusyLock(_RecordingLock):
        def acquire(self, timeout: float = 0.0, **_kwargs: Any) -> bool:
            self.events.append("acquire-failed")
            return False

    lock = BusyLock()
    config = _make_config(tmp_path)
    opened: list[str] = []

    with pytest.raises(RuntimeError, match="台面设备被其它进程占用"):
        run_speed_measurement(
            config,
            slm_factory=lambda _cfg: opened.append("slm") or FakeSLM(),
            camera_factory=lambda _cfg: opened.append("cam") or FakeCamera([]),
            lock_factory=lambda: lock,
        )
    assert opened == []
    assert "release" not in lock.events


def test_run_speed_measurement_skips_the_lock_for_injected_devices(tmp_path: Path) -> None:
    """注入设备工厂 (离线/测试) 不碰真实台面锁."""
    outcome = _run_with_fakes(
        tmp_path, FakeSLM(), FakeCamera(_make_frames(n_baseline=3, n_steps=8))
    )
    assert outcome.result.t_settle_ms is not None


def test_run_speed_measurement_rotates_slots_and_raw_flat(tmp_path: Path) -> None:
    slm = FakeSLM()
    cam = FakeCamera(_make_frames(n_baseline=3, n_steps=8))
    outcome = _run_with_fakes(tmp_path, slm, cam)

    # 写入两次: A 与 B, 用不同内存槽 (禁止连续同槽).
    assert len(slm.writes) == 2
    slot_a, slot_b = slm.writes[0][1], slm.writes[1][1]
    assert slot_a != slot_b
    # 平场是 raw uint16 np.full, 不走弧度→灰度转换.
    for (pattern, _slot, _wait), gray in zip(slm.writes, (0, 993)):
        assert pattern.dtype == np.uint16
        assert int(pattern.min()) == int(pattern.max()) == gray
    # 采集契约: n_sample=1, skip_first=False; 基线 3 + 阶跃 8 帧.
    assert len(cam.calls) == 11
    assert all(call == (1, False) for call in cam.calls)
    # 结果: 阶跃确实被检出, 时间非负.
    assert outcome.result.t_response_ms is not None
    assert outcome.result.t_response_ms >= 0.0
    assert outcome.result.t_settle_ms is not None
    assert outcome.result.frames_to_settle is not None


def test_run_speed_measurement_timing_fps_and_artifacts(tmp_path: Path) -> None:
    slm = FakeSLM()
    cam = FakeCamera(_make_frames(n_baseline=3, n_steps=8))
    outcome = _run_with_fakes(tmp_path, slm, cam, save_frames=True)

    payload = json.loads((tmp_path / "test_result.json").read_text(encoding="utf-8"))
    assert payload["fps_measured"] > 0.0
    assert payload["fps_requested"] == pytest.approx(200.0)  # 1000/5ms
    assert len(payload["frame_intervals_ms"]) == 7  # 8 阶跃帧 → 7 间隔
    assert any("SLM+CCD" in c for c in payload["caveats"])
    assert payload["device"]["slot_a"] != payload["device"]["slot_b"]
    assert (tmp_path / "test_frames.npz").exists()
    assert outcome.fps_measured > 0.0


class RegistryCamera(FakeCamera):
    """注册表测试用相机: 模块级定义, 便于 create_camera 按 module:qualname 解析."""

    def __init__(self, cam_id=0, exposure_time_ms=5.0, **kwargs: Any) -> None:
        super().__init__(_make_frames(n_baseline=3, n_steps=8))
        self.constructed_cam_id = cam_id
        self.constructed_exposure = exposure_time_ms


def test_run_speed_measurement_uses_camera_registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """默认相机工厂经 create_camera 注册表构造 (相机类型注册/调用可验证)."""
    # 注册表是全局的, 用唯一名字注册并在测试后清理, 不污染其他测试.
    name = "_phase_speed_test_cam"
    register_camera(name, RegistryCamera, accepted_kwargs={"cam_id", "exposure_time_ms"})

    created: dict[str, Any] = {}
    original = phase_speed.measure.create_camera

    def tracking_create(cam_type: str, *args: Any, **kwargs: Any) -> Any:
        obj = original(cam_type, *args, **kwargs)
        created["type"] = cam_type
        created["obj"] = obj
        return obj

    monkeypatch.setattr(phase_speed.measure, "create_camera", tracking_create)
    config = _make_config(tmp_path, cam_type=name)

    slm = FakeSLM()
    result = run_speed_measurement(
        config,
        slm_factory=lambda _cfg: slm,
    )
    assert created["type"] == name
    assert created["obj"].constructed_cam_id == 0
    assert created["obj"].constructed_exposure == 5.0
    assert result.result.t_response_ms is not None

    CAMERA_TYPES.pop(name, None)


def test_capture_window_s_stops_by_wall_clock_and_records_actual_frames(
    tmp_path: Path,
) -> None:
    """给 capture_window_s 时按墙钟停, n_frames 只作硬上限, payload 记实采帧数."""

    class SlowCamera(FakeCamera):
        def get_numpy_image(
            self, n_sample: int = 1, skip_first: bool = True
        ) -> np.ndarray:
            time.sleep(0.01)
            return super().get_numpy_image(n_sample, skip_first)

    cam = SlowCamera(_make_frames(n_baseline=3, n_steps=200))
    outcome = _run_with_fakes(
        tmp_path, FakeSLM(), cam, n_frames=200, capture_window_s=0.1
    )
    config_payload = outcome.payload["config"]
    n_captured = config_payload["n_frames_captured"]
    assert config_payload["capture_window_s"] == 0.1
    assert config_payload["n_frames"] == 200  # 硬上限原样记录
    assert 2 <= n_captured < 200
    assert len(outcome.payload["timestamps_unix_s"]) == n_captured
    assert len(outcome.payload["trace"]) == 3 + n_captured


def test_capture_window_s_none_keeps_fixed_frame_count(tmp_path: Path) -> None:
    """未给 capture_window_s 时仍固定采 n_frames 帧 (向后兼容)."""
    cam = FakeCamera(_make_frames(n_baseline=3, n_steps=8))
    outcome = _run_with_fakes(tmp_path, FakeSLM(), cam, n_frames=8)
    assert outcome.payload["config"]["capture_window_s"] is None
    assert outcome.payload["config"]["n_frames_captured"] == 8
    assert len(cam.calls) == 11


# ── CLI ────────────────────────────────────────────────────────────────────


def test_cli_help_shows_flags() -> None:
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0, result.output
    for flag in (
        "--out-dir",
        "--slm-number",
        "--wavelength-nm",
        "--cam-type",
        "--cam-id",
        "--exposure-ms",
        "--trigger-output",
        "--camera-trigger",
        "--plan-only",
        "--gray-a",
        "--gray-b",
        "--n-frames",
        "--capture-window-s",
        "--settle-s",
        "--save-frames",
        "--pattern",
        "--period-px",
        "--metric",
        "--window-radius",
        "--zero-center",
        "--dwell-frames",
    ):
        assert flag in result.output
    assert "SLM+CCD" in result.output
    assert "帧率" in result.output
    assert "blaze" in result.output


# ── 稳健指标与驻留稳定判据 ──────────────────────────────────────────────────


def test_far_field_metric_window_sum_exact_and_edge_clipping() -> None:
    """window_sum = Σ(窗口像素 - 全帧中位数); 边界窗口按帧裁剪."""
    frame = np.full((9, 9), 2.0, dtype=np.float64)
    frame[4, 4] = 100.0  # 中心
    frame[4, 5] = 10.0  # 邻域也亮, 单像素 peak 会漏掉
    # 中位数 2, 窗口 r=1 覆盖 (3:6,3:6), 只有两个亮点有贡献.
    expected = (100.0 - 2.0) + (10.0 - 2.0)
    assert far_field_metric(
        frame, zero_center=(4, 4), metric="window_sum", window_radius=1
    ) == pytest.approx(expected)

    # 角落中心: 窗口被裁成 2×2, 只计入帧内的 4 个像素.
    corner = np.full((9, 9), 2.0, dtype=np.float64)
    corner[0, 0] = 12.0
    corner[0, 1] = 3.0
    corner[1, 0] = 4.0
    corner[1, 1] = 5.0
    assert far_field_metric(
        corner, zero_center=(0, 0), metric="window_sum", window_radius=1
    ) == pytest.approx((12 - 2) + (3 - 2) + (4 - 2) + (5 - 2))

    # peak 默认口径保持原样 (中心单像素减中位数).
    assert far_field_metric(frame, zero_center=(4, 4)) == pytest.approx(98.0)


def test_far_field_metric_window_sum_rejects_bad_radius_and_metric() -> None:
    frame = np.ones((5, 5), dtype=np.float64)
    with pytest.raises(ValueError, match="window_radius"):
        far_field_metric(frame, metric="window_sum", window_radius=0)
    with pytest.raises(ValueError, match="metric"):
        far_field_metric(frame, metric="nope")  # type: ignore[arg-type]


def test_reference_energy_is_annulus_mean_and_excludes_signal_window() -> None:
    """参考通道 = 窗口外环形区净亮度均值; 信号窗口内的亮斑不得计入."""
    frame = np.full((41, 41), 5.0, dtype=np.float64)
    frame[19:22, 19:22] = 100.0  # 3x3 亮斑, 完全落在信号窗口 (r=2) 内
    frame[20, 30] = 50.0  # 距中心 10 px, 恰好落在环形区内边界
    cy, cx, radius = 20, 20, 2
    inner, outer = 10, 20
    background = float(np.median(frame))
    expected_vals: list[float] = []
    for y in range(frame.shape[0]):
        for x in range(frame.shape[1]):
            dist2 = (y - cy) ** 2 + (x - cx) ** 2
            if not (inner**2 <= dist2 <= outer**2):
                continue
            if cy - radius <= y <= cy + radius and cx - radius <= x <= cx + radius:
                continue
            expected_vals.append(float(frame[y, x] - background))
    expected = float(np.mean(expected_vals))
    kwargs = dict(
        zero_center=(cy, cx),
        window_radius=radius,
        reference_inner_px=inner,
        reference_outer_px=outer,
    )
    actual = reference_energy(frame, **kwargs)
    assert actual == pytest.approx(expected)

    # 抹掉窗口内中心像素, 参考通道必须逐点不变.
    without_center = frame.copy()
    without_center[cy, cx] = 5.0
    assert reference_energy(without_center, **kwargs) == pytest.approx(actual)


def test_dual_far_field_metric_signal_matches_window_sum() -> None:
    """双通道的信号分量与旧 window_sum 口径逐像素一致."""
    rng = np.random.default_rng(2)
    frame = rng.random((30, 30)) * 100.0
    expected = far_field_metric(
        frame, zero_center=(12, 17), metric="window_sum", window_radius=3
    )
    signal, _ref = dual_far_field_metric(frame, zero_center=(12, 17), window_radius=3)
    assert signal == pytest.approx(expected)


def test_combine_ratio_trace_marks_invalid_reference_nan() -> None:
    """参考 <=0 或非有限记 nan; 长度不一致报错."""
    out = combine_ratio_trace([10.0, 4.0, 8.0], [2.0, 0.0, 0.0])
    assert out[0] == pytest.approx(5.0)
    assert bool(np.isnan(out[1])) and bool(np.isnan(out[2]))
    with pytest.raises(ValueError, match="length mismatch"):
        combine_ratio_trace([1.0, 2.0], [1.0])


def test_dual_ratio_cancels_multiplicative_flicker() -> None:
    """乘性共模闪烁同时缩放信号与参考, 比值保留 blaze 相位阶跃."""
    h = w = 61
    cy = cx = 30
    base = np.full((h, w), 8.0, dtype=np.float64)
    ys, xs = np.ogrid[:h, :w]
    dist2 = (ys - cy) ** 2 + (xs - cx) ** 2
    # 参考环内一条细亮环 (面积远小于半帧), 保证扣中位数后参考均值 > 0.
    base[(dist2 >= 12**2) & (dist2 <= 14**2)] = 28.0
    flicker = np.array(
        [
            0.70, 0.85, 1.00, 1.15, 1.30, 0.75, 0.95, 1.20,
            0.78, 1.05, 0.88, 1.25, 0.72, 1.12, 0.92, 1.28,
        ]
    )
    pre_amp, post_amp = 10.0, 80.0
    n_baseline = 6
    frames: list[np.ndarray] = []
    for i, f in enumerate(flicker):
        amp = pre_amp if i < n_baseline else post_amp
        frame = base.copy()
        frame[cy - 1 : cy + 2, cx - 1 : cx + 2] += amp  # 0 级能量只随阶跃变
        frames.append(frame * f)  # 乘性共模闪烁
    signals: list[float] = []
    refs: list[float] = []
    for frame in frames:
        s, r = dual_far_field_metric(
            frame,
            zero_center=(cy, cx),
            window_radius=2,
            reference_inner_px=8,
            reference_outer_px=28,
        )
        signals.append(s)
        refs.append(r)
    ratio = combine_ratio_trace(signals, refs)
    assert all(np.isfinite(v) for v in ratio)
    sig_step = float(np.mean(signals[n_baseline:])) / float(np.mean(signals[:n_baseline]))
    rat_step = float(np.mean(ratio[n_baseline:])) / float(np.mean(ratio[:n_baseline]))
    # 信号通道台阶比随闪烁漂移, 比值通道稳定:
    assert abs(sig_step - post_amp / pre_amp) > 0.15
    assert abs(rat_step - post_amp / pre_amp) < 0.05
    # 基线段的闪烁放大在比值里被压掉 (至少 10x):
    sig_rel = (max(signals[:n_baseline]) - min(signals[:n_baseline])) / float(
        np.mean(signals[:n_baseline])
    )
    rat_rel = (max(ratio[:n_baseline]) - min(ratio[:n_baseline])) / float(
        np.mean(ratio[:n_baseline])
    )
    assert sig_rel > 0.5
    assert rat_rel < 0.05
    assert sig_rel / max(rat_rel, 1e-12) > 10.0


def _make_flicker_frames(n_baseline: int, n_steps: int) -> list[np.ndarray]:
    """12x16 帧: 背景 6, 0 级亮像素 (5,9), 参考区小亮斑, 乘性闪烁循环."""
    flicker = (0.7, 1.3, 0.8, 1.2, 0.9, 1.1)
    frames: list[np.ndarray] = []
    for i in range(n_baseline + n_steps):
        amp = 16.0 if i < n_baseline else 116.0
        frame = np.full((12, 16), 6.0)
        frame[5, 9] = amp
        # 参考环内 (内半径 4, 窗口 r=2 之外) 的小亮斑, 确保参考净亮度 > 0.
        frame[1, 1] = frame[1, 2] = frame[10, 14] = 26.0
        frames.append(frame * flicker[i % len(flicker)])
    return frames


def test_run_speed_measurement_reference_mode_analyzes_ratio(tmp_path: Path) -> None:
    """annulus 模式把 signal/reference 交给 analyze_step, 并落盘整条通道."""
    frames = _make_flicker_frames(n_baseline=6, n_steps=12)
    outcome = _run_with_fakes(
        tmp_path,
        FakeSLM(),
        FakeCamera(frames),
        reference_mode="annulus",
        reference_inner_px=4,
        window_radius=2,
        zero_center=(5, 9),
        n_frames=len(frames) - 3,
    )
    cfg = outcome.payload["config"]
    assert cfg["reference_mode"] == "annulus"
    assert cfg["reference_inner_px"] == 4
    assert outcome.payload["analyze_channel"] == "ratio"
    n = len(outcome.payload["signal_trace"])
    for key in ("dual_signal_trace", "reference_trace", "ratio_trace"):
        value = outcome.payload[key]
        assert isinstance(value, list) and len(value) == n
    assert outcome.payload["ratio_trace"] is not None
    saved = json.loads((tmp_path / "test_result.json").read_text(encoding="utf-8"))
    assert saved["config"]["reference_mode"] == "annulus"
    assert saved["analyze_channel"] == "ratio"
    for key in ("signal_trace", "dual_signal_trace", "reference_trace", "ratio_trace"):
        assert saved[key] == outcome.payload[key]


def test_run_speed_measurement_reference_mode_falls_back_when_reference_zero(
    tmp_path: Path,
) -> None:
    """环形区原始灰度恒为 0 ⇒ 比值全 nan ⇒ 回落信号通道并记 note."""
    frames: list[np.ndarray] = []
    for i in range(3 + 8):
        frame = np.zeros((12, 16), dtype=np.float64)
        frame[5, 9] = 2.0 if i < 3 else 102.0
        frames.append(frame)
    outcome = _run_with_fakes(
        tmp_path,
        FakeSLM(),
        FakeCamera(frames),
        reference_mode="annulus",
        reference_inner_px=4,
        window_radius=2,
        zero_center=(5, 9),
    )
    assert outcome.payload["analyze_channel"] == "signal"
    assert outcome.payload["ratio_trace"] is None
    assert outcome.payload["reference_trace"] is not None
    assert any("回落信号通道" in note for note in outcome.payload["notes"])


def test_raw_reference_survives_per_frame_median_shift() -> None:
    """B 态中位数高 1 计数: 扣中位数的参考翻负, 原始环均值仍可判比."""
    yy, xx = np.indices((41, 41))
    ring = ((yy - 20) ** 2 + (xx - 20) ** 2) >= 10**2
    ring &= ((yy - 20) ** 2 + (xx - 20) ** 2) <= 14**2
    frame_a = np.full((41, 41), 14.0)
    frame_a[19:22, 19:22] = 100.0
    frame_a[ring] = 16.0
    frame_b = np.full((41, 41), 15.0)
    frame_b[19:22, 19:22] = 50.0
    frame_b[ring] = 15.0
    kwargs = dict(
        zero_center=(20, 20),
        window_radius=2,
        reference_inner_px=10,
        reference_outer_px=14,
    )
    sig_a, ref_a = dual_far_field_metric(frame_a, **kwargs)
    sig_b, ref_b = dual_far_field_metric(frame_b, **kwargs)

    # 旧口径: 扣逐帧中位数 (14/15) 后 B 态参考为 0 ⇒ 比值含 nan.
    old_ratio = combine_ratio_trace([sig_a, sig_b], [ref_a - 14.0, ref_b - 15.0])
    assert not all(np.isfinite(v) for v in old_ratio)

    # 新口径: 原始环均值保持正值, 且保留 0 级阶跃.
    new_ratio = combine_ratio_trace(
        [sig_a, sig_b],
        [
            dual_far_field_metric(frame_a, reference_subtract_background=False, **kwargs)[1],
            dual_far_field_metric(frame_b, reference_subtract_background=False, **kwargs)[1],
        ],
    )
    assert all(np.isfinite(v) for v in new_ratio)
    assert new_ratio[1] / new_ratio[0] < 0.7


def test_first_dwell_index_allows_single_outlier() -> None:
    """严格判据会被单帧离群点推到末尾, 驻留判据允许窗口内 1 帧离群."""
    trace = [0.0, 0.0, 0.0, 1.0, 1.0, 1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    # idx=3 起全在 ±0.1 带内? idx=5=1.2 离群 ⇒ 严格判据要 idx=6.
    strict = analyze_step(trace, fps=100.0, baseline_window=3, settle_window=3)
    assert strict.frames_to_settle == 6

    # 驻留窗口 [3,13) 内只有 idx=5 一帧离群 (<=1) ⇒ 判为 idx=3 已稳定.
    assert first_dwell_index(trace, 1.0, 0.1, dwell_frames=10) == 3

    dwell = analyze_step(
        trace, fps=100.0, baseline_window=3, settle_window=3, dwell_frames=10
    )
    assert dwell.frames_to_settle == 6  # 严格判据不变
    assert dwell.t_settle_ms == pytest.approx(60.0)
    assert dwell.t_settle_dwell_ms == pytest.approx(30.0)  # 驻留判据更早


def test_first_dwell_index_no_window_returns_none() -> None:
    assert first_dwell_index([1.0, 2.0, 1.0], 1.0, 0.1, dwell_frames=10) is None
    with pytest.raises(ValueError, match="max_outliers"):
        first_dwell_index([1.0], 1.0, 0.1, max_outliers=-1)


def test_slope_stable_index_is_drift_robust() -> None:
    """对缓慢漂移的电平, 斜率判据稳定而固定 after 的带宽判据不稳定.

    两段 trace 的绝对电平差 20%, 但"停止变化"的时刻相同 (idx≈10).
    斜率判据两次应给出相同索引, 体现对绝对电平漂移不敏感.
    """
    ramp_then_flat = [0.0] * 3 + [float(i) / 10 for i in range(7)] + [1.0] * 20
    drifter = [0.0] * 3 + [float(i) / 10 for i in range(7)] + [
        1.0 + 0.001 * i for i in range(20)
    ]
    idx_a = first_slope_stable_index(ramp_then_flat, 1.0, window=5, k=3, threshold_frac=0.05)
    idx_b = first_slope_stable_index(drifter, 1.0, window=5, k=3, threshold_frac=0.05)
    assert idx_a is not None and idx_b is not None
    # 两者斜率一旦进入平段就都低于阈值, 起始索引应一致 (对漂移不敏感).
    assert idx_a == idx_b

    result = analyze_step(
        drifter,
        fps=100.0,
        baseline_window=3,
        settle_window=3,
        slope_window=5,
        slope_stable_windows=3,
        slope_threshold_frac=0.05,
    )
    assert result.t_settle_slope_ms is not None
    assert result.t_settle_slope_ms == pytest.approx(idx_b * 10.0)


def test_slope_stable_index_never_stable_returns_none() -> None:
    # 持续线性漂移, 斜率始终显著 > 阈值 ⇒ None.
    trace = [0.0] * 3 + [0.5 * i for i in range(30)]
    assert (
        first_slope_stable_index(trace, 10.0, window=5, k=3, threshold_frac=0.01)
        is None
    )
    with pytest.raises(ValueError, match="window"):
        first_slope_stable_index([1.0] * 20, 1.0, window=0)
    with pytest.raises(ValueError, match="threshold_frac"):
        first_slope_stable_index([1.0] * 20, 1.0, threshold_frac=0.0)


def test_run_speed_measurement_records_metric_config_and_dwell(tmp_path: Path) -> None:
    """window_sum / 中心 / 驻留帧数透传到 config payload, 结果带 t_settle_dwell_ms."""
    cam = FakeCamera(_make_frames(n_baseline=3, n_steps=12))
    outcome = _run_with_fakes(
        tmp_path,
        FakeSLM(),
        cam,
        metric="window_sum",
        window_radius=3,
        zero_center=(5, 9),
        dwell_frames=4,
    )
    cfg = outcome.payload["config"]
    assert cfg["metric"] == "window_sum"
    assert cfg["window_radius"] == 3
    assert cfg["zero_center"] == (5, 9)
    assert cfg["dwell_frames"] == 4
    assert "t_settle_dwell_ms" in outcome.payload
    assert "t_settle_slope_ms" in outcome.payload
    saved = json.loads((tmp_path / "test_result.json").read_text(encoding="utf-8"))
    assert saved["t_settle_dwell_ms"] == outcome.payload["t_settle_dwell_ms"]
    assert saved["t_settle_slope_ms"] == outcome.payload["t_settle_slope_ms"]
    assert saved["config"]["metric"] == "window_sum"


# ── 可选触发 / 曝光 (默认全关, 假 SLM + 假相机离线锁定) ──────────────────────


class TriggerSLM(FakeSLM):
    """在本车道假 SLM 上记录 trigger output 开关."""

    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def set_trigger_output(self, enabled: bool) -> None:
        self.events.append(f"slm.trigger_output({enabled})")


class TriggerCamera(FakeCamera):
    """在本车道假相机上记录曝光/触发调用顺序 (回读值故意不同于请求值)."""

    def __init__(self, frames: list[np.ndarray], events: list[str]) -> None:
        super().__init__(frames)
        self.events = events
        self.exposure_back = 4.8
        self.fail_on_frame: int | None = None

    def reset_exposure_time(self, time_ms: float) -> float:
        self.events.append(f"cam.exposure({time_ms})")
        self.exposure_back = float(time_ms) - 0.2  # 模拟设备钳制/量化后的回读
        return self.exposure_back

    def get_exposure_time_ms(self) -> float:
        return self.exposure_back

    def set_trigger_mode(self, enabled: bool) -> None:
        self.events.append(f"cam.trigger_mode({enabled})")

    def set_trigger_source(self, source: str) -> None:
        self.events.append(f"cam.trigger_source({source})")

    def set_trigger_activation(self, *, rising: bool) -> None:
        self.events.append(f"cam.trigger_activation(rising={rising})")

    def trigger_software(self) -> None:
        self.events.append("cam.software_trigger")

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        if self.fail_on_frame is not None and self.index == self.fail_on_frame:
            raise RuntimeError("fake camera timeout")
        self.events.append("cam.frame")
        return super().get_numpy_image(n_sample, skip_first)


def _trigger_events(outcome: Any) -> dict[str, Any]:
    return outcome.payload["trigger"]


def test_trigger_switches_default_off_no_device_calls(tmp_path: Path) -> None:
    events: list[str] = []
    slm = TriggerSLM(events)
    cam = TriggerCamera(_make_frames(n_baseline=3, n_steps=8), events)
    outcome = _run_with_fakes(tmp_path, slm, cam, exposure_ms=None)

    assert not [e for e in events if "trigger" in e]
    assert not [e for e in events if e.startswith("cam.exposure")]
    cfg = outcome.payload["config"]
    assert cfg["trigger_output"] is False
    assert cfg["camera_trigger"] is None
    state = _trigger_events(outcome)
    assert state["slm_trigger_output_active"] is False
    assert state["camera_trigger_active"] is False
    assert state["camera_trigger_source"] is None
    assert state["software_trigger_per_frame"] is False
    assert state["exposure_set_requested"] is False
    assert outcome.payload["device"]["exposure_effective_ms"] == pytest.approx(4.8)


def test_software_trigger_and_slm_output_setup_then_finally_restore(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    slm = TriggerSLM(events)
    cam = TriggerCamera(_make_frames(n_baseline=3, n_steps=8), events)
    outcome = _run_with_fakes(
        tmp_path,
        slm,
        cam,
        exposure_ms=2.5,
        trigger_output=True,
        camera_trigger="software",
    )

    assert events[:5] == [
        "cam.exposure(2.5)",
        "slm.trigger_output(True)",
        "cam.trigger_mode(True)",
        "cam.trigger_source(software)",
        "cam.trigger_activation(rising=True)",
    ]
    assert events[-2:] == ["cam.trigger_mode(False)", "slm.trigger_output(False)"]
    # 基线 3 帧 + 阶跃 8 帧, 每帧前恰好一次软件触发.
    assert events.count("cam.software_trigger") == 11
    assert events.count("cam.frame") == 11
    assert events.index("cam.software_trigger") < events.index("cam.frame")

    state = _trigger_events(outcome)
    assert state["slm_trigger_output_active"] is True
    assert state["camera_trigger_active"] is True
    assert state["camera_trigger_source"] == "software"
    assert state["software_trigger_per_frame"] is True
    assert state["exposure_set_requested"] is True
    # 记录设备回读, 不是请求值.
    assert outcome.payload["config"]["exposure_ms"] == 2.5
    assert outcome.payload["device"]["exposure_effective_ms"] == pytest.approx(2.3)


def test_external_trigger_never_sends_software_trigger(tmp_path: Path) -> None:
    events: list[str] = []
    slm = TriggerSLM(events)
    cam = TriggerCamera(_make_frames(n_baseline=3, n_steps=8), events)
    _run_with_fakes(tmp_path, slm, cam, camera_trigger="line0", exposure_ms=None)

    assert events[0] == "cam.trigger_mode(True)"
    assert "cam.trigger_source(line0)" in events
    assert "cam.trigger_activation(rising=True)" in events
    assert "cam.software_trigger" not in events
    assert events.count("cam.frame") == 11
    assert events[-1] == "cam.trigger_mode(False)"


def test_trigger_state_restored_on_capture_failure(tmp_path: Path) -> None:
    events: list[str] = []
    slm = TriggerSLM(events)
    cam = TriggerCamera(_make_frames(n_baseline=3, n_steps=8), events)
    cam.fail_on_frame = 4
    with pytest.raises(RuntimeError, match="fake camera timeout"):
        _run_with_fakes(
            tmp_path, slm, cam, trigger_output=True, camera_trigger="line2"
        )
    assert events[-2:] == ["cam.trigger_mode(False)", "slm.trigger_output(False)"]


def test_cli_plan_only_writes_plan_without_devices(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        [
            "--plan-only",
            "--out-dir",
            str(tmp_path),
            "--tag",
            "test",
            "--trigger-output",
            "--camera-trigger",
            "software",
            "--exposure-ms",
            "3.25",
        ],
    )
    assert result.exit_code == 0, result.output
    plan = json.loads((tmp_path / "test_plan.json").read_text(encoding="utf-8"))
    assert plan["status"] == "plan_only"
    assert plan["config"]["trigger_output"] is True
    assert plan["config"]["camera_trigger"] == "software"
    assert plan["config"]["exposure_ms"] == 3.25
    assert plan["trigger"]["software_trigger_per_frame"] is True
    assert plan["trigger"]["exposure_set_requested"] is True
    assert any("刷新周期" in note for note in plan["notes"])
    assert not (tmp_path / "test_result.json").exists()

