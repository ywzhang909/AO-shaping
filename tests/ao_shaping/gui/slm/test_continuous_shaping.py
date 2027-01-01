"""持续整形核心车道的离线契约（不打开 SLM / CCD / 激光）。

钉住的都是"错了会静默给出好看结论"的地方（契约
``report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md`` §5；2026-12-31 `5002e934` 起由 ``docs/dev/`` 迁入归档）：

* 轨迹步数与端点、硬边缘目标与 ``target_field`` 逐元素一致；
* **一次下发必配一帧一记录**：每次 ``apply_phase`` 都有落盘相位、随后一帧与对应帧文件；
* **未达标不自动跳过**：跑满每步轮次后进入 ``waypoint_blocked``，等用户决策；
  跳过/重试/中止都被记录；
* **设备只开一次关一次**：每个路径点新建 runner，但 ``open``/``close`` 不背对背；
* **暂停不下发**、**停止不再下发**；
* **保持阶段节流纠正**：只有实测 ``relative_l2`` 相对最佳值恶化 ≥ 阈值才纠正，
  纠正轮次不超过 ``hold_correction_rounds``；
* **温度跳变 >2 °C 或状态异常即 FAULT**（``state_provider`` 为 None 时如实记
  ``unavailable``，不假装测过）；
* 会话目录 ``config.json`` / ``records.jsonl`` / ``slm_state.jsonl`` / ``frames/`` /
  ``phases/`` / ``summary.json`` 齐全。

物理解法：假 bench 的帧由**它自己收到的相位**算出（``0.5 + 0.5·tanh(gain·phase)``），
假 forward 用同一式子（torch 可导），因此"闭环真的有反馈"：候选相位变好 → 实测帧
变好。``gain=0`` 时帧恒为平场，用来造"永远不达标"和"保持阶段恶化"。
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ao_shaping.gui.slm.closed_loop_shaping import (
    CapturedFrame,
    analysis_grid,
    sample_on_grid,
    target_field,
)
from ao_shaping.gui.slm.continuous_shaping import (
    AcceptancePolicy,
    ContinuousShapingSession,
    RectangleSpec,
    SessionBench,
    SessionEvent,
    SessionRecorder,
    Stage,
    TrajectoryPlan,
    build_target,
    check_target_against_psf,
    frame_thumbnail,
    predict_psf_fwhm,
    psf_probe_grid,
)
from ao_shaping.gui.slm.continuous_shaping_bench import SessionHardwareBench

# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #

_SENSOR = 40
_SPAN = 4
_GRID = 2 * _SPAN // 2 + 1  # analysis_grid(-4..4, 步长 2) → 5x5
_COLUMN = RectangleSpec(centre_x=10.0, centre_y=10.0, half_width=1.5, half_height=4.0)
_ROW = RectangleSpec(centre_x=10.0, centre_y=10.0, half_width=4.0, half_height=1.5)


def _xy() -> np.ndarray:
    return analysis_grid((10.0, 10.0), _SPAN)


def _phase_for(spec: RectangleSpec, inside: float = 0.35, outside: float = -0.35) -> np.ndarray:
    """直接给出"已经达标"的相位：目标内 +0.35 rad，目标外 -0.35 rad。"""
    mask = target_field(
        _xy(),
        centre_xy=(spec.centre_x, spec.centre_y),
        half_width=spec.half_width,
        half_height=spec.half_height,
        shape="rect",
    )
    return np.where(mask > 0, inside, outside)


class _MockBench:
    """内存相位 → 仿真远场帧的假 bench（无设备、无 IO）。"""

    def __init__(self, *, gain: float = 8.0, exposure_ms: float = 1.0) -> None:
        self.gain = float(gain)
        self.exposure_ms = float(exposure_ms)
        self.full_scale = 255.0
        self.phase = np.zeros((_GRID, _GRID), dtype=np.float64)
        self.phase_count = 0
        self.frame_count = 0
        self.open_calls = 0
        self.close_calls = 0

    def set_gain(self, gain: float) -> None:
        self.gain = float(gain)

    def open(self) -> None:
        self.open_calls += 1

    def describe(self) -> dict:
        return {"mock": True, "gain": self.gain, "exposure_ms": self.exposure_ms}

    def apply_phase(self, phase: np.ndarray) -> str:
        array = np.asarray(phase, dtype=np.float64)
        if array.shape != self.phase.shape:
            raise AssertionError(f"phase shape {array.shape} != control grid {self.phase.shape}")
        self.phase = array.copy()
        self.phase_count += 1
        return f"p{self.phase_count:03d}"

    def capture(self) -> CapturedFrame:
        self.frame_count += 1
        intensity = 0.5 + 0.5 * np.tanh(self.gain * self.phase)
        frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
        grid = _xy()
        frame[grid[..., 1].astype(int), grid[..., 0].astype(int)] = 200.0 * intensity
        return CapturedFrame(
            frame=frame,
            frame_id=self.frame_count,
            exposure_ms=self.exposure_ms,
            full_scale=self.full_scale,
            monotonic_ns=time.monotonic_ns(),
        )

    def close(self) -> None:
        self.close_calls += 1


class _MockForward:
    """与假 bench 同一物理式子的可导模型。"""

    def __init__(self, bench: _MockBench) -> None:
        self._bench = bench

    def predict(self, phase, exposure_ms=None):
        import torch

        tensor = phase if isinstance(phase, torch.Tensor) else torch.as_tensor(np.asarray(phase, dtype=np.float32))
        return 0.5 + 0.5 * torch.tanh(float(self._bench.gain) * tensor)


def _gaussian_psf_forward(
    fwhm_samples: float, *, grid: int = 32, background: float = 0.0
):
    """零相位 PSF = 已知 FWHM 的高斯（单位：分析网格采样点）。

    提供 ``params.grid_size`` 让预检真的跑起来；``background`` 用来验证预检
    先减偏置再量半高宽（常数平台不该改变 FWHM）。
    """

    class _Forward:
        params = SimpleNamespace(grid_size=grid, background=background, bias_counts=0.0)
        device = None

        def predict(self, phase, exposure_ms=None):
            import torch

            axis = np.arange(grid, dtype=np.float64) - (grid - 1) / 2.0
            sigma = fwhm_samples / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            surface = np.exp(-(axis[None, :] ** 2 + axis[:, None] ** 2) / (2.0 * sigma**2))
            return torch.as_tensor((surface + background).astype(np.float32))[None]

    return _Forward()


class _Harness:
    """把 session 的等待全部换成即时回调，便于脚本化"用户动作"。"""

    def __init__(
        self,
        plan: TrajectoryPlan,
        *,
        policy: AcceptancePolicy | None = None,
        bench: _MockBench | None = None,
        forward: object | None = ...,  # type: ignore[assignment]
        start_phase: np.ndarray | None = None,
        state_provider=None,
        candidate_policy: str = "auto",
        allow_target_below_psf: bool = False,
        tmp_path=None,
    ) -> None:
        self.bench = bench if bench is not None else _MockBench()
        self.events: list[SessionEvent] = []
        self.sleeps: list[float] = []
        self.on_sleep = None
        self.on_event = None
        self.recorder = SessionRecorder(tmp_path, config={"test": True})
        self.policy = policy or AcceptancePolicy(max_rounds_per_waypoint=8)
        self.session = ContinuousShapingSession(
            self.bench,
            xy=_xy(),
            plan=plan,
            policy=self.policy,
            recorder=self.recorder,
            start_phase=np.zeros((_GRID, _GRID)) if start_phase is None else start_phase,
            forward=_MockForward(self.bench) if forward is ... else forward,
            candidate_policy=candidate_policy,
            allow_target_below_psf=allow_target_below_psf,
            state_provider=state_provider,
            sleep=self._sleep,
            on_event=self._emit,
        )

    def _sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        if self.on_sleep is not None:
            self.on_sleep(seconds)

    def _emit(self, event: SessionEvent) -> None:
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)

    def kinds(self) -> list[str]:
        return [event.kind for event in self.events]

    def payloads(self, kind: str) -> list[dict]:
        return [event.payload for event in self.events if event.kind == kind]

    def records(self) -> list[dict]:
        text = (self.recorder.root / "records.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def slm_states(self) -> list[dict]:
        text = (self.recorder.root / "slm_state.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# 轨迹与目标
# --------------------------------------------------------------------------- #


def test_rectangle_spec_validates_and_lerps() -> None:
    start = RectangleSpec(10.0, 11.0, 2.0, 3.0)
    final = RectangleSpec(20.0, 31.0, 4.0, 1.0)
    middle = start.lerp(final, 0.5)
    assert (middle.centre_x, middle.centre_y) == pytest.approx((15.0, 21.0))
    assert (middle.half_width, middle.half_height) == pytest.approx((3.0, 2.0))
    assert start.lerp(final, 0.0).as_dict() == pytest.approx(start.as_dict())
    assert start.lerp(final, 1.0).as_dict() == pytest.approx(final.as_dict())
    with pytest.raises(ValueError):
        RectangleSpec(0.0, 0.0, 0.0, 1.0).validate()
    with pytest.raises(ValueError):
        RectangleSpec(float("nan"), 0.0, 1.0, 1.0).validate()
    with pytest.raises(ValueError):
        start.lerp(final, 1.5)


def test_trajectory_steps_from_max_geometry_step() -> None:
    start = RectangleSpec(10.0, 10.0, 4.0, 4.0)
    final = RectangleSpec(22.0, 10.0, 4.0, 4.0)  # 中心移动 12 px
    plan = TrajectoryPlan.between(start, final, max_step_px=4.0)
    assert len(plan.waypoints) == 4  # ceil(12/4)=3 步 → 4 个路径点
    assert plan.waypoints[0].as_dict() == pytest.approx(start.as_dict())
    assert plan.waypoints[-1].as_dict() == pytest.approx(final.as_dict())
    steps = [b.centre_x - a.centre_x for a, b in zip(plan.waypoints[:-1], plan.waypoints[1:], strict=True)]
    assert max(abs(step) for step in steps) <= 4.0 + 1e-9
    assert plan.as_dict()["steps"] == 3

    manual = TrajectoryPlan.between(start, final, steps=6)
    assert len(manual.waypoints) == 7
    # 尺寸变化也参与步数估算：只改半宽 12 px 同样给 3 步。
    grow = TrajectoryPlan.between(
        RectangleSpec(10.0, 10.0, 2.0, 2.0), RectangleSpec(10.0, 10.0, 14.0, 2.0), max_step_px=4.0
    )
    assert len(grow.waypoints) == 4

    with pytest.raises(ValueError):
        TrajectoryPlan.between(start, final, steps=0)
    with pytest.raises(ValueError):
        TrajectoryPlan(waypoints=(start, final), steps=5)
    with pytest.raises(ValueError):
        TrajectoryPlan(waypoints=(start,))


def test_build_target_hard_edge_matches_target_field() -> None:
    grid = _xy()
    for spec in (_COLUMN, _ROW, RectangleSpec(10.0, 10.0, 3.0, 2.0)):
        hard = build_target(grid, spec, soften_edge_px=0.0, normalize_amplitude=False)
        reference = target_field(
            grid,
            centre_xy=(spec.centre_x, spec.centre_y),
            half_width=spec.half_width,
            half_height=spec.half_height,
            shape="rect",
        )
        assert np.array_equal(hard, reference)

        normalised = build_target(grid, spec, soften_edge_px=0.0, normalize_amplitude=True)
        assert float(normalised.mean()) == pytest.approx(1.0)
        # 归一化只缩放，不改形状：两两比值一致。
        assert np.allclose(normalised / normalised.max(), hard / hard.max())


def test_build_target_softens_edges_and_rejects_empty() -> None:
    grid = _xy()
    soft = build_target(grid, _COLUMN, soften_edge_px=2.0, normalize_amplitude=False)
    assert soft.max() <= 1.0
    assert soft.min() >= 0.0
    assert np.any((soft > 0.0) & (soft < 1.0))  # 边缘真的在过渡，不是硬台阶
    assert soft[0, 0] < soft[2, 2]  # 中心比远处亮

    far = RectangleSpec(200.0, 200.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        build_target(grid, far)


def test_build_target_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        build_target(np.zeros((3, 3)), _COLUMN)
    with pytest.raises(ValueError):
        build_target(_xy(), _COLUMN, soften_edge_px=-1.0)
    with pytest.raises(ValueError):
        build_target(_xy(), RectangleSpec(10.0, 10.0, -1.0, 1.0))


def test_psf_fwhm_is_measured_in_camera_pixels() -> None:
    """FWHM 必须乘上分析网格步长（2 px），否则在采样点数上低估一半。"""
    forward = _gaussian_psf_forward(4.0)  # 4 个采样点 × 2 px = 8 px
    psf = predict_psf_fwhm(forward)

    assert psf["step_px"] == pytest.approx(2.0)
    assert psf["fwhm_px"] == pytest.approx(8.0, abs=0.35)
    assert psf["fwhm_px_x"] == pytest.approx(psf["fwhm_px_y"], abs=0.2)
    assert psf["censored"] is False


def test_psf_fwhm_ignores_a_flat_forward_bias() -> None:
    """常数平台只抬高整条剖面，半高宽不变；不减偏置则 FWHM 被压窄。"""
    plain = predict_psf_fwhm(_gaussian_psf_forward(4.0))
    biased = predict_psf_fwhm(_gaussian_psf_forward(4.0, background=500.0))

    assert biased["bias"] == pytest.approx(500.0)
    assert biased["fwhm_px"] == pytest.approx(plain["fwhm_px"], abs=1e-9)


def test_target_below_psf_is_rejected_with_the_numbers() -> None:
    psf = predict_psf_fwhm(_gaussian_psf_forward(4.0))  # FWHM 8 px
    tiny = RectangleSpec(10.0, 10.0, 1.0, 1.0)  # 2 px 边长 < 0.5 × 8 px
    reason = check_target_against_psf(tiny, psf)

    assert reason is not None
    assert "PSF FWHM 8.00 px" in reason
    assert "2.00 px" in reason
    assert check_target_against_psf(RectangleSpec(10.0, 10.0, 2.5, 2.5), psf) is None


def test_session_refuses_a_target_below_the_psf_before_opening_the_bench(tmp_path) -> None:
    """预检必须在 ``bench.open()`` 之前完成：不合格就退出，不占设备。"""
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, forward=_gaussian_psf_forward(4.0), tmp_path=tmp_path)
    summary = harness.session.run()

    assert summary.state == "fault"
    assert "PSF 预检拒绝启动" in summary.reason
    assert harness.bench.open_calls == 0
    assert harness.bench.phase_count == 0
    assert harness.bench.frame_count == 0


def test_allow_target_below_psf_override_is_recorded(tmp_path) -> None:
    """显式放行时不许静默：PSF 与放行标志都要落进 session_started 与 config。"""
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(
        plan,
        forward=_gaussian_psf_forward(4.0),
        allow_target_below_psf=True,
        tmp_path=tmp_path,
    )
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "session_started" else None
    )
    summary = harness.session.run()

    started = harness.payloads("session_started")[0]
    assert started["allow_target_below_psf"] is True
    assert started["psf"]["fwhm_px"] == pytest.approx(8.0, abs=0.4)
    assert summary.state == "stopped"  # 放行后照常启动，不是 fault


def test_session_records_the_psf_when_target_is_resolvable(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_col_big(), _col_big()))
    harness = _Harness(plan, forward=_gaussian_psf_forward(4.0), tmp_path=tmp_path)
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "session_started" else None
    )
    harness.session.run()

    started = harness.payloads("session_started")[0]
    # 8 px FWHM 的 PSF；4 px 半宽目标（8 px 边长）落在 0.5×FWHM 之外，应放行。
    assert started["psf"]["fwhm_px"] == pytest.approx(8.0, abs=0.4)
    assert started["allow_target_below_psf"] is False


def _col_big() -> RectangleSpec:
    return RectangleSpec(centre_x=10.0, centre_y=10.0, half_width=4.0, half_height=4.0)


def test_psf_probe_grid_is_one_pixel_around_the_centre() -> None:
    grid = psf_probe_grid((10.0, 12.0), span_px=2.0, step_px=1.0)

    assert grid.shape == (5, 5, 2)
    assert grid.dtype == np.float64
    assert grid[0, 0].tolist() == [8.0, 10.0]
    assert grid[2, 2].tolist() == [10.0, 12.0]
    assert grid[0, 1, 0] - grid[0, 0, 0] == pytest.approx(1.0)


def test_psf_probe_grid_defaults_cover_plus_minus_32_px() -> None:
    grid = psf_probe_grid((10.0, 10.0))

    assert grid.shape == (65, 65, 2)
    assert grid[0, 0, 0] == pytest.approx(-22.0)
    assert grid[-1, -1, 1] == pytest.approx(42.0)


def test_psf_probe_grid_rejects_non_positive_extent() -> None:
    with pytest.raises(ValueError):
        psf_probe_grid((0.0, 0.0), span_px=0.0)
    with pytest.raises(ValueError):
        psf_probe_grid((0.0, 0.0), step_px=0.0)


def test_psf_fwhm_is_under_reported_on_a_coarse_censoring_grid() -> None:
    """粗网格把半高交点截在窗口外：同一个 PSF 报得更窄（4.17 vs 10.76 px 的机理）。"""
    coarse = predict_psf_fwhm(_gaussian_psf_forward(9.0, grid=5), step_px=2.0)
    fine = predict_psf_fwhm(_gaussian_psf_forward(18.0, grid=33), step_px=1.0)

    assert coarse["censored"] is True
    assert fine["censored"] is False
    assert fine["probed_points"] == (33, 33)
    assert fine["fwhm_px"] == pytest.approx(18.0, abs=1.0)
    assert coarse["fwhm_px"] < fine["fwhm_px"]


class _ProbeAwareForward:
    """可按 ``type(self)(params, xy, device=...)`` 重建的假 forward（PSF 按相机坐标给）。"""

    instances: list[_ProbeAwareForward] = []

    def __init__(self, params, camera_xy, *, device=None) -> None:
        self.params = params
        self.camera_xy = np.asarray(camera_xy, dtype=np.float64)
        self.device = device
        _ProbeAwareForward.instances.append(self)

    @staticmethod
    def make(*, fwhm_px: float = 10.76, grid: int = 32) -> "_ProbeAwareForward":
        params = SimpleNamespace(
            grid_size=grid,
            background=0.0,
            bias_counts=0.0,
            origin_xy=(10.0, 10.0),
            fwhm_px=float(fwhm_px),
        )
        return _ProbeAwareForward(params, analysis_grid((10.0, 10.0), _SPAN))

    def predict(self, phase, exposure_ms=None):
        import torch

        xy = self.camera_xy
        sigma = float(self.params.fwhm_px) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        centre_x = float(xy[..., 0].mean())
        centre_y = float(xy[..., 1].mean())
        surface = np.exp(
            -((xy[..., 0] - centre_x) ** 2 + (xy[..., 1] - centre_y) ** 2) / (2.0 * sigma**2)
        )
        return torch.as_tensor(surface.astype(np.float32))[None]


def test_psf_preflight_uses_a_one_pixel_probe_grid(tmp_path) -> None:
    """会话网格 2 px 时半高交点会出窗；预检必须换 1 px 探针网格重量。"""
    _ProbeAwareForward.instances.clear()
    plan = TrajectoryPlan(waypoints=(_col_big(), _col_big()))
    harness = _Harness(plan, forward=_ProbeAwareForward.make(), tmp_path=tmp_path)
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "session_started" else None
    )
    summary = harness.session.run()

    started = harness.payloads("session_started")[0]
    assert started["psf"]["step_px"] == pytest.approx(1.0)
    assert started["psf"]["probed_points"] == (65, 65)
    assert started["psf"]["censored"] is False
    assert started["psf"]["fwhm_px"] == pytest.approx(10.76, abs=0.6)
    assert summary.state == "stopped"

    probe = _ProbeAwareForward.instances[-1]
    assert probe.camera_xy.shape == (65, 65, 2)


def test_psf_preflight_rejects_a_target_below_the_probed_psf(tmp_path) -> None:
    _ProbeAwareForward.instances.clear()
    plan = TrajectoryPlan(
        waypoints=(RectangleSpec(10.0, 10.0, 2.0, 2.0), RectangleSpec(10.0, 10.0, 2.0, 2.0))
    )
    harness = _Harness(plan, forward=_ProbeAwareForward.make(), tmp_path=tmp_path)
    summary = harness.session.run()

    assert summary.state == "fault"
    assert "PSF 预检拒绝启动" in summary.reason
    assert "4.00 px" in summary.reason
    assert "PSF FWHM" in summary.reason
    assert harness.bench.open_calls == 0


def test_frame_thumbnail_is_display_only_uint8() -> None:
    frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
    frame[10, 10] = 400.0
    frame[11, 11] = 200.0
    thumb = frame_thumbnail(frame, max_side=16)
    assert thumb.dtype == np.uint8
    assert max(thumb.shape) <= 16
    assert thumb.max() == 255  # 峰值归一，仅供显示
    with pytest.raises(ValueError):
        frame_thumbnail(np.zeros((0, 0)))


# --------------------------------------------------------------------------- #
# 落盘器
# --------------------------------------------------------------------------- #


def test_recorder_creates_the_session_layout(tmp_path) -> None:
    recorder = SessionRecorder(tmp_path, config={"policy": AcceptancePolicy().as_dict()})
    recorder.append({"kind": "probe", "value": np.float64(1.5), "array": np.zeros((2, 2))})
    recorder.append_slm_state({"status": "unavailable"})
    phase_path = recorder.save_phase("p1", np.zeros((3, 3)))
    frame_path = recorder.save_frame("f1", np.ones((4, 4)))
    recorder.write_summary({"state": "finished"})

    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "records.jsonl").is_file()
    assert (tmp_path / "slm_state.jsonl").is_file()
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "frames").is_dir()
    assert (tmp_path / "phases").is_dir()
    assert np.array_equal(np.load(frame_path), np.ones((4, 4)))
    assert np.array_equal(np.load(phase_path), np.zeros((3, 3)))
    records = [
        json.loads(line) for line in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["value"] == pytest.approx(1.5)  # numpy 标量被收敛成 JSON 数
    assert records[0]["array"]["shape"] == [2, 2]
    assert recorder.counts["phases"] == 1
    assert recorder.counts["frames"] == 1


# --------------------------------------------------------------------------- #
# 会话级设备事务
# --------------------------------------------------------------------------- #


def test_session_bench_opens_once_and_defers_close(tmp_path) -> None:
    inner = _MockBench()
    sleeps: list[float] = []
    bench = SessionBench(inner, recorder=None, dwell_s=0.2, sleep=sleeps.append)
    bench.open()
    bench.open()
    assert inner.open_calls == 1
    for _ in range(3):
        bench.close()  # runner 每个路径点都会调
    assert inner.close_calls == 0
    assert bench.close_calls == 3
    bench.shutdown()
    bench.shutdown()
    assert inner.close_calls == 1
    with pytest.raises(RuntimeError):
        bench.open()


def test_session_bench_dwells_and_honours_pixel_flip_floor(tmp_path) -> None:
    inner = _MockBench()
    sleeps: list[float] = []
    bench = SessionBench(inner, dwell_s=0.05, sleep=sleeps.append)
    bench.open()
    bench.apply_phase(np.zeros((_GRID, _GRID)))
    # 首帧没有基准 → 保守按满幅翻转估时（0.2 s）→ 下限生效。
    assert sleeps[-1] == pytest.approx(0.2)
    assert bench.dwell_floor_hits == 1

    sleeps.clear()
    bench.apply_phase(np.zeros((_GRID, _GRID)))
    assert sleeps[-1] == pytest.approx(0.05)  # 灰度不变 → 用户设定的停留
    assert bench.dwell_floor_hits == 1

    sleeps.clear()
    bench.apply_phase(np.full((_GRID, _GRID), np.pi))  # 半周期 → 约 100 ms 翻转
    assert 0.05 < sleeps[-1] <= 0.2
    assert bench.dwell_floor_hits == 2
    bench.shutdown()


def test_session_bench_records_every_push_and_capture(tmp_path) -> None:
    recorder = SessionRecorder(tmp_path, config={})
    inner = _MockBench()
    bench = SessionBench(inner, recorder=recorder, dwell_s=0.0, sleep=lambda _s: None)
    bench.open()
    bench.set_context(stage="initial", waypoint_index=0)
    bench.apply_phase(np.zeros((_GRID, _GRID)))
    bench.capture()
    bench.shutdown()

    records = [
        json.loads(line) for line in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    kinds = [record["kind"] for record in records]
    assert kinds == ["phase", "frame"]
    assert records[0]["stage"] == "initial"
    assert (tmp_path / "phases").is_dir() and len(list((tmp_path / "phases").glob("*.npy"))) == 1
    assert len(list((tmp_path / "frames").glob("*.npy"))) == 1
    assert bench.phase_count == 1
    assert bench.frame_count == 1


# --------------------------------------------------------------------------- #
# 主流程：INITIAL → TRANSITION → HOLD
# --------------------------------------------------------------------------- #


def test_initial_stage_is_skipped_when_baseline_already_meets(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, start_phase=_phase_for(_COLUMN), tmp_path=tmp_path)
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "hold_sample" else None
    )
    summary = harness.session.run()

    assert summary.state == "stopped"
    assert [entry["state"] for entry in summary.waypoints] == ["accepted", "accepted"]
    assert "跳过" in summary.waypoints[0]["reason"]
    assert summary.waypoints[0]["rounds"] == 1  # 只有 baseline 一轮
    assert harness.bench.open_calls == 1
    assert harness.bench.close_calls == 1
    assert summary.hold_samples >= 1


def test_transition_to_new_rectangle_reaches_hold(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _ROW))
    harness = _Harness(plan, tmp_path=tmp_path)
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "hold_sample" else None
    )
    summary = harness.session.run()

    assert summary.state == "stopped"
    assert [entry["state"] for entry in summary.waypoints] == ["accepted", "accepted"]
    for entry in summary.waypoints:
        assert entry["metrics"]["relative_l2"] <= harness.policy.max_relative_l2
        assert entry["metrics"]["correlation"] >= harness.policy.min_correlation
    assert summary.waypoints[1]["rounds"] >= 2  # baseline + 至少一次迭代

    kinds = harness.kinds()
    assert kinds[0] == "session_started"
    assert "waypoint_accepted" in kinds
    assert "hold_sample" in kinds
    assert kinds[-1] == "finished"
    assert "fault" not in kinds
    assert "waypoint_blocked" not in kinds

    # 每次下发都有一帧：闭环里 apply/capture 一一对应；保持阶段只采集。
    phase_records = [record for record in harness.records() if record["kind"] == "phase"]
    frame_records = [record for record in harness.records() if record["kind"] == "frame"]
    assert len(phase_records) == harness.bench.phase_count
    assert len(frame_records) == harness.bench.frame_count
    assert harness.bench.frame_count >= harness.bench.phase_count
    for record in phase_records:
        assert (tmp_path / "phases" / f"{record['name']}.npy").is_file()
    # 帧记录的 frame_id 严格递增，且晚于同轮下发（monotonic_ns 顺序可审计）。
    frame_ids = [record["frame_id"] for record in frame_records]
    assert frame_ids == sorted(frame_ids)
    assert harness.bench.open_calls == 1
    assert harness.bench.close_calls == 1

    # 缩略图事件与帧一一对应，供 GUI 直接渲染。
    frames = harness.payloads("frame")
    assert frames and all(payload["thumbnail"].dtype == np.uint8 for payload in frames)
    assert sum(1 for payload in frames if payload["gate_ok"]) == len(frames)


def test_waypoint_never_advances_without_user_decision(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _ROW))
    harness = _Harness(plan, bench=_MockBench(gain=0.0), tmp_path=tmp_path)
    decisions: list[str] = []

    def _on_event(event: SessionEvent) -> None:
        if event.kind != "waypoint_blocked":
            return
        decisions.append(event.payload["stage"])
        if len(decisions) == 1:
            harness.session.request_skip()
        else:
            harness.session.request_abort()

    harness.on_event = _on_event
    summary = harness.session.run()

    blocked = harness.payloads("waypoint_blocked")
    assert len(blocked) == 2  # 两个路径点都卡住，各等一次人工决策
    assert blocked[0]["rounds"] == harness.policy.max_rounds_per_waypoint + 1  # 跑满轮次
    assert blocked[0]["metrics"] is None or blocked[0]["metrics"]["correlation"] < harness.policy.min_correlation
    assert summary.state == "stopped"
    assert summary.waypoints[0]["state"] == "skipped"
    assert summary.waypoints[1]["state"] == "aborted"
    assert "用户跳过" in summary.waypoints[0]["reason"]
    skipped = [record for record in harness.records() if record["kind"] == "waypoint_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["attempt"] == 1


def test_retry_reuses_best_phase_and_is_recorded(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, bench=_MockBench(gain=0.0), tmp_path=tmp_path)
    attempts: list[int] = []

    def _on_event(event: SessionEvent) -> None:
        if event.kind != "waypoint_blocked":
            return
        attempts.append(event.payload["attempt"])
        if event.payload["attempt"] == 1:
            harness.session.request_retry()
        else:
            harness.session.request_abort()

    harness.on_event = _on_event
    summary = harness.session.run()

    assert attempts == [1, 2]  # 重试确实从同一路径点再来一次
    assert summary.state == "stopped"
    assert summary.waypoints[0]["attempts"] == 2
    blocked = harness.payloads("waypoint_blocked")
    assert blocked[1]["rounds"] == harness.policy.max_rounds_per_waypoint + 1


def test_pause_blocks_pushes_until_resumed(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, start_phase=_phase_for(_COLUMN), tmp_path=tmp_path)
    harness.session.request_pause()
    state = {"resumed": False, "pushes_at_resume": None}

    def _on_sleep(_seconds: float) -> None:
        if state["resumed"] or len(harness.sleeps) < 3:
            return
        state["resumed"] = True
        state["pushes_at_resume"] = harness.bench.phase_count
        harness.session.request_resume()

    harness.on_sleep = _on_sleep
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "hold_sample" else None
    )
    summary = harness.session.run()

    assert state["resumed"] is True
    assert state["pushes_at_resume"] == 0  # 暂停期间没有任何下发
    assert "paused" in harness.kinds()
    assert "resumed" in harness.kinds()
    assert summary.state == "stopped"
    assert [entry["state"] for entry in summary.waypoints] == ["accepted", "accepted"]


def test_stop_during_run_pushes_nothing_afterwards(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _ROW))
    harness = _Harness(plan, tmp_path=tmp_path)
    state = {"pushes": None}

    def _on_event(event: SessionEvent) -> None:
        if event.kind == "round" and state["pushes"] is None:
            state["pushes"] = harness.bench.phase_count
            harness.session.request_stop()

    harness.on_event = _on_event
    summary = harness.session.run()

    assert summary.state == "stopped"
    assert state["pushes"] is not None
    # 停止后最多再补一次回滚下发（runner 的既有收尾），不会继续推进路径点。
    assert harness.bench.phase_count <= state["pushes"] + 1
    assert harness.bench.close_calls == 1


def test_missing_forward_faults_instead_of_faking_progress(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, forward=None, tmp_path=tmp_path)
    summary = harness.session.run()

    assert summary.state == "fault"
    assert "物理预测模型" in summary.reason
    assert harness.bench.phase_count == 1  # 只会发生 baseline 那一次下发，之后不再伪造成进
    assert harness.bench.close_calls == 1
    assert "fault" in harness.kinds()


# --------------------------------------------------------------------------- #
# 保持阶段
# --------------------------------------------------------------------------- #


def test_hold_only_corrects_after_degradation(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, start_phase=_phase_for(_COLUMN), tmp_path=tmp_path)
    state = {"samples": 0}

    def _on_event(event: SessionEvent) -> None:
        if event.kind != "hold_sample":
            return
        state["samples"] = event.payload["index"]
        if event.payload["index"] == 2:
            harness.bench.set_gain(0.0)  # 采样 3 开始恶化
        if event.payload["index"] >= 4:
            harness.session.request_stop()

    harness.on_event = _on_event
    summary = harness.session.run()

    samples = harness.payloads("hold_sample")
    assert summary.hold_samples == 4
    assert [payload["correcting"] for payload in samples] == [False, False, True, True]
    corrections = harness.payloads("hold_correcting")
    assert len(corrections) == 2
    assert all(payload["rounds"] == harness.policy.hold_correction_rounds for payload in corrections)
    # 纠正轮次节流：每次纠正最多 hold_correction_rounds 轮（baseline + 3）。
    done = [record for record in harness.records() if record["kind"] == "hold_correction_done"]
    assert len(done) == 2
    assert all(record["rounds"] <= harness.policy.hold_correction_rounds + 1 for record in done)
    assert summary.state == "stopped"


# --------------------------------------------------------------------------- #
# 温度 / 状态门禁
# --------------------------------------------------------------------------- #


def _provider(temperatures, *, status: str = "ok", error=None):
    readings = iter(temperatures)

    def _read() -> dict:
        value = next(readings)
        return {
            "read_utc": "2026-11-28T00:00:00.000+00:00",
            "temperature_c": value,
            "status": status,
            "error": error,
        }

    return _read


def test_temperature_jump_faults_the_session(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(
        plan,
        start_phase=_phase_for(_COLUMN),
        state_provider=_provider([[25.0, 26.0], [28.0, 26.0]]),
        tmp_path=tmp_path,
    )
    summary = harness.session.run()

    assert summary.state == "fault"
    assert "温度跳变" in summary.reason
    assert harness.bench.phase_count == 0
    states = harness.slm_states()
    assert [state["temperature_c"] for state in states] == [[25.0, 26.0], [28.0, 26.0]]
    assert harness.bench.close_calls == 1


def test_state_error_faults_immediately(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(
        plan,
        state_provider=_provider([[25.0, 26.0]], status="error", error="ReadSU failed"),
        tmp_path=tmp_path,
    )
    summary = harness.session.run()

    assert summary.state == "fault"
    assert "ReadSU failed" in summary.reason
    assert harness.bench.phase_count == 0


def test_state_provider_absent_is_recorded_as_unavailable(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, start_phase=_phase_for(_COLUMN), tmp_path=tmp_path)
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "hold_sample" else None
    )
    summary = harness.session.run()

    assert summary.state == "stopped"
    states = harness.slm_states()
    assert states and all(state["status"] == "unavailable" for state in states)
    assert all(state["temperature_c"] is None for state in states)
    assert {state["tag"] for state in states} >= {"session_start", "initial_wp00_start", "hold"}


# --------------------------------------------------------------------------- #
# 会话产物
# --------------------------------------------------------------------------- #


def test_session_directory_holds_every_artifact(tmp_path) -> None:
    plan = TrajectoryPlan(waypoints=(_COLUMN, _ROW))
    harness = _Harness(plan, tmp_path=tmp_path)
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "hold_sample" else None
    )
    summary = harness.session.run()

    root = tmp_path
    assert (root / "config.json").is_file()
    assert (root / "records.jsonl").is_file()
    assert (root / "slm_state.jsonl").is_file()
    assert (root / "summary.json").is_file()
    assert list((root / "frames").glob("*.npy"))
    assert list((root / "phases").glob("*.npy"))

    payload = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert payload["state"] == summary.state == "stopped"
    assert payload["counts"]["phase_pushes"] == harness.bench.phase_count
    assert payload["counts"]["captures"] == harness.bench.frame_count
    assert payload["counts"]["bench_close_calls"] >= 1
    assert payload["plan"]["steps"] == 1
    assert len(payload["waypoints"]) == 2
    assert payload["policy"]["dwell_s"] == pytest.approx(AcceptancePolicy().dwell_s)
    assert summary.session_dir == str(root)
    # 阶段事件覆盖三个阶段的顺序。
    stages = [payload_["stage"] for payload_ in harness.payloads("stage")]
    assert stages[0] == Stage.INITIAL.value
    assert Stage.TRANSITION.value in stages
    assert stages[-1] == Stage.HOLD.value


def test_hold_frame_metrics_use_the_shared_analysis_grid(tmp_path) -> None:
    """保持阶段记录的指标必须来自同一分析网格（不是缩略图、不是另裁一块）。"""
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, start_phase=_phase_for(_COLUMN), tmp_path=tmp_path)
    harness.on_event = lambda event: (
        harness.session.request_stop() if event.kind == "hold_sample" else None
    )
    harness.session.run()

    sample = harness.payloads("hold_sample")[0]
    assert sample["gate_ok"] is True
    grid = _xy()
    frame_record = [
        record for record in harness.records() if record["kind"] == "frame"
    ][-1]
    frame = np.load(harness.recorder.root / frame_record["frame"])
    assert (harness.recorder.root / frame_record["phase"]).is_file()
    measured = sample_on_grid(frame, grid)
    target = build_target(grid, _COLUMN, normalize_amplitude=True)
    # 保持采样帧经同一网格采样后与目标同形，且形状确实匹配（不是平场）。
    assert measured.shape == target.shape
    assert float(np.corrcoef(measured.ravel(), target.ravel())[0, 1]) > 0.9


# --------------------------------------------------------------------------- #
# 硬件 bench 的状态读取（不打开设备）
# --------------------------------------------------------------------------- #


class _FakeSLM:
    def __init__(self, *, temperature=None, status: object = True) -> None:
        self._temperature = temperature
        self._status = status

    @property
    def temperature(self):
        if isinstance(self._temperature, Exception):
            raise self._temperature
        return self._temperature

    def _check_status(self) -> bool:
        if isinstance(self._status, Exception):
            raise self._status
        return bool(self._status)


def test_hardware_bench_state_is_closed_before_open() -> None:
    bench = SessionHardwareBench(exposure_ms=1.0)
    state = bench.read_slm_state()
    assert state["status"] == "closed"
    assert state["temperature_c"] is None


def test_hardware_bench_state_reads_temperature_and_status() -> None:
    bench = SessionHardwareBench(exposure_ms=1.0)
    bench._slm = _FakeSLM(temperature=(25.5, 26.5), status=True)  # 只注入假设备，不开实验系统
    state = bench.read_slm_state()
    assert state["status"] == "ok"
    assert state["temperature_c"] == pytest.approx([25.5, 26.5])
    assert state["error"] is None

    bench._slm = _FakeSLM(temperature=(25.5, 26.5), status=RuntimeError("ReadSU failed"))
    state = bench.read_slm_state()
    assert state["status"] == "error"
    assert "ReadSU failed" in state["error"]

    bench._slm = _FakeSLM(temperature=RuntimeError("no answer"), status=True)
    state = bench.read_slm_state()
    assert state["status"] == "ok"
    assert "no answer" in state["error"]  # 温度读失败如实记录，不伪造读数
    assert state["temperature_c"] is None


def test_hardware_bench_state_without_probe_is_unavailable() -> None:
    bench = SessionHardwareBench(exposure_ms=1.0)
    bench._slm = type("_Bare", (), {"temperature": (25.0, 26.0)})()  # 只注入假设备，不开实验系统
    state = bench.read_slm_state()
    assert state["status"] == "unavailable"
    assert state["temperature_c"] == pytest.approx([25.0, 26.0])


def test_policy_defaults_follow_the_contract() -> None:
    """契约 §2/§10：边缘软化默认 1 px，cv_field 下限默认 0.05。"""
    policy = AcceptancePolicy()
    assert policy.soften_edge_px == pytest.approx(1.0)
    assert policy.min_cv_field == pytest.approx(0.05)
    payload = policy.as_dict()
    assert payload["soften_edge_px"] == pytest.approx(1.0)
    assert payload["min_cv_field"] == pytest.approx(0.05)


def test_acceptance_requires_cv_field_above_the_floor(tmp_path) -> None:
    """平场 CV ≈ 1e-5 会骗过 corr/l2；AND 判据必须再查 ``cv_field``。"""
    policy = AcceptancePolicy(min_cv_field=0.05)
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, policy=policy, tmp_path=tmp_path)
    session = harness.session

    assert session._meets_policy(
        {"relative_l2": 0.2, "correlation": 0.99, "cv_field": 1e-5}
    ) is False
    assert session._meets_policy(
        {"relative_l2": 0.2, "correlation": 0.99, "cv_field": 0.2}
    ) is True
    # 缺字段一律不算达标（不能让旧记录"默认通过"）。
    assert session._meets_policy({"relative_l2": 0.2, "correlation": 0.99}) is False


def test_session_shares_rejected_candidate_hashes_across_runners(tmp_path) -> None:
    """去重表必须跨路径点共享，否则换个路径点又从零开始重复下发。"""
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    harness = _Harness(plan, tmp_path=tmp_path)
    target = build_target(_xy(), _COLUMN, soften_edge_px=harness.policy.soften_edge_px)

    first = harness.session._new_runner(target, np.zeros((_GRID, _GRID)))
    second = harness.session._new_runner(target, np.zeros((_GRID, _GRID)))

    assert first.config.reject_duplicate_candidates is True
    assert first.config.max_consecutive_duplicate_candidates == 3
    assert first.config.rejected_candidate_hashes is harness.session._rejected_candidate_hashes
    assert second.config.rejected_candidate_hashes is first.config.rejected_candidate_hashes


def test_policy_rejects_nonsense() -> None:
    with pytest.raises(ValueError):
        AcceptancePolicy(max_relative_l2=-0.1)
    with pytest.raises(ValueError):
        AcceptancePolicy(min_correlation=1.5)
    with pytest.raises(ValueError):
        AcceptancePolicy(dwell_s=0.0)
    with pytest.raises(ValueError):
        AcceptancePolicy(max_rounds_per_waypoint=0)
    with pytest.raises(ValueError):
        AcceptancePolicy(soften_edge_px=-2.0)
    with pytest.raises(ValueError):
        AcceptancePolicy(min_cv_field=-0.1)


def test_session_rejects_bad_construction(tmp_path) -> None:
    recorder = SessionRecorder(tmp_path, config={})
    plan = TrajectoryPlan(waypoints=(_COLUMN, _COLUMN))
    policy = AcceptancePolicy()
    with pytest.raises(ValueError):
        ContinuousShapingSession(
            _MockBench(),
            xy=np.zeros((3, 3)),
            plan=plan,
            policy=policy,
            recorder=recorder,
            start_phase=np.zeros((_GRID, _GRID)),
        )
    with pytest.raises(ValueError):
        ContinuousShapingSession(
            _MockBench(),
            xy=_xy(),
            plan=plan,
            policy=policy,
            recorder=recorder,
            start_phase=np.zeros((_GRID, _GRID)),
            candidate_policy="manual",
        )
    with pytest.raises(ValueError):
        ContinuousShapingSession(
            _MockBench(),
            xy=_xy(),
            plan=plan,
            policy=policy,
            recorder=recorder,
            start_phase=np.zeros((_GRID, _GRID, 1)),
        )
