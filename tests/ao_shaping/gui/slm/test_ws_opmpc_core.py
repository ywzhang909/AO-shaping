"""WS-OPMPC 核心算法与动态闭环会话的纯离线单元测试（零硬件依赖）。"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.drivers.slm.santec.driver import Santec
from ao_shaping.tools.slm.ws_opmpc.bench import (
    RealWSOPMPCBench,
    SimulatedWSOPMPCBench,
)
from ao_shaping.tools.slm.ws_opmpc.session import (
    DynamicShapingEvent,
    WSOPMPCConfig,
    WSOPMPCSession,
)
from ao_shaping.utils.image.offaxis_roi import (
    SHAPES,
    TargetSpec,
    build_target_mask,
    evaluate_roi_metrics,
)
from ao_shaping.utils.slm.offaxis_calibration import (
    ENCODING_SCALE,
    PANEL_H,
    PANEL_W,
    Stage1Calibration,
)


def test_stage1_calibration_parses_valid_and_rejects_incomplete(tmp_path: Path) -> None:
    payload = {
        "verdict": "STAGE01_COMPLETE",
        "stage1a_flat": {"zero_xy_ccd": [1373, 929]},
        "stage1b_pupil": {
            "recommended_pupil": {
                "centre_x_slm": 868.0,
                "centre_y_slm": 597.6,
                "working_gate_radius_px": 420.0,
            }
        },
        "stage1c_carrier_roi": {
            "jacobian": {
                "jacobian_ccd_px_per_cyc_per_slm_px": [[7596.9, -267.6], [279.7, 7546.3]],
                "rms_residual_px": 1.62,
            },
            "best_carrier": {
                "axis": "y",
                "sign": 1,
                "period_px": 16,
                "fx_cyc_per_px": 0.0,
                "fy_cyc_per_px": 0.0625,
            },
            "roi_actual_size": [512, 512],
            "roi_actual_center": [1356, 1402],
            "roi_exposure_ladder": [{"exposure_ms": 0.05, "peak": 2403, "saturated_px": 0}],
        },
    }
    good = tmp_path / "record.json"
    good.write_text(json.dumps(payload), encoding="utf-8")
    cal = Stage1Calibration.from_record_file(good)
    assert cal.pupil_cx_slm == pytest.approx(868.0)
    assert cal.working_gate_radius_px == pytest.approx(420.0)
    assert cal.roi_size == (512, 512)
    assert cal.recommended_start_exposure_ms == pytest.approx(0.05)
    assert "420px" in cal.summary_text()

    assert cal.with_direction() is cal
    with pytest.raises(ValueError, match="x-"):
        cal.with_direction("x-")

    # 光路旋转时按CCD位移而非SLM轴名判断方向。
    payload["stage1c_carrier_roi"]["carrier_rows"] = [
        dict(payload["stage1c_carrier_roi"]["best_carrier"], sign=-1, fy_cyc_per_px=-0.0625,
             first_order_xy_ccd=[1848.56, 947.54], E128_mean=100),
        dict(payload["stage1c_carrier_roi"]["best_carrier"], period_px=32, fy_cyc_per_px=-0.03125,
             first_order_xy_ccd=[1611, 937], E128_mean=200),
    ]
    good.write_text(json.dumps(payload), encoding="utf-8")
    source = Stage1Calibration.from_record_file(good)
    selected = source.with_direction()
    assert selected == source.with_direction("x+")
    assert selected.roi_center == (1849, 948)
    assert selected.carrier_fy_cyc_per_px == -0.0625
    assert source.with_direction("original").roi_center == (1356, 1402)
    with pytest.raises(ValueError, match="ROI"):
        source.with_roi((2200, 512)).with_direction()

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"verdict": "INCOMPLETE"}), encoding="utf-8")
    with pytest.raises(ValueError, match="STAGE01_COMPLETE"):
        Stage1Calibration.from_record_file(bad)


def test_build_target_mask_covers_all_seven_shapes() -> None:
    for shape in SHAPES:
        spec = TargetSpec(shape=shape, offset_x_px=15.0, offset_y_px=-10.0, half_w_px=70.0, half_h_px=65.0)
        img, core = build_target_mask(spec, 256, 256)
        assert img.shape == (256, 256)
        assert img.dtype == np.float32
        assert float(img.sum()) == pytest.approx(1.0, rel=1e-4)
        assert core.shape == (256, 256)
        assert core.dtype == np.bool_
        assert int(core.sum()) > 100


def test_compose_panel_gray_zeros_outside_pupil_and_respects_range() -> None:
    cal = Stage1Calibration.default_simulated()
    shaper = OffAxisPhysicalShaper(cal, device="cpu")
    spec = TargetSpec(shape="star", half_w_px=75.0, half_h_px=75.0)
    init_p = shaper.smooth_quadratic_init(spec)
    gray, compose_ms = shaper.compose_panel_gray(init_p)
    assert gray.shape == (PANEL_H, PANEL_W)
    assert gray.dtype == np.uint16
    assert int(gray.max()) <= ENCODING_SCALE
    assert int(gray[~shaper.panel_pupil_mask_np].max()) == 0
    assert int(gray[shaper.panel_pupil_mask_np].max()) > 0
    assert compose_ms >= 0.0


def test_session_converges_and_switches_targets_live_on_simulated_bench() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = SimulatedWSOPMPCBench(cal, device="cpu", seed=42)
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=18,
        refine_steps=10,
        max_rounds_per_target=4,
        hold_poll_interval_s=0.02,
    )
    events: list[DynamicShapingEvent] = []
    switched = False
    session: WSOPMPCSession | None = None

    ring_rounds = 0

    def _on_event(ev: DynamicShapingEvent) -> None:
        nonlocal switched, ring_rounds
        events.append(ev)
        if session is None:
            return
        if not switched and (ev.round_index >= 2 or ev.kind == "hold"):
            switched = True
            session.set_target(TargetSpec(shape="ring", offset_x_px=15.0, offset_y_px=-10.0, half_w_px=70.0, half_h_px=70.0))
        elif switched and ev.target.shape == "ring" and ev.kind in ("target_switched", "round", "hold"):
            ring_rounds += 1
            if ring_rounds >= 2 or ev.kind == "hold":
                session.stop()

    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        on_event=_on_event,
        device="cpu",
    )
    summary = session.run()
    assert summary["state"] == "stopped"
    assert summary["rounds"] >= 3
    assert bench._opened is False  # 退出必释放台架

    square_evs = [e for e in events if e.metrics is not None and e.target.shape == "square"]
    ring_evs = [e for e in events if e.metrics is not None and e.target.shape == "ring"]
    assert len(square_evs) >= 2
    assert len(ring_evs) >= 2
    assert max(e.metrics.target_pearson_roi for e in square_evs if e.metrics) >= 0.85
    assert max(e.metrics.target_pearson_roi for e in ring_evs if e.metrics) >= 0.85


def test_evaluate_roi_metrics_detects_uniform_target() -> None:
    spec = TargetSpec(shape="circle", half_w_px=70.0, half_h_px=70.0)
    target, core = build_target_mask(spec, 256, 256)
    ideal_frame = np.clip(np.round(15.0 + 2000.0 * (target / float(target.max()))), 0, 4095).astype(np.uint16)
    m = evaluate_roi_metrics(ideal_frame, target, core)
    assert m.saturated_px == 0
    assert m.target_pearson_roi > 0.99
    assert m.core_cv_bgsub < 0.05
    assert m.passes_gate(0.75, 0.35) is True


def test_gpu_evaluator_matches_cpu_reference() -> None:
    cal = Stage1Calibration.default_simulated()
    shaper = OffAxisPhysicalShaper(cal, device="cpu", use_cuda_graph=False)
    spec = TargetSpec(shape="cross", offset_x_px=12.0, offset_y_px=-8.0, half_w_px=70.0, half_h_px=70.0)
    ctx = shaper.prepare_target_context(spec, 512, 512)
    rng = np.random.default_rng(7)
    frame = np.clip(
        np.round(18.0 + 2200.0 * (ctx.target_np / float(ctx.target_np.max())) + rng.normal(0.0, 4.0, size=(512, 512))),
        0,
        4095,
    ).astype(np.uint16)
    m_cpu = evaluate_roi_metrics(frame, ctx.target_np, ctx.core_np)
    m_fast, excess_t, prev = shaper.evaluate_roi_gpu(frame, ctx, need_preview=True)
    assert prev is not None and prev.shape == (128, 128)
    assert excess_t.shape == (512, 512)
    assert m_fast.target_pearson_roi == pytest.approx(m_cpu.target_pearson_roi, abs=1e-4)
    assert m_fast.core_cv_bgsub == pytest.approx(m_cpu.core_cv_bgsub, abs=1e-4)
    assert m_fast.ee_window == pytest.approx(m_cpu.ee_window, abs=1e-4)
    assert m_fast.saturated_px == m_cpu.saturated_px


def test_online_bench_model_refiner_improves_correlation_on_aberrated_bench() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = SimulatedWSOPMPCBench(cal, device="cpu", seed=19)
    shaper = OffAxisPhysicalShaper(cal, device="cpu", use_cuda_graph=False)
    spec = TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0)
    ctx = shaper.prepare_target_context(spec, 512, 512)
    p_init = shaper.smooth_quadratic_init(spec)
    p_opt, _ = shaper.optimize_phase(ctx.target_t, ctx.core_f_t, p_init, steps=16, lr=0.35)
    gray, _ = shaper.compose_panel_gray(p_opt)
    fr = bench.push_and_grab(gray, settle_s=0.0, discard_frames=0)
    _, excess_t, _ = shaper.evaluate_roi_gpu(fr, ctx, need_preview=False)
    improved, delta_corr = shaper.refine_bench_model_online(p_opt, excess_t, steps=10)
    assert improved is True
    assert delta_corr > 0.002


def test_real_bench_slot_rotation_and_single_push_exposure_tuning() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = RealWSOPMPCBench(cal)
    seen_slots: list[int] = []
    for _ in range(130):
        s = bench._next_memory_slot()
        assert 2 <= s <= 125
        if seen_slots:
            assert s != seen_slots[-1]
        seen_slots.append(s)

    # Mock SLM & Cam to prove tune_exposure_and_grab pushes SLM strictly ONCE
    class _FakeSLM:
        def __init__(self) -> None:
            self.calls: list[int | None] = []

        def display_data(self, gray: np.ndarray, *, wait_time_s: float = 0.0, memory_number: int | None = None) -> int:
            _ = (gray, wait_time_s)
            self.calls.append(memory_number)
            return memory_number or 2

    class _FakeCam:
        def __init__(self) -> None:
            self.exp = 0.5

        def reset_exposure_time(self, ms: float) -> float:
            self.exp = float(ms)
            return self.exp

        def get_exposure_time_ms(self) -> float:
            return self.exp

        def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
            _ = (n_sample, skip_first)
            val = min(4095, int(round(self.exp * 2000.0)))
            return np.full((64, 64), val, dtype=np.uint16)

    fake_slm = _FakeSLM()
    fake_cam = _FakeCam()
    bench._slm = fake_slm
    bench._cam = fake_cam
    bench._exposure_ms = 0.5
    gray = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    exp_ms, frame = bench.tune_exposure_and_grab(gray, settle_s=0.0, discard_frames=0)
    assert len(fake_slm.calls) == 1  # 无论调几次曝光，SLM 严格只推送 1 次！
    assert 1200 <= int(frame.max()) <= 3000
    assert exp_ms == pytest.approx(fake_cam.exp)


def test_session_wakes_immediately_from_hold_and_reuses_shape_cache() -> None:
    import time

    cal = Stage1Calibration.default_simulated()
    bench = SimulatedWSOPMPCBench(cal, device="cpu", seed=99, simulated_slm_write_s=0.02)
    cfg = WSOPMPCConfig(
        settle_s=0.01,
        min_settle_s=0.005,
        discard_frames=0,
        init_steps=16,
        refine_steps=8,
        max_rounds_per_target=3,
        hold_poll_interval_s=5.0,  # 极长轮询间隔，验证事件唤醒无需死等 5s
        use_cuda_graph=False,
        enable_shape_cache=True,
        online_model_refine=True,
        pipeline_hardware=True,
    )
    session: WSOPMPCSession | None = None
    events: list[DynamicShapingEvent] = []
    stage = 0
    t_switch_sent = 0.0
    wake_latency_s = 99.0

    def _on_event(ev: DynamicShapingEvent) -> None:
        nonlocal stage, t_switch_sent, wake_latency_s
        events.append(ev)
        assert session is not None
        if stage == 0 and ev.state == "holding" and ev.target.shape == "square":
            stage = 1
            t_switch_sent = time.perf_counter()
            session.set_target(TargetSpec(shape="ring", half_w_px=75.0, half_h_px=75.0))
        elif stage == 1 and ev.kind == "target_switched" and ev.target.shape == "ring":
            wake_latency_s = time.perf_counter() - t_switch_sent
            stage = 2
            session.set_target(TargetSpec(shape="square", offset_x_px=15.0, offset_y_px=-10.0, half_w_px=75.0, half_h_px=75.0))
        elif stage == 2 and ev.kind == "target_switched" and ev.target.shape == "square":
            session.stop()

    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        on_event=_on_event,
        device="cpu",
    )
    summary = session.run()
    assert summary["state"] == "stopped"
    assert wake_latency_s < 1.5  # 远小于 5.0s hold_poll_interval_s，证明秒级事件唤醒
    revisit = [e for e in events if e.kind == "target_switched" and e.target.shape == "square" and e.target.offset_x_px == 15.0]
    assert len(revisit) == 1
    assert "[缓存热启]" in revisit[0].message

def test_default_shaper_parameters_and_behavior_remain_unchanged() -> None:
    cal = Stage1Calibration.default_simulated()
    shaper = OffAxisPhysicalShaper(cal, device="cpu")
    assert (shaper.roi_w, shaper.roi_h) == (512, 512)
    assert (shaper.eval_w, shaper.eval_h) == (128, 128)
    assert shaper.ctrl_grid == 256
    assert shaper.fft_size == 512
    assert shaper.patch_slm_px == 992
    assert shaper.psf_sigma_px == pytest.approx(1.5)
    assert shaper.slm_step == pytest.approx(992.0 / 256.0)
    bench_default = SimulatedWSOPMPCBench(cal, device="cpu", seed=3)
    assert bench_default.roi_size == (512, 512)
    assert bench_default.eval_size == (128, 128)
    assert bench_default.ctrl_grid == 256
    assert bench_default.fft_size == 512
    assert bench_default.patch_slm_px == 992
    assert bench_default.psf_sigma_px == pytest.approx(1.5)
    session_default = WSOPMPCSession(cal, bench_default, WSOPMPCConfig(), TargetSpec(shape="square"))
    assert session_default._roi_size == (512, 512)
    assert (session_default.shaper.eval_w, session_default.shaper.eval_h) == (128, 128)

    spec = TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0)
    phase = shaper.smooth_quadratic_init(spec)
    out = shaper.forward_roi_128(phase)
    assert tuple(out.shape) == (128, 128)
    prev = shaper.phase_preview_128(phase)
    assert prev.shape == (128, 128)
    ctx = shaper.prepare_target_context(spec, 512, 512)
    assert ctx.target_np.shape == (512, 512)
    assert ctx.target_preview.shape == (128, 128)
    assert ctx.core_128_f_t.shape == (128, 128)


def test_custom_roi_eval_and_patch_sizes_pass_through() -> None:
    cal = Stage1Calibration.default_simulated()
    cal640 = cal.with_roi((640, 640))
    assert cal.roi_size == (512, 512)  # 原标定必须保持不变
    assert cal640.roi_size == (640, 640)
    assert cal640.roi_center == cal.roi_center
    cal640_shift = cal.with_roi((640, 640), roi_center=(1300, 1400))
    assert cal640_shift.roi_center == (1300, 1400)
    with pytest.raises(ValueError):
        cal.with_roi((0, 640))

    shaper = OffAxisPhysicalShaper(
        cal,
        device="cpu",
        roi_size=(640, 640),
        eval_size=(160, 160),
        patch_slm_px=992,
        psf_sigma_px=2.0,
    )
    assert (shaper.roi_w, shaper.roi_h) == (640, 640)
    assert (shaper.eval_w, shaper.eval_h) == (160, 160)
    assert shaper.patch_slm_px == 992
    assert shaper.psf_sigma_px == pytest.approx(2.0)
    spec = TargetSpec(shape="circle", half_w_px=120.0, half_h_px=120.0)
    phase = shaper.smooth_quadratic_init(spec)
    out = shaper.forward_roi_128(phase)
    assert tuple(out.shape) == (160, 160)
    assert shaper.phase_preview_128(phase).shape == (160, 160)
    ctx = shaper.prepare_target_context(spec, 640, 640)
    assert ctx.target_np.shape == (640, 640)
    assert ctx.target_preview.shape == (160, 160)
    assert ctx.core_128_f_t.shape == (160, 160)

    eval_shaper = OffAxisPhysicalShaper(cal, device="cpu", eval_size=(96, 160))
    assert (eval_shaper.eval_w, eval_shaper.eval_h) == (96, 160)
    assert tuple(eval_shaper.forward_roi_128(phase).shape) == (160, 96)

    sim = SimulatedWSOPMPCBench(
        cal,
        device="cpu",
        seed=11,
        roi_size=(640, 640),
        eval_size=(160, 160),
        ctrl_grid=256,
        fft_size=512,
        patch_slm_px=992,
        psf_sigma_px=2.0,
    )
    assert sim.roi_size == (640, 640)
    assert sim._last_frame.shape == (640, 640)
    assert (sim._shaper.eval_w, sim._shaper.eval_h) == (160, 160)
    assert sim.eval_size == (160, 160)
    assert sim.ctrl_grid == 256
    assert sim.fft_size == 512
    assert sim.patch_slm_px == 992
    assert sim.psf_sigma_px == pytest.approx(2.0)

    real = RealWSOPMPCBench(cal, roi_size=(640, 640))
    assert real._requested_roi_size == (640, 640)
    assert real._cal.roi_size == (640, 640)

    cfg = WSOPMPCConfig(
        roi_size=(640, 640),
        eval_size=(160, 160),
        ctrl_grid=256,
        fft_size=512,
        patch_size=992,
        psf_sigma_px=2.0,
    )
    session = WSOPMPCSession(
        cal,
        sim,
        cfg,
        TargetSpec(shape="square", half_w_px=120.0, half_h_px=120.0),
        device="cpu",
    )
    assert session._roi_size == (640, 640)
    assert session.calibration.roi_size == (640, 640)
    assert (session.shaper.eval_w, session.shaper.eval_h) == (160, 160)
    assert session.shaper.patch_slm_px == 992
    assert session.shaper.psf_sigma_px == pytest.approx(2.0)
    assert cal.roi_size == (512, 512)


def test_geometry_limits_and_target_validation_reject_out_of_bounds() -> None:
    from dataclasses import replace

    from ao_shaping.utils.image.offaxis_roi import (
        max_target_half_px,
        max_target_offset_px,
        validate_target_geometry,
    )

    assert max_target_half_px((512, 512)) == pytest.approx(214.0)
    assert max_target_offset_px((512, 512), half_w_px=75.0, half_h_px=75.0) == pytest.approx((139.0, 139.0))
    assert max_target_half_px((640, 640)) == pytest.approx(278.0)
    assert max_target_offset_px((640, 640), half_w_px=75.0, half_h_px=75.0) == pytest.approx((203.0, 203.0))
    assert max_target_half_px((768, 768)) == pytest.approx(342.0)
    assert max_target_offset_px((768, 768), half_w_px=75.0, half_h_px=75.0) == pytest.approx((267.0, 267.0))

    with pytest.raises(ValueError, match="半宽"):
        validate_target_geometry(TargetSpec(shape="square", half_w_px=215.0, half_h_px=75.0), (512, 512))
    with pytest.raises(ValueError, match="半高"):
        validate_target_geometry(TargetSpec(shape="square", half_w_px=75.0, half_h_px=215.0), (512, 512))
    with pytest.raises(ValueError, match="水平安全上限"):
        validate_target_geometry(TargetSpec(shape="square", offset_x_px=140.0, half_w_px=75.0, half_h_px=75.0), (512, 512))
    with pytest.raises(ValueError, match="零级"):
        validate_target_geometry(
            TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
            (512, 512),
            zero_xy_ccd=(1376, 1402),
            roi_center_xy=(1356, 1402),
        )

    cal = Stage1Calibration.default_simulated()
    bench = SimulatedWSOPMPCBench(cal, device="cpu", seed=5)
    cfg = WSOPMPCConfig()
    with pytest.raises(ValueError):
        WSOPMPCSession(
            cal,
            bench,
            cfg,
            TargetSpec(shape="square", half_w_px=215.0, half_h_px=75.0),
            device="cpu",
        )

    ok_target = TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0)
    session = WSOPMPCSession(cal, bench, cfg, ok_target, device="cpu")
    with pytest.raises(ValueError):
        session.set_target(TargetSpec(shape="square", half_w_px=75.0, half_h_px=300.0))

    near_zero_cal = replace(cal, zero_xy_ccd=(1376, 1402))
    bench_nz = SimulatedWSOPMPCBench(near_zero_cal, device="cpu", seed=5)
    with pytest.raises(ValueError, match="零级"):
        WSOPMPCSession(near_zero_cal, bench_nz, cfg, ok_target, device="cpu")


def test_session_rejects_bench_roi_mismatch_at_run() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = SimulatedWSOPMPCBench(cal, device="cpu", seed=9)
    cfg = WSOPMPCConfig(
        roi_size=(640, 640),
        eval_size=(160, 160),
        settle_s=0.0,
        discard_frames=0,
        init_steps=4,
        refine_steps=2,
        max_rounds_per_target=1,
        hold_poll_interval_s=0.01,
    )
    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=80.0, half_h_px=80.0),
        device="cpu",
    )
    summary = session.run()
    assert summary["state"] == "fault"
    assert "不一致" in summary.get("error", "")


def test_session_rejects_bench_eval_or_patch_mismatch_at_run() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = SimulatedWSOPMPCBench(cal, device="cpu", seed=17)
    cfg = WSOPMPCConfig(
        eval_size=(160, 160),
        settle_s=0.0,
        discard_frames=0,
        init_steps=2,
        refine_steps=1,
        max_rounds_per_target=1,
        hold_poll_interval_s=0.01,
    )
    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        device="cpu",
    )
    summary = session.run()
    assert summary["state"] == "fault"
    assert "不一致" in summary.get("error", "")

    bench_small_patch = SimulatedWSOPMPCBench(cal, device="cpu", seed=17, patch_slm_px=768)
    cfg_ok = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=2,
        refine_steps=1,
        max_rounds_per_target=1,
        hold_poll_interval_s=0.01,
    )
    session_patch = WSOPMPCSession(
        cal,
        bench_small_patch,
        cfg_ok,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        device="cpu",
    )
    summary_patch = session_patch.run()
    assert summary_patch["state"] == "fault"
    assert "patch_slm_px" in summary_patch.get("error", "")


class _RecordingBench:
    """包装仿真台架并记录相机释放/重获与关闭时的 ``keep_phase`` 参数。"""

    def __init__(self, inner: SimulatedWSOPMPCBench) -> None:
        self._inner = inner
        self.opened = threading.Event()
        self.released = threading.Event()
        self.reacquired = threading.Event()
        self.close_keep: list[bool] = []
        self.exported: list[Path] = []

    def open(self) -> None:
        self._inner.open()
        self.opened.set()

    def release_camera(self) -> None:
        self._inner.release_camera()
        self.released.set()

    def reacquire_camera(self) -> None:
        self._inner.reacquire_camera()
        self.reacquired.set()

    def close(self, keep_phase: bool = False) -> None:
        self.close_keep.append(keep_phase)
        self._inner.close(keep_phase=keep_phase)

    def save_current_phase(self, path: str | Path) -> Path:
        saved = self._inner.save_current_phase(path)
        self.exported.append(saved)
        return saved

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def test_session_pause_releases_camera_and_keeps_phase_on_stop() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = _RecordingBench(SimulatedWSOPMPCBench(cal, device="cpu", seed=11))
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=8,
        refine_steps=6,
        max_rounds_per_target=100,
        hold_poll_interval_s=0.02,
    )
    paused = threading.Event()
    events: list[DynamicShapingEvent] = []

    def _on_event(ev: DynamicShapingEvent) -> None:
        events.append(ev)
        if ev.state == "paused":
            paused.set()

    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        on_event=_on_event,
        device="cpu",
    )
    thread = threading.Thread(target=session.run, daemon=True)
    thread.start()
    try:
        assert bench.opened.wait(60.0), "台架未按时打开"
        assert session.pause(timeout_s=60.0) is True
        assert bench.released.is_set(), "暂停后未释放相机"
        assert paused.wait(10.0), "未收到 paused 状态事件"
        assert any("相机已释放" in ev.message for ev in events if ev.state == "paused")

        session.resume()
        assert bench.reacquired.wait(60.0), "恢复后未重新获取相机"
    finally:
        session.stop()
        thread.join(120.0)
    assert not thread.is_alive()
    assert bench.close_keep == [True], "停止时应保持 SLM 相位关闭"


def test_session_pause_exports_current_phase(tmp_path: Path) -> None:
    """暂停时把最近一次下发的 SLM 灰度写为 CSV，且可由 Santec.load_gray_from_csv 回读。"""
    cal = Stage1Calibration.default_simulated()
    bench = _RecordingBench(SimulatedWSOPMPCBench(cal, device="cpu", seed=12))
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=8,
        refine_steps=6,
        max_rounds_per_target=100,
        hold_poll_interval_s=0.02,
        max_iterations=0,
        target_pearson_gate=0.50,
        target_cv_gate=0.99,  # 宽松门限，快速进入 Hold
    )
    paused = threading.Event()
    events: list[DynamicShapingEvent] = []

    def _on_event(ev: DynamicShapingEvent) -> None:
        events.append(ev)
        if ev.state == "paused":
            paused.set()

    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        on_event=_on_event,
        device="cpu",
    )
    thread = threading.Thread(target=session.run, daemon=True)
    thread.start()
    try:
        assert bench.opened.wait(60.0), "台架未按时打开"
        assert session.pause(timeout_s=60.0) is True
        assert bench.released.wait(60.0), "暂停后未释放相机"
        assert paused.wait(10.0), "未收到 paused 状态事件"
        exported = session.save_current_phase(tmp_path / "paused_phase.csv")
        assert exported.is_file(), f"导出文件未被创建: {exported}"
        assert bench.exported == [exported], "bench 未记录导出路径"
        assert len(bench.exported) == 1
        back = Santec.load_gray_from_csv(exported)
        assert back.shape == (1200, 1920)
        assert back.dtype == np.uint16
        assert (back == bench._inner.current_gray()).all(), "导出灰度与 bench 当前灰度不一致"
    finally:
        session.stop()
        thread.join(120.0)
    assert not thread.is_alive()


def test_session_max_iterations_stops_and_keeps_phase() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = _RecordingBench(SimulatedWSOPMPCBench(cal, device="cpu", seed=5))
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=8,
        refine_steps=6,
        max_rounds_per_target=100,
        hold_poll_interval_s=0.01,
        max_iterations=3,
        # 严格门限：避免仿真台架首轮即达标转入保持态，使迭代轮数与上限可精确核对
        target_pearson_gate=0.999,
        target_cv_gate=0.001,
    )
    events: list[DynamicShapingEvent] = []
    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        on_event=events.append,
        device="cpu",
    )
    summary = session.run()
    assert summary["state"] == "stopped"
    assert summary["rounds"] == 3
    stopped = [ev for ev in events if ev.kind == "stopped"]
    assert stopped and "最大迭代次数 3" in stopped[-1].message
    assert bench.close_keep == [True]


def test_session_max_rounds_per_target_stops_in_hold() -> None:
    """宽松门限下首轮即达标进入 Hold，单目标轮数上限仍应终止会话。"""
    cal = Stage1Calibration.default_simulated()
    bench = _RecordingBench(SimulatedWSOPMPCBench(cal, device="cpu", seed=7))
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=8,
        refine_steps=6,
        max_rounds_per_target=2,
        hold_poll_interval_s=0.01,
        max_iterations=0,
        target_pearson_gate=0.50,
        target_cv_gate=0.99,
    )
    events: list[DynamicShapingEvent] = []
    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        on_event=events.append,
        device="cpu",
    )
    summary = session.run()
    assert summary["state"] == "stopped"
    assert summary["rounds"] == 2
    stopped = [ev for ev in events if ev.kind == "stopped"]
    assert stopped and "上限轮数 2" in stopped[-1].message
    holds = [ev for ev in events if ev.kind == "hold"]
    assert holds, "进入保持态后应产生 hold 事件"
    assert all(ev.phase_preview is not None for ev in holds)
    assert holds[-1].phase_preview.shape == (128, 128)


def test_stop_event_stops_session_in_hold() -> None:
    """进入 Hold 后 stop() 必须能退出，不能死在轮询里。"""
    cal = Stage1Calibration.default_simulated()
    bench = _RecordingBench(SimulatedWSOPMPCBench(cal, device="cpu", seed=8))
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=8,
        refine_steps=6,
        max_rounds_per_target=100,
        hold_poll_interval_s=0.05,
        max_iterations=0,
        target_pearson_gate=0.50,
        target_cv_gate=0.99,
    )
    events: list[DynamicShapingEvent] = []
    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        on_event=events.append,
        device="cpu",
    )
    thread = threading.Thread(target=session.run, daemon=True)
    thread.start()
    try:
        # 等进入 Hold：状态事件含"保持监测"
        for _ in range(200):
            if any("保持监测" in ev.message for ev in events if ev.kind == "hold"):
                break
            time.sleep(0.02)
        else:
            raise AssertionError("未按时进入 Hold 保持监测态")
        session.stop()
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "stop() 后工作线程未退出"
    finally:
        session.stop()
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert bench.close_keep == [True]


def test_session_can_zero_slm_on_stop_when_keep_phase_disabled() -> None:
    cal = Stage1Calibration.default_simulated()
    bench = _RecordingBench(SimulatedWSOPMPCBench(cal, device="cpu", seed=6))
    cfg = WSOPMPCConfig(
        settle_s=0.0,
        discard_frames=0,
        init_steps=4,
        refine_steps=2,
        max_rounds_per_target=100,
        hold_poll_interval_s=0.01,
        max_iterations=1,
        keep_phase_on_stop=False,
    )
    session = WSOPMPCSession(
        cal,
        bench,
        cfg,
        TargetSpec(shape="square", half_w_px=75.0, half_h_px=75.0),
        device="cpu",
    )
    summary = session.run()
    assert summary["state"] == "stopped"
    assert bench.close_keep == [False]


@pytest.mark.parametrize("direction", ["x+", "x-", "y+", "y-"])
def test_simulated_offaxis_direction(direction: str) -> None:
    from dataclasses import replace

    cal = Stage1Calibration.default_simulated()
    selected = cal.with_direction(direction)
    axis = "xy".index(direction[0])
    sign = 1 if direction[1] == "+" else -1
    assert (selected.roi_center[axis] - cal.zero_xy_ccd[axis]) * sign > 400
    assert selected.carrier_sign == sign
    assert replace(cal, ccd_size=(1944, 2592)).with_direction().carrier_axis == "y"


def test_direction_window_accepts_only_device_grid_alignment() -> None:
    from types import SimpleNamespace

    cal = Stage1Calibration.default_simulated().with_roi((512, 512), roi_center=(1849, 948))
    bench = RealWSOPMPCBench(cal)
    feature = SimpleNamespace(get_range=lambda: {"min": 0, "max": 2080, "inc": 4})
    cam = SimpleNamespace(
        cam=SimpleNamespace(OffsetX=feature, OffsetY=feature),
        open=lambda: None, get_exposure_time_ms=lambda: 0.05,
        reset_window=lambda **kwargs: ((512, 512), (1848, 948)),
    )
    bench._open_camera_and_roi(cam)
    assert bench.roi_center == (1848, 948)
    cam.reset_window = lambda **kwargs: ((512, 512), (1844, 948))
    with pytest.raises(RuntimeError, match="回读"):
        bench._open_camera_and_roi(cam)


@pytest.mark.parametrize("first_pass", [1, 9])
def test_training_pauses_on_current_p_and_cv_then_resumes_with_new_gates(
    first_pass: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from dataclasses import replace

    cal = Stage1Calibration.default_simulated()
    bench = _RecordingBench(SimulatedWSOPMPCBench(cal, device="cpu", seed=11))
    cfg = WSOPMPCConfig(
        pause_on_gate=True, settle_s=0, discard_frames=0, init_steps=2, refine_steps=1,
        auto_tune_exposure=False, online_model_refine=False, save_frames=True, save_dir=str(tmp_path),
    )
    assert cfg.max_rounds_per_target == cfg.max_iterations == 0
    pauses = []
    measurements = iter(
        [(0.99, 0.36), (0.74, 0.10)] * ((first_pass - 1) // 2)
        + [(0.75, 0.35), (0.79, 0.19), (0.81, 0.21), (0.80, 0.20)]
    )

    def observe(ev: DynamicShapingEvent) -> None:
        if ev.state == "paused":
            pauses.append(ev.round_index)
            if len(pauses) == 1:
                session.resume(pearson_gate=0.8, cv_gate=0.2)
            else:
                session.stop()

    session = WSOPMPCSession(cal, bench, cfg, TargetSpec(shape="square", half_w_px=75, half_h_px=75),
                             device="cpu", on_event=observe)
    evaluate = session.shaper.evaluate_roi_gpu

    def measure(*args, **kwargs):
        metrics, excess, preview = evaluate(*args, **kwargs)
        p, cv = next(measurements)
        return replace(metrics, target_pearson_roi=p, core_cv_bgsub=cv, ee_window=0.1,
                       roi_snr=1.0, saturated_px=0), excess, preview

    monkeypatch.setattr(session.shaper, "evaluate_roi_gpu", measure)
    summary = session.run()
    assert summary["state"] == "stopped", summary.get("error")
    assert pauses == [first_pass, first_pass + 3]
    assert bench.released.is_set() and bench.reacquired.is_set() and bench.close_keep == [True]
    log = next(tmp_path.rglob("ws_opmpc_rounds.jsonl"))
    rows = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
    assert len(rows) == first_pass + 3
    assert rows[first_pass - 1]["extra"]["target_cv_gate"] == 0.35
    assert rows[first_pass]["extra"] == {"target_pearson_gate": 0.8, "target_cv_gate": 0.2}
