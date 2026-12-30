"""离轴限时反馈路径及只读计划校验。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.tools.slm.ws_opmpc import fast_benchmark
from ao_shaping.tools.slm.ws_opmpc.bench import SimulatedWSOPMPCBench
from ao_shaping.tools.slm.ws_opmpc.fast_loop import check_target, run_target
from ao_shaping.tools.slm.ws_opmpc.fast_loop import PhaseSolutionCache, _retarget_cached_context
from ao_shaping.utils.image.offaxis_roi import (
    TARGET_CHANGE_GEOMETRY,
    TARGET_CHANGE_IDENTICAL,
    TARGET_CHANGE_SIZE,
    TARGET_CHANGE_TRANSLATION,
    TargetSpec,
    build_mask_target_masks,
)
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration


_TEST_DEVICE = os.environ.get("AO_SHAPING_TEST_DEVICE", "cpu")


@pytest.fixture
def cal() -> Stage1Calibration:
    return Stage1Calibration.default_simulated()


def test_custom_masks(cal: Stage1Calibration) -> None:
    targets = fast_benchmark.cases(cal, None)
    for name in ("concave", "hole", "separate", "unseen", "diagonal", "nested"):
        mask = targets[name]
        target, core = build_mask_target_masks(mask)
        assert target.dtype == np.float32 and target.sum() == pytest.approx(1)
        assert core.any() and not core[~mask].any()
    assert not targets["hole"][256, 256]
    with pytest.raises(ValueError):
        check_target(np.ones((512, 512)), cal)
    with pytest.raises(ValueError):
        check_target(np.ones((512, 511)), cal)


@pytest.mark.parametrize(
    "bad", [np.zeros((5, 5)), np.ones(5), np.array([[np.nan]]), np.array([[-1, 1]])]
)
def test_invalid_masks(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        build_mask_target_masks(bad)


def test_dry_run(
    cal: Stage1Calibration, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("干跑禁止打开台架或启动基准")

    monkeypatch.setattr(fast_benchmark, "benchmark", forbidden)
    mask = tmp_path / "input.npy"
    np.save(mask, fast_benchmark.cases(cal, None)["unseen"])
    cli = CliRunner()
    result = cli.invoke(fast_benchmark.main, ["plan", "--dry-run", "--mask", str(mask)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["hardware"] is False
    import subprocess
    import sys

    from ao_shaping.tools.slm.ws_opmpc import fast_hardware

    command = [sys.executable, "-I", "-S", "-X", "utf8", fast_hardware.__file__]
    denied = subprocess.run(command, capture_output=True, encoding="utf8", timeout=10)
    assert denied.returncode == 1 and not json.loads(denied.stdout)["authorized"]
    dry = subprocess.run(
        [*command, "--dry-run"],
        capture_output=True,
        encoding="utf8",
        timeout=10,
        check=True,
    )
    budget = json.loads(dry.stdout)
    assert not budget["hardware"] and budget["passed"] == 0
    assert (
        budget["conservative_pair_budget_ms"] > budget["serial_pair_estimate_ms"] > 1000
    )
    np.save(mask, np.zeros((512, 512)))
    assert (
        cli.invoke(
            fast_benchmark.main, ["plan", "--dry-run", "--mask", str(mask)]
        ).exit_code
        == 1
    )


def test_feedback_and_timeout(
    cal: Stage1Calibration, monkeypatch: pytest.MonkeyPatch
) -> None:
    geometry = dict(device=_TEST_DEVICE, ctrl_grid=64, fft_size=128, eval_size=(64, 64))
    shaper = OffAxisPhysicalShaper(cal, **geometry)
    bench = SimulatedWSOPMPCBench(cal, **geometry)
    mask = fast_benchmark.cases(cal, None)["hole"]
    ctx = shaper.prepare_mask_context(mask)
    assert ctx.spec is None and ctx.target_t.shape == mask.shape
    phase = shaper.mask_quadratic_init(ctx.target_np)
    assert torch.isfinite(phase).all() and torch.equal(
        phase, shaper.mask_quadratic_init(ctx.target_np)
    )
    pushes = []
    updates = []
    grab = bench.push_and_grab
    update = shaper.update_effective_target_citl_gpu

    def capture(gray: np.ndarray, **kwargs: object) -> np.ndarray:
        pushes.append(gray.copy())
        return grab(gray, **kwargs)

    def feedback(*args: object, **kwargs: object) -> torch.Tensor:
        updates.append(args[2])
        return update(*args, **kwargs)

    monkeypatch.setattr(bench, "push_and_grab", capture)
    monkeypatch.setattr(shaper, "update_effective_target_citl_gpu", feedback)
    bench.open()
    try:
        late = run_target(shaper, bench, TargetSpec(shape="circle"), deadline_s=1e-6)
        assert late.status == "failed_timeout" and not pushes
        result = run_target(shaper, bench, mask, deadline_s=30)
        assert len(pushes) == len(result.frames) >= 2
        assert len(updates) == len(pushes) - 1 and not np.array_equal(*pushes[:2])
        _, excess, _ = shaper.evaluate_roi_gpu(
            result.frames[0], ctx, need_preview=False
        )
        torch.testing.assert_close(updates[0], excess)
    finally:
        bench.close()


@pytest.fixture
def rig(cal: Stage1Calibration, monkeypatch: pytest.MonkeyPatch):
    from ao_shaping.tools.slm.ws_opmpc import fast_loop

    geometry = dict(device="cpu", ctrl_grid=64, fft_size=128, eval_size=(64, 64))
    shaper = OffAxisPhysicalShaper(cal, **geometry)
    bench = SimulatedWSOPMPCBench(cal, **geometry)
    config = fast_loop.WSOPMPCConfig(
        max_rounds_per_target=2, init_steps=2, refine_steps=2
    )
    monkeypatch.setattr(fast_loop, "WSOPMPCConfig", lambda **kwargs: config)
    bench.open()
    try:
        yield shaper, bench, TargetSpec(shape="circle")
    finally:
        bench.close()


def test_stale_frame_and_failed_capture(rig, monkeypatch: pytest.MonkeyPatch) -> None:
    shaper, bench, target = rig
    original = bench.push_and_grab
    released = []
    monkeypatch.setattr(bench, "release_camera", lambda: released.append(True))

    def stale(*args, **kwargs):
        previous = bench._last_frame
        original(*args, **kwargs)
        return previous

    monkeypatch.setattr(bench, "push_and_grab", stale)
    result = run_target(*rig, deadline_s=10)
    assert result.status == "failed_stale_frame" and not result.rounds[0]["gate"]

    def broken(*args, **kwargs):
        raise OSError("模拟采集失败")

    monkeypatch.setattr(bench, "push_and_grab", broken)
    result = run_target(*rig, deadline_s=10)
    assert (
        result.status == "failed_capture" and "模拟采集失败" in result.evidence["error"]
    )
    assert len(released) == 2

    def failed_release() -> None:
        raise RuntimeError("模拟释放失败")

    monkeypatch.setattr(bench, "release_camera", failed_release)
    result = run_target(*rig, deadline_s=10)
    assert (
        result.status == "failed_capture" and "模拟采集失败" in result.evidence["error"]
    )
    assert "模拟释放失败" in result.rounds[0]["release"]["error"]
    monkeypatch.setattr(bench, "push_and_grab", original)
    result = run_target(*rig, deadline_s=10)
    assert result.status == "failed_release"


def test_unrecognized_target_and_forbidden_bench() -> None:
    with pytest.raises(ValueError, match="不支持"):
        TargetSpec(shape="unsupported")
    with pytest.raises(PermissionError):
        run_target(None, object(), TargetSpec())


def test_capture_timeout_is_bounded(rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event
    from time import perf_counter

    shaper, bench, target = rig
    entered, unblock, released = Event(), Event(), Event()

    def blocked(*args, **kwargs):
        entered.set()
        unblock.wait(8)
        raise TimeoutError("模拟阻塞")

    monkeypatch.setattr(bench, "push_and_grab", blocked)
    monkeypatch.setattr(bench, "release_camera", released.set)
    started = perf_counter()
    try:
        result = run_target(*rig, deadline_s=1.5)
        assert entered.is_set() and result.status == "failed_timeout"
        assert result.evidence["worker_pending"] and perf_counter() - started < 3
        assert not result.frames and not result.rounds[0]["gate"]
        with pytest.raises(RuntimeError):
            run_target(*rig)
    finally:
        unblock.set()
        assert released.wait(2)


def test_refinement_is_lag0_for_both_strategies(
    cal: Stage1Calibration, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0：serial 与 overlap 的精校输入都是上一轮实测（lag-0），不许用陈旧模型求解。"""
    from ao_shaping.tools.slm.ws_opmpc import fast_loop

    geometry = dict(device="cpu", ctrl_grid=64, fft_size=128, eval_size=(64, 64))
    config = fast_loop.WSOPMPCConfig(
        max_rounds_per_target=3, init_steps=2, refine_steps=2
    )
    monkeypatch.setattr(fast_loop, "WSOPMPCConfig", lambda **kwargs: config)

    def one(refinement: str):
        shaper = OffAxisPhysicalShaper(cal, **geometry)
        bench = SimulatedWSOPMPCBench(cal, **geometry)
        bench.open()
        try:
            return run_target(
                shaper,
                bench,
                TargetSpec(shape="dual_spot"),
                refinement=refinement,
                deadline_s=30,
            )
        finally:
            bench.close()

    serial = one("serial")
    overlap = one("overlap")
    for result, semantics in (
        (serial, "lag0_serial"),
        (overlap, "lag0_adaptive_with_prefetch"),
    ):
        assert result.evidence["refinement_semantics"] == semantics
        assert len(result.rounds) >= 2, result.status
        for index, row in enumerate(result.rounds):
            if index == 0:
                assert row["refine_input_round"] is None
                continue
            assert row["refine_input_round"] == index - 1
            assert (
                row["refine_input_phase_sha256"]
                == result.rounds[index - 1]["phase_sha256"]
            ), "精校必须消费上一轮的相位，而不是更早的相位"
            assert row["model_version"] >= row["model_version_before_solve"]
    # 两策略只有"是否预取精校起点"的差别，求解所见的模型与相位序列必须一致。
    assert [r["phase_sha256"] for r in serial.rounds] == [
        r["phase_sha256"] for r in overlap.rounds
    ]


def test_convergence_resolution_and_headroom() -> None:
    """P1：收敛判据只由逐轮变化与余量决定，冻结绝对门阈值原样传入。"""
    from types import SimpleNamespace

    from ao_shaping.tools.slm.ws_opmpc import fast_loop

    def metrics(pearson: float, cv: float) -> SimpleNamespace:
        return SimpleNamespace(target_pearson_roi=pearson, core_cv_bgsub=cv)

    settled = fast_loop._convergence(
        metrics(0.95, 0.10), metrics(0.95, 0.10), gate=True, support_ok=True,
        pearson_gate=0.75, cv_gate=0.35,
    )
    assert settled["converged"] is True
    assert settled["improving"] is False and settled["headroom"] is False

    improving = fast_loop._convergence(
        metrics(0.95, 0.10), metrics(0.90, 0.30), gate=True, support_ok=True,
        pearson_gate=0.75, cv_gate=0.35,
    )
    assert improving["improving"] is True and improving["converged"] is False

    # 刚好跨门（Pearson 贴门、CV 仍高）时有余量，必须继续精校而不是收工。
    bare = fast_loop._convergence(
        metrics(0.76, 0.30), metrics(0.76, 0.30), gate=True, support_ok=True,
        pearson_gate=0.75, cv_gate=0.35,
    )
    assert bare["pearson_room"] is True and bare["cv_room"] is True
    assert bare["converged"] is False

    # 支持域/绝对门没过时，收敛不得把失败说成可以停。
    failed = fast_loop._convergence(
        metrics(0.95, 0.10), metrics(0.95, 0.10), gate=False, support_ok=True,
        pearson_gate=0.75, cv_gate=0.35,
    )
    assert failed["converged"] is False
    unsupported = fast_loop._convergence(
        metrics(0.95, 0.10), metrics(0.95, 0.10), gate=True, support_ok=False,
        pearson_gate=0.75, cv_gate=0.35,
    )
    assert unsupported["converged"] is False


@pytest.mark.parametrize("residual,first_cv", [(False, 0.20), (True, 0.20), (True, 0.26)])
def test_gate_hit_without_convergence_continues(
    cal: Stage1Calibration, monkeypatch: pytest.MonkeyPatch, residual: bool, first_cv: float
) -> None:
    """P1 集成：第 1 轮刚过门但仍在改善/有余量时必须继续精校复测，收敛后才停。"""
    from dataclasses import replace

    from ao_shaping.tools.slm.ws_opmpc import fast_loop

    geometry = dict(device="cpu", ctrl_grid=64, fft_size=128, eval_size=(64, 64))
    shaper = OffAxisPhysicalShaper(cal, **geometry)
    bench = SimulatedWSOPMPCBench(cal, **geometry)
    config = fast_loop.WSOPMPCConfig(
        max_rounds_per_target=4, init_steps=2, refine_steps=2
    )
    monkeypatch.setattr(fast_loop, "WSOPMPCConfig", lambda **kwargs: config)
    # 逐轮指标：index0 未过门外的其余轮全过门；index1 仍改善、index2 仍改善、
    # index3 与 index2 完全相同且余量耗尽 -> 只能在 index3 收工。
    sequence = {1: (0.90, 0.30), 2: (0.93, first_cv), 3: (0.93, 0.10), 4: (0.93, 0.10)}
    original = shaper.evaluate_roi_gpu

    def evaluate(*args, **kwargs):
        metrics, excess, preview = original(*args, **kwargs)
        pearson, cv = sequence.get(bench.push_count, (0.93, 0.10))
        return (
            replace(
                metrics,
                saturated_px=0,
                target_pearson_roi=pearson,
                core_cv_bgsub=cv,
                ee_window=0.8,
                roi_snr=20.0,
            ),
            excess,
            preview,
        )

    monkeypatch.setattr(shaper, "evaluate_roi_gpu", evaluate)
    bench.open()
    try:
        result = run_target(
            shaper, bench, TargetSpec(shape="circle"), deadline_s=30, residual_feedback=residual
        )
    finally:
        bench.close()
    # 末轮再好也不能覆盖第一次绝对过门时不足15%的增益。
    gain_ok = first_cv <= 0.30 * 0.85
    assert result.evidence["first_feedback_gain_ok"] is gain_ok
    assert result.status == ("failed_quality" if residual and not gain_ok else "passed"), result.evidence
    assert len(result.rounds) == 4, [r.get("stop_reason") for r in result.rounds]
    continued = result.evidence["continued_after_gate"]
    assert [item["index"] for item in continued] == [1, 2]
    assert continued[0]["improving"] is True
    assert result.rounds[-1]["stop_reason"] == "gate_and_converged"
    assert result.rounds[-1]["converged"] is True
    assert all(row["gate"] for row in result.rounds[1:])


def test_cancellable_capture_timeout_releases_worker(
    cal: Stage1Calibration, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺陷②：可取消仿真采集超时后必须给出"线程已收尾 + 已释放"的终态证据。

    与 test_capture_timeout_is_bounded 的不可取消场景相对：这里工作线程在超时后
    被协作式取消并 join，``worker_pending`` 必须为 False，台架不应被隔离，
    迟到帧不得进入判定。
    """
    from time import perf_counter

    from ao_shaping.tools.slm.ws_opmpc import fast_loop
    from ao_shaping.tools.slm.ws_opmpc.fast_loop import CancellableSimulatedBench

    geometry = dict(device="cpu", ctrl_grid=64, fft_size=128, eval_size=(64, 64))
    shaper = OffAxisPhysicalShaper(cal, **geometry)
    bench = CancellableSimulatedBench(cal, **geometry)
    config = fast_loop.WSOPMPCConfig(
        max_rounds_per_target=2, init_steps=2, refine_steps=2, settle_s=0.05
    )
    monkeypatch.setattr(fast_loop, "WSOPMPCConfig", lambda **kwargs: config)
    original_grab = bench.grab_after_settle
    hold = {"seconds": 2.0}  # 比排程更长的阻塞，但分片等待可被取消

    def slow_grab(t_disp, **kwargs):
        bench._wait_cancellable(hold["seconds"])
        return original_grab(t_disp, **kwargs)

    monkeypatch.setattr(bench, "grab_after_settle", slow_grab)
    bench.open()
    try:
        started = perf_counter()
        result = run_target(shaper, bench, TargetSpec(shape="circle"), deadline_s=0.6)
        elapsed = perf_counter() - started
        assert result.status == "failed_timeout"
        assert elapsed < 1.5, "取消后必须立即收尾，不能等满阻塞时长"
        evidence = result.evidence
        assert evidence["cancel_supported"] is True
        assert evidence["cancel_requested_s"] is not None
        assert evidence["cancel_joined"] is True
        assert evidence["cancel_terminal"] == "CaptureCancelled"
        assert evidence["worker_pending"] is False
        assert bench._capture_pending is False
        row = result.rounds[0]
        assert row["capture_cancelled"] is True
        assert row["release"]["ok"] is True
        assert row["gate"] is False
        assert "frame_sequence" not in row, "被取消的采集不得登记帧号"
        assert evidence["capture_pending"] is False
        assert not result.frames, "被取消的采集不得产生可判定帧"
        # 释放是真实的：同一台架无需隔离即可继续使用。
        hold["seconds"] = 0.0
        again = run_target(shaper, bench, TargetSpec(shape="circle"), deadline_s=20)
        assert again.status != "failed_timeout"
        assert again.evidence["worker_pending"] is False
    finally:
        bench.close()


@pytest.mark.parametrize("failure", ["degraded", "saturation", "late", "evaluation"])
def test_first_hit_is_not_feedback_success(
    rig, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from dataclasses import replace

    from ao_shaping.tools.slm.ws_opmpc import fast_loop

    shaper, bench, target = rig
    original = shaper.evaluate_roi_gpu
    clock = fast_loop.perf_counter
    offset = 0
    monkeypatch.setattr(fast_loop, "perf_counter", lambda: clock() + offset)

    def evaluate(*args, **kwargs):
        nonlocal offset
        metrics, excess, preview = original(*args, **kwargs)
        metrics = replace(
            metrics,
            saturated_px=0,
            target_pearson_roi=0.95,
            core_cv_bgsub=0.1,
            ee_window=0.8,
            roi_snr=20,
        )
        if bench.push_count == 2:
            if failure == "evaluation":
                raise RuntimeError("模拟评价失败")
            if failure in ("late", "saturation"):
                offset = 100
            if failure == "saturation":
                metrics = replace(metrics, saturated_px=1)
            if failure == "degraded":
                metrics = replace(metrics, core_cv_bgsub=0.8)
        return metrics, excess, preview

    monkeypatch.setattr(shaper, "evaluate_roi_gpu", evaluate)
    result = run_target(*rig, deadline_s=30)
    assert result.rounds[0]["gate"] and not result.rounds[1]["gate"]
    assert (
        result.status
        == {
            "degraded": "failed_quality",
            "saturation": "failed_saturation",
            "late": "failed_timeout",
            "evaluation": "failed_evaluation",
        }[failure]
    )
    assert (
        result.evidence["hardware_accepted"] is False
        and result.evidence["target_version"]
    )
    assert [row["frame_sequence"] for row in result.rounds] == [1, 2]
    assert all(row["phase_sha256"] == row["written_sha256"] for row in result.rounds)
    assert not result.evidence["worker_pending"]


@pytest.mark.parametrize("small", [False, True])
def test_residual_feedback_uses_configured_steps_and_lr(
    rig, monkeypatch: pytest.MonkeyPatch, small: bool
) -> None:
    from dataclasses import replace

    from ao_shaping.tools.slm.ws_opmpc import fast_loop

    shaper, bench, target = rig
    cfg = replace(
        fast_loop.WSOPMPCConfig(),
        residual_lr=0.04,
        residual_steps=4,
        small_core_residual_steps=7,
    )
    monkeypatch.setattr(fast_loop, "WSOPMPCConfig", lambda **kwargs: cfg)
    if small:
        y, x = np.ogrid[-256:256, -256:256]
        target = x**2 + y**2 <= 9**2
    calls = []
    solve = shaper.solve_feedback_residual

    def record(ctx, phase, excess, *, steps: int, lr: float) -> torch.Tensor:
        calls.append((steps, lr))
        return solve(ctx, phase, excess, steps=steps, lr=lr)

    monkeypatch.setattr(shaper, "solve_feedback_residual", record)
    result = run_target(shaper, bench, target, deadline_s=30, residual_feedback=True)
    assert calls == [(7 if small else cfg.residual_steps, cfg.residual_lr)]
    assert result.rounds[1]["solver"] == "measured_residual"


def test_hole_feedback_preserves_evaluation_inputs(rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from ao_shaping.algorithm.signal_processing import offaxis_physical_shaper

    shaper, _, _ = rig
    mask = fast_benchmark.cases(shaper.calibration, None)["hole"]
    ctx = shaper.prepare_mask_context(mask)
    phase = shaper.mask_quadratic_init(ctx.target_np)
    target = ctx.target_t.clone()
    measured = torch.ones_like(target)
    residuals = []
    monkeypatch.setattr(
        offaxis_physical_shaper,
        "wirtinger_adam_step_inplace",
        lambda **kwargs: residuals.append(kwargs["residual_target"].clone()),
    )
    for context in (replace(ctx, mask_geometry=None), ctx):
        shaper.solve_feedback_residual(context, phase, measured, steps=1, lr=0.05)
    # 公开椭圆孔中心相对 ROI 中心偏移 (+29, -16)，确认仅求解目标受抑制。
    assert residuals[1][30, 35] < residuals[0][30, 35]
    torch.testing.assert_close(ctx.target_t, target)
    torch.testing.assert_close(measured, torch.ones_like(target))


def test_residual_feedback_anchors_core_flux_to_prediction(rig) -> None:
    """残差反馈把实测与目标的核心通量对齐到当前预测，不追逐锐目标通量台阶。"""
    shaper, _, _ = rig
    mask = fast_benchmark.cases(shaper.calibration, None)["concave"]
    ctx = shaper.prepare_mask_context(mask)
    phase = shaper.mask_quadratic_init(ctx.target_np)
    core = ctx.core_128_f_t
    pred = shaper.forward_roi_128(phase)
    flux_before = float((pred * core).sum())
    assert flux_before > 0

    out = shaper.solve_feedback_residual(ctx, phase, pred, steps=12, lr=0.05)
    flux_after = float((shaper.forward_roi_128(out) * core).sum())
    assert flux_after / flux_before == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        (TargetSpec(shape="rect", half_w_px=60.0, half_h_px=50.0, offset_x_px=0.0, offset_y_px=0.0), TARGET_CHANGE_IDENTICAL),
        (TargetSpec(shape="rect", half_w_px=60.0, half_h_px=50.0, offset_x_px=8.0, offset_y_px=-6.0), TARGET_CHANGE_TRANSLATION),
        (TargetSpec(shape="rect", half_w_px=80.0, half_h_px=50.0, offset_x_px=0.0, offset_y_px=0.0), TARGET_CHANGE_SIZE),
        (TargetSpec(shape="circle", half_w_px=60.0, half_h_px=50.0, offset_x_px=0.0, offset_y_px=0.0), TARGET_CHANGE_GEOMETRY),
    ],
)
def test_target_change_classification_prioritizes_rectangle_reuse(second: TargetSpec, expected: str) -> None:
    first = TargetSpec(shape="rect", half_w_px=60.0, half_h_px=50.0, offset_x_px=0.0, offset_y_px=0.0)
    assert first.changes_from(second) == expected
    assert first.geometry_fingerprint == TargetSpec(
        shape="rect", half_w_px=60.0, half_h_px=50.0, offset_x_px=12.0, offset_y_px=-9.0
    ).geometry_fingerprint
    if expected in (TARGET_CHANGE_IDENTICAL, TARGET_CHANGE_TRANSLATION):
        assert first.geometry_fingerprint == second.geometry_fingerprint
    else:
        assert first.geometry_fingerprint != second.geometry_fingerprint


def test_cached_translation_context_matches_rebuilt_context(cal: Stage1Calibration) -> None:
    from ao_shaping.tools.slm.ws_opmpc.fast_loop import shift_target_np

    geometry = dict(device="cpu", ctrl_grid=64, fft_size=128, eval_size=(64, 64))
    shaper = OffAxisPhysicalShaper(cal, **geometry)
    first = TargetSpec(shape="rect", half_w_px=55.0, half_h_px=45.0, offset_x_px=-10.0, offset_y_px=8.0)
    moved = TargetSpec(shape="rect", half_w_px=55.0, half_h_px=45.0, offset_x_px=5.0, offset_y_px=-4.0)
    ctx = shaper.prepare_target_context(first, shaper.roi_h, shaper.roi_w)
    cache = PhaseSolutionCache(first, shaper.smooth_quadratic_init(first), ctx, ctx.target_t.clone(), None)
    retargeted = _retarget_cached_context(cache, moved, translate_dx_px=15.0, translate_dy_px=-12.0)
    expected_mask = shift_target_np(ctx.target_np, 15.0, -12.0)
    torch.testing.assert_close(retargeted.target_t, ctx.target_t.roll((-12, 15), (0, 1)))
    assert retargeted.target_version != ctx.target_version
    assert retargeted.support_evidence == ctx.support_evidence
    assert retargeted.target_np.shape == expected_mask.shape


def test_cached_rectangle_change_uses_zero_or_one_optimization(cal: Stage1Calibration, monkeypatch: pytest.MonkeyPatch) -> None:
    from ao_shaping.tools.slm.ws_opmpc import fast_loop

    geometry = dict(device=_TEST_DEVICE, ctrl_grid=32, fft_size=64, eval_size=(48, 48))
    shaper = OffAxisPhysicalShaper(cal, **geometry)
    bench = SimulatedWSOPMPCBench(cal, **geometry)
    cfg = fast_loop.WSOPMPCConfig(
        max_rounds_per_target=2,
        init_steps=4,
        refine_steps=2,
        settle_s=0.01,
        discard_frames=0,
    )
    monkeypatch.setattr(fast_loop, "WSOPMPCConfig", lambda **kwargs: cfg)
    recorded_steps: list[tuple[int, float]] = []
    original = shaper.optimize_phase

    def record(ctx, phase, *, steps: int, lr: float, **kwargs: object):
        recorded_steps.append((steps, lr))
        return original(ctx, phase, steps=steps, lr=lr, **kwargs)

    monkeypatch.setattr(shaper, "optimize_phase", record)
    bench.open()
    try:
        first = TargetSpec(shape="rect", half_w_px=55.0, half_h_px=55.0, offset_x_px=0.0, offset_y_px=0.0)
        cold = run_target(shaper, bench, first, deadline_s=30)
        assert cold.evidence["target_change"] is None
        assert recorded_steps[0][0] == cfg.init_steps
        cache = PhaseSolutionCache(
            first, shaper.smooth_quadratic_init(first),
            shaper.prepare_target_context(first, shaper.roi_h, shaper.roi_w),
            shaper.prepare_target_context(first, shaper.roi_h, shaper.roi_w).target_t.clone(),
            None,
        )
        repeated = run_target(shaper, bench, first, deadline_s=30, cache=cache)
        assert repeated.evidence["target_change"] == TARGET_CHANGE_IDENTICAL
        assert repeated.rounds[0]["solver_steps"] == 0
        moved = TargetSpec(shape="rect", half_w_px=55.0, half_h_px=55.0, offset_x_px=10.0, offset_y_px=8.0)
        translated = run_target(shaper, bench, moved, deadline_s=30, cache=cache)
        assert translated.evidence["target_change"] == TARGET_CHANGE_TRANSLATION
        assert translated.rounds[0]["solver_steps"] == 0
        resized = TargetSpec(shape="rect", half_w_px=80.0, half_h_px=50.0, offset_x_px=10.0, offset_y_px=8.0)
        changed_size = run_target(shaper, bench, resized, deadline_s=30, cache=cache)
        assert changed_size.evidence["target_change"] == TARGET_CHANGE_SIZE
        assert changed_size.rounds[0]["solver_steps"] == cfg.refine_steps
        assert changed_size.first_frame_ms is not None
        assert changed_size.writes == len(changed_size.rounds)
        assert changed_size.feedbacks == len(changed_size.rounds)
    finally:
        bench.close()
