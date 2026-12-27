"""离轴限时反馈路径及只读计划校验。"""

import json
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
from ao_shaping.utils.image.offaxis_roi import TargetSpec, build_mask_target_masks
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration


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
    geometry = dict(device="cpu", ctrl_grid=64, fft_size=128, eval_size=(64, 64))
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
