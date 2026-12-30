"""离轴动态闭环提速回归：上下文克隆隔离、会话图预捕获门控与重对准失效。"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import numpy as np
import pytest
import torch

from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import (
    prepare_target_context_from_masks,
)
from ao_shaping.tools.slm.ws_opmpc.bench import SimulatedWSOPMPCBench
from ao_shaping.tools.slm.ws_opmpc.session import WSOPMPCConfig, WSOPMPCSession
from ao_shaping.utils.image.offaxis_roi import TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

_TARGET = TargetSpec(shape="square", half_w_px=60.0, half_h_px=60.0)


def test_target_context_clone_isolates_cached_buffers() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:12, 4:12] = True
    ctx = prepare_target_context_from_masks(
        mask.astype(np.float32), mask, device=torch.device("cpu"), eval_h=8, eval_w=8,
        spec=_TARGET, support_evidence={"reasons": []},
    )
    cached = ctx.clone()
    for field in fields(ctx):
        original = getattr(ctx, field.name)
        copied = getattr(cached, field.name)
        if isinstance(original, np.ndarray):
            np.testing.assert_array_equal(copied, original)
            assert not np.shares_memory(copied, original), field.name
            copied.fill(0)
        elif isinstance(original, torch.Tensor):
            assert torch.equal(copied, original), field.name
            assert copied.data_ptr() != original.data_ptr(), field.name
            copied.zero_()
        else:
            assert copied == original, field.name
    assert cached.support_evidence is not None
    cached.support_evidence["reasons"].append("changed")
    assert ctx.support_evidence == {"reasons": []}
    assert ctx.target_np.sum() == ctx.target_t.sum().item() == 64


@pytest.mark.parametrize(
    ("refine", "graphs", "simulate_cuda", "expected"),
    [(True, True, True, True), (False, True, True, False),
     (True, False, True, False), (True, True, False, False)],
)
def test_graph_preparation_across_realign(
    monkeypatch: pytest.MonkeyPatch, refine: bool, graphs: bool, simulate_cuda: bool, expected: bool,
) -> None:
    cal = Stage1Calibration.default_simulated()
    bench = SimulatedWSOPMPCBench(cal, device="cpu", ctrl_grid=128, fft_size=256)
    cfg = WSOPMPCConfig(
        ctrl_grid=128, fft_size=256, use_cuda_graph=graphs, online_model_refine=refine,
        max_rounds_per_target=2, pause_on_gate=False, target_pearson_gate=1.0,
    )
    events: list[str] = []

    def on_event(ev: Any) -> None:
        if ev.kind == "target_switched":
            events.append("first_frame")
            if events.count("first_frame") == 1:
                session.request_realign()
        elif ev.kind == "round":
            session.stop()

    session = WSOPMPCSession(cal, bench, cfg, _TARGET, on_event=on_event, device="cpu")
    shaper = session.shaper
    # 只模拟能力开关，张量、对准、采样网格重建与反馈仍在 CPU 上执行。
    if simulate_cuda:
        monkeypatch.setattr(shaper, "use_cuda_graph", cfg.use_cuda_graph)

    def prepare(steps: int) -> None:
        assert steps == cfg.refine_steps
        assert not shaper._cuda_graphs
        assert getattr(shaper, "_refine_graph", None) is None
        events.append("prepare")
        shaper._cuda_graphs[(steps, True)] = object()
        if hasattr(shaper, "_refine_graph"):
            shaper._refine_graph = object()

    def refine_model(*args: Any) -> tuple[bool, float]:
        events.append("refine")
        return False, 0.0

    monkeypatch.setattr(shaper, "prepare_feedback_graphs", prepare, raising=False)
    monkeypatch.setattr(shaper, "refine_bench_model_online", refine_model)
    summary = session.run()
    assert summary["state"] == "stopped", summary
    cycle = ["prepare", "first_frame"] if expected else ["first_frame"]
    assert events == cycle * 2 + (["refine"] if refine else [])
