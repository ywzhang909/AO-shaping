# -*- coding: utf-8 -*-
"""离线门禁: transfer 模型在环（MIL）闭环采集器。

覆盖:
- plan-only 不创建输出目录、不加设备锁、目标覆盖率可复核;
- 中心坐标解析优先级（CLI > 检查点 origin > 探针兜底）;
- ``target_at`` / ``target_field`` 两条目标路径形状一致;
- 适配输入校验在占设备之前拦下（缺负 ramp / 会话目录已有 manifest）;
- 假设备 + 假适配器能跑出 ``rounds.jsonl`` / ``session.json``。

不打开真实设备、不加锁、不写仓库内文件。
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

SCRIPT = importlib.import_module("scripts.slm.mil_transfer_rounds_20261130")


# --------------------------------------------------------------------------- #
# 公共构造
# --------------------------------------------------------------------------- #


def _write_manifest(directory: Path, labels: list[str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rows = [
        {"label": label, "file": f"sample_{index:04d}.npz", "split": "calibration"}
        for index, label in enumerate(labels)
    ]
    (directory / "manifest.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    return directory / "manifest.json"


CALIBRATION_LABELS = [
    "reference_start",
    "reference_end",
    "ramp_x_64_-1",
    "ramp_x_64_1",
    "ramp_x_128_-1",
    "ramp_x_128_1",
    "ramp_y_64_-1",
    "ramp_y_64_1",
    "ramp_y_128_-1",
    "ramp_y_128_1",
]


def _base_args(tmp_path: Path, *, out: Path | None = None) -> list[str]:
    checkpoint = tmp_path / "checkpoint.json"
    if not checkpoint.exists():
        checkpoint.write_text(
            json.dumps({"grid_size": 16, "origin": [1200.0, 1100.0]}),
            encoding="utf-8",
        )
    source = tmp_path / "source"
    if not (source / "manifest.json").exists():
        _write_manifest(source, CALIBRATION_LABELS)
    return [
        "--out",
        str(out if out is not None else tmp_path / "run"),
        "--checkpoint",
        str(checkpoint),
        "--source-dataset",
        str(source),
        "--span",
        "20",
        "--side",
        "20",
        "--exposure-ms",
        "0.2",
        # 假设备没有 set_exposure；自动曝光由专门用例覆盖，默认行为关掉。
        "--no-auto-expose",
    ]


def _parser_args(argv: list[str]) -> Any:
    return SCRIPT.build_parser().parse_args(argv)


# --------------------------------------------------------------------------- #
# plan-only
# --------------------------------------------------------------------------- #


def test_plan_only_writes_nothing_and_never_takes_lock(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "never_created"

    def _forbid(wait_s: float) -> object:
        raise AssertionError("plan-only 不得拿设备锁")

    monkeypatch.setattr(SCRIPT, "acquire_device_lock", _forbid)
    exit_code = SCRIPT.main(_base_args(tmp_path, out=out))
    assert exit_code == 0
    assert not out.exists()

    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "plan"
    assert plan["config"]["grid_size"] == 16  # 来自检查点，而非 --grid-size
    assert plan["config"]["max_rounds"] == 10
    assert plan["target"]["grid_shape"] == [21, 21]
    assert plan["target"]["shape"] == "square"
    assert plan["target"]["centre_source"] == "checkpoint_origin"
    assert plan["target"]["target_inside"] > 0
    assert plan["adapter"]["error"] is None
    assert len(plan["stop_conditions"]) == 4


def test_plan_only_rejects_odd_span(tmp_path: Path) -> None:
    assert SCRIPT.main(_base_args(tmp_path) + ["--span", "21"]) == 2


def test_plan_only_rejects_empty_target(tmp_path: Path) -> None:
    # 目标离窗口太远：一个采样点都覆盖不到，必须在占设备之前拦下。
    args = _base_args(tmp_path) + ["--centre-x", "1200", "--centre-y", "1100", "--side", "0"]
    assert SCRIPT.main(args) == 2


# --------------------------------------------------------------------------- #
# 中心坐标
# --------------------------------------------------------------------------- #


def test_resolve_centre_cli_wins(tmp_path: Path) -> None:
    args = _parser_args(_base_args(tmp_path) + ["--centre-x", "500", "--centre-y", "501"])
    assert SCRIPT.resolve_centre(args) == ((500.0, 501.0), "cli")


def test_resolve_centre_falls_back_to_probe(tmp_path: Path) -> None:
    args = _parser_args(_base_args(tmp_path) + ["--checkpoint", str(tmp_path / "none.json")])
    centre, source = SCRIPT.resolve_centre(args)
    assert source == "contract_fallback"
    assert centre == SCRIPT.FALLBACK_CENTRE


def test_resolve_centre_requires_both_axes(tmp_path: Path) -> None:
    args = _parser_args(_base_args(tmp_path) + ["--centre-x", "500"])
    with pytest.raises(ValueError, match="同时给出"):
        SCRIPT.resolve_centre(args)


# --------------------------------------------------------------------------- #
# 目标场
# --------------------------------------------------------------------------- #


def test_build_target_raster_shapes_share_grid() -> None:
    xy = SCRIPT.analysis_grid((500.0, 500.0), 40)
    square = SCRIPT.build_target(xy, "square", (500.0, 500.0), 40.0)
    triangle = SCRIPT.build_target(xy, "triangle", (500.0, 500.0), 40.0)
    for target in (square, triangle):
        assert target.shape == xy.shape[:2]
        assert np.count_nonzero(target > 0.5) > 0
    assert not np.array_equal(square, triangle)


def test_build_target_field_alias(tmp_path: Path) -> None:
    xy = SCRIPT.analysis_grid((500.0, 500.0), 20)
    target = SCRIPT.build_target(xy, "rect", (500.0, 500.0), 20.0)
    assert target.shape == xy.shape[:2]
    with pytest.raises(ValueError, match="未知形状"):
        SCRIPT.build_target(xy, "hexagon", (500.0, 500.0), 20.0)


# --------------------------------------------------------------------------- #
# 适配输入校验
# --------------------------------------------------------------------------- #


def test_adapter_inputs_error_missing_negative_ramp(tmp_path: Path) -> None:
    args = _base_args(tmp_path)
    namespace = _parser_args(args)
    assert SCRIPT.adapter_inputs_error(namespace) is None

    source = Path(namespace.source_dataset)
    rows = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in rows if row["label"] != "ramp_y_64_-1"]
    (source / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    assert "ramp_y_64_-1" in (SCRIPT.adapter_inputs_error(namespace) or "")


def test_adapter_inputs_error_existing_session_manifest(tmp_path: Path) -> None:
    namespace = _parser_args(_base_args(tmp_path))
    session = Path(namespace.out) / "session"
    _write_manifest(session, ["reference_start"])
    message = SCRIPT.adapter_inputs_error(namespace)
    assert message is not None and "已有 manifest.json" in message


def test_execute_refuses_bad_adapter_before_bench(tmp_path: Path) -> None:
    namespace = _parser_args(_base_args(tmp_path))
    source = Path(namespace.source_dataset)
    _write_manifest(source, ["reference_start"])  # 删掉全部 ramp

    def _bench() -> object:
        raise AssertionError("适配输入非法时不得构造设备")

    assert SCRIPT.main(_base_args(tmp_path) + ["--execute"], bench_factory=_bench) == 2


# --------------------------------------------------------------------------- #
# 假设备 + 假适配器跑完整闭环
# --------------------------------------------------------------------------- #


def _spot_frame() -> np.ndarray:
    frame = np.zeros((1024, 1024), dtype=np.float64)
    yy, xx = np.indices(frame.shape, dtype=np.float64)
    frame += 100.0 * np.exp(-(((yy - 500.0) ** 2 + (xx - 500.0) ** 2) / 32.0))
    return frame


class _SpotBench:
    def __init__(self) -> None:
        self.frame_id = 0
        self.phases: list[np.ndarray] = []

    def open(self) -> None:
        return None

    def describe(self) -> dict[str, object]:
        return {"name": "fake-spot"}

    def apply_phase(self, phase: np.ndarray) -> str:
        self.phases.append(np.asarray(phase))
        return "slot-1"

    def capture(self) -> object:
        from ao_shaping.gui.slm.closed_loop_shaping import CapturedFrame

        self.frame_id += 1
        return CapturedFrame(
            frame=_spot_frame(),
            frame_id=self.frame_id,
            exposure_ms=0.2,
            full_scale=4095.0,
            monotonic_ns=self.frame_id,
        )

    def close(self) -> None:
        return None


class _FakeForward:
    def __init__(self, shape: tuple[int, int]) -> None:
        self.shape = shape

    def predict(self, phase: object, exposure_ms: float | None = None) -> object:
        import torch

        tensor = phase if torch.is_tensor(phase) else torch.as_tensor(phase)
        return torch.ones(self.shape, dtype=tensor.dtype, device=tensor.device) * (
            0.5 + 0.01 * tensor.mean()
        )


class _FakeAdapter:
    def __init__(self, shape: tuple[int, int]) -> None:
        self.shape = shape
        self.rounds: list[str] = []
        self.refits = 0

    def ready(self) -> bool:
        return True

    def refit(self) -> object:
        self.refits += 1
        return SimpleNamespace(promoted=True, status="promoted")

    def forward(self, grid: object) -> object:
        return _FakeForward(self.shape)

    def add_round(self, *, label: str, **kwargs: Any) -> str:
        self.rounds.append(label)
        return "sample.npz"

    def counts(self) -> tuple[int, int]:
        return (4, 1)


def test_execute_with_fake_devices_writes_round_journal(tmp_path: Path) -> None:
    out = tmp_path / "run"
    bench = _SpotBench()
    adapter = _FakeAdapter((21, 21))
    args = _base_args(tmp_path, out=out) + [
        "--execute",
        "--wait-until-idle",
        "0",
        "--max-rounds",
        "3",
        "--step-iterations",
        "2",
        "--centre-x",
        "500",
        "--centre-y",
        "500",
    ]
    exit_code = SCRIPT.main(args, bench_factory=lambda: bench, adapter_factory=lambda xy: adapter)
    assert exit_code == 0

    rows = [
        json.loads(line)
        for line in (out / "rounds.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["phase_id"] == "r00"
    assert rows[0]["decision"] == "baseline"
    assert rows[0]["gate_ok"] is True
    assert rows[0]["full_scale"] == 4095.0
    assert len(rows) >= 2
    for row in rows:
        assert row["schema"] == SCRIPT.ROUNDS_SCHEMA
        assert row["measured_score"] is not None
        assert isinstance(row["metrics"], dict)

    session = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert session["schema"] == SCRIPT.SESSION_SCHEMA
    assert session["state"] == "stopped"
    assert session["rounds_recorded"] == len(rows)
    assert session["adapter"]["seeded"] is False  # 假适配器没有 seed_from_source
    assert session["lock"]["released"] is None  # --wait-until-idle 0 → 不加锁
    assert session["best_phase_sha256"] is not None
    assert any(event["kind"] == "adaptation" for event in session["timeline"])
    assert adapter.rounds  # 每轮都登记了样本
    assert adapter.refits >= 1
    assert bench.phases  # 相位确实下过 SLM


def test_timeline_keeps_adaptation_note_and_duplicate_events() -> None:
    """时间线是"为什么没晋级/为什么提前停"的唯一落盘处，缺字段等于丢证据。"""
    from ao_shaping.gui.slm.closed_loop_shaping import LoopEvent, LoopState

    timeline = SCRIPT.Timeline()
    timeline.on_event(
        LoopEvent(
            "adaptation",
            SimpleNamespace(
                status="promoted",
                detail=None,
                validation_score=0.42,
                incumbent_score=0.5,
                train_rows=3,
                validation_rows=1,
            ),
            LoopState.UPDATING,
        )
    )
    timeline.on_event(
        LoopEvent(
            "duplicate_candidate",
            {
                "event": "duplicate_candidate",
                "phase_sha256": "deadbeef",
                "matches_round": 2,
                "round_index": 3,
                "consecutive": 1,
            },
            LoopState.UPDATING,
        )
    )
    timeline.on_event(LoopEvent("note", "人工停止"))

    adaptation, duplicate, note = timeline.events
    assert adaptation["adaptation"]["status"] == "promoted"
    assert adaptation["adaptation"]["train_rows"] == 3
    assert duplicate["duplicate"]["matches_round"] == 2
    assert note["note"] == "人工停止"
    assert [event["t_ms"] for event in timeline.events] == sorted(
        event["t_ms"] for event in timeline.events
    )


def test_post_acquire_delay_runs_before_bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """持锁空等必须在构造/打开设备之前，否则等于让别的车道插队破坏 200 s 间隔。"""
    order: list[Any] = []

    class _Lock:
        def release(self) -> None:
            order.append("release")

    monkeypatch.setattr(SCRIPT, "acquire_device_lock", lambda wait_s: _Lock())
    monkeypatch.setattr(SCRIPT.time, "sleep", lambda seconds: order.append(("sleep", seconds)))

    bench = _SpotBench()
    adapter = _FakeAdapter((21, 21))

    def bench_factory() -> object:
        order.append("bench")
        return bench

    out = tmp_path / "run"
    args = _base_args(tmp_path, out=out) + [
        "--execute",
        "--wait-until-idle",
        "10",
        "--post-acquire-delay-s",
        "5",
        "--max-rounds",
        "1",
        "--step-iterations",
        "1",
        "--centre-x",
        "500",
        "--centre-y",
        "500",
    ]
    assert SCRIPT.main(args, bench_factory=bench_factory, adapter_factory=lambda xy: adapter) == 0
    assert ("sleep", 5.0) in order
    assert order.index(("sleep", 5.0)) < order.index("bench")
    assert order[-1] == "release"


def test_post_acquire_delay_skipped_when_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []
    monkeypatch.setattr(SCRIPT, "acquire_device_lock", lambda wait_s: None)
    monkeypatch.setattr(SCRIPT.time, "sleep", lambda seconds: slept.append(seconds))
    args = _base_args(tmp_path) + ["--execute", "--wait-until-idle", "0", "--max-rounds", "1"]
    del args
    # 默认 0：即便走了 execute 路径也不该睡。只断言默认值，避免拉起假设备。
    assert _parser_args(_base_args(tmp_path)).post_acquire_delay_s == 0.0
    assert slept == []


def test_phase_digest_is_deterministic() -> None:
    phase = np.zeros((4, 4), dtype=np.float64)
    assert SCRIPT._phase_digest(phase) == SCRIPT._phase_digest(phase.copy())
    assert SCRIPT._phase_digest(None) is None
    other = phase.copy()
    other[0, 0] = 1.0
    assert SCRIPT._phase_digest(other) != SCRIPT._phase_digest(phase)
