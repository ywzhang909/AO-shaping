"""fast_benchmark 检查点 P1-4..P1-8 的离线 CPU 定向测试。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from ao_shaping.tools.slm.ws_opmpc import fast_benchmark
from ao_shaping.tools.slm.ws_opmpc.fast_geometry import (
    validate_calibration,
    validate_geometry,
)
from ao_shaping.tools.slm.ws_opmpc.fast_loop import LoopResult
from ao_shaping.utils.image.offaxis_roi import TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration


@pytest.fixture
def cal() -> Stage1Calibration:
    return Stage1Calibration.default_simulated()


class _FakeBench:
    def __init__(
        self,
        calibration: Stage1Calibration,
        *,
        seed: int = 0,
        device: str = "cpu",
        eval_size: tuple[int, int] = (128, 128),
        ctrl_grid: int = 256,
        fft_size: int = 512,
    ) -> None:
        self._cal = calibration
        self.seed = int(seed)
        self.device = device
        self.roi_size = calibration.roi_size
        self.eval_size = tuple(int(v) for v in eval_size)
        self.ctrl_grid = int(ctrl_grid)
        self.fft_size = int(fft_size)
        self.patch_slm_px = 992
        self.psf_sigma_px = 1.5
        self.exposure_ms = 3.2
        self.opened = 0
        self.closed = 0
        self._opened = False

    def open(self) -> None:
        self.opened += 1
        self._opened = True

    def close(self, keep_phase: bool = False) -> None:
        self.closed += 1
        self._opened = False


class _FakeShaper:
    def __init__(self, calibration: Stage1Calibration, **geometry: Any) -> None:
        self.calibration = calibration
        self.device = torch.device("cpu")
        self.geometry = dict(geometry)
        self.resets = 0

    def reset_online_bench_model(self) -> None:
        self.resets += 1


def _result(
    *,
    status: str = "passed",
    gate: bool = True,
    elapsed_ms: float = 500.0,
    linked: bool = True,
    worker_pending: bool = False,
    deadline_exceeded: bool = False,
    error: str | None = None,
    pearson: float = 0.9,
    cv: float = 0.2,
    release_ok: bool = True,
) -> LoopResult:
    result = LoopResult(status=status)
    result.total_ms = float(elapsed_ms) + 10.0
    result.context_ms = 1.0
    result.init_ms = 2.0
    evidence: dict[str, Any] = {
        "target_version": "sha256:fake-target",
        "started_s": 100.0,
        "finished_s": 100.5,
        "worker_pending": worker_pending,
        "deadline_exceeded": deadline_exceeded,
    }
    if error is not None:
        evidence["error"] = error
    result.evidence = evidence
    row: dict[str, Any] = {
        "index": 0,
        "gate": gate,
        "elapsed_ms": float(elapsed_ms),
        "linked": linked,
        "metrics": {
            "target_pearson_roi": pearson,
            "core_cv_bgsub": cv,
            "ee_window": 0.9,
            "roi_snr": 800.0,
            "saturated_px": 0,
        },
        "release": {"ok": release_ok},
    }
    result.rounds = [row]
    result.frames = [np.zeros((4, 4), dtype=np.uint16)]
    result.panels = [np.zeros((4, 4), dtype=np.uint8)]
    return result


class _Runtime:
    def __init__(self) -> None:
        self.benches: list[_FakeBench] = []
        self.calls: list[dict[str, Any]] = []
        self.behavior: Any = None

    def factory(
        self, calibration: Stage1Calibration, *, seed: int = 0, **geometry: Any
    ) -> _FakeBench:
        bench = _FakeBench(calibration, seed=seed, **geometry)
        self.benches.append(bench)
        return bench

    def run_target(
        self,
        shaper: Any,
        bench: _FakeBench,
        target: Any,
        **kwargs: Any,
    ) -> LoopResult:
        index = len(self.calls)
        self.calls.append(
            dict(shaper=shaper, bench=bench, target=target, kwargs=kwargs)
        )
        if self.behavior is not None:
            return self.behavior(index, kwargs, bench)
        return _result()


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> _Runtime:
    runtime = _Runtime()
    monkeypatch.setattr(fast_benchmark, "OffAxisPhysicalShaper", _FakeShaper)
    monkeypatch.setattr(fast_benchmark, "CancellableSimulatedBench", runtime.factory)
    monkeypatch.setattr(fast_benchmark, "run_target", runtime.run_target)
    return runtime


def test_geometry_validation(cal: Stage1Calibration) -> None:
    evidence = validate_calibration(cal)
    assert evidence["roi_size"] == list(cal.roi_size)
    assert evidence["jacobian_rank"] == 2
    bench = _FakeBench(cal)
    geom = validate_geometry(cal, bench)
    assert geom["bench"]["eval_size"] == [128, 128]
    assert geom["bench"]["ctrl_grid"] == 256

    bad_cals = [
        replace(cal, roi_size=(3000, 512)),
        replace(cal, jacobian_2x2=((1.0, 0.0), (0.0, 0.0))),
        replace(cal, zero_xy_ccd=cal.roi_center),
        replace(cal, working_gate_radius_px=1200.0),
        replace(cal, carrier_fx_cyc_per_px=0.1),
        replace(cal, carrier_period_px=0),
    ]
    for bad in bad_cals:
        with pytest.raises(ValueError):
            validate_calibration(bad)

    bad_bench = _FakeBench(cal)
    bad_bench.roi_size = (256, 256)
    with pytest.raises(ValueError):
        validate_geometry(cal, bad_bench)
    bad_bench = _FakeBench(cal)
    bad_bench.fft_size = 32
    with pytest.raises(ValueError):
        validate_geometry(cal, bad_bench)
    bad_bench = _FakeBench(cal)
    bad_bench.exposure_ms = 0.0
    with pytest.raises(ValueError):
        validate_geometry(cal, bad_bench)
    bad_bench = _FakeBench(cal)
    bad_bench.patch_slm_px = 100
    with pytest.raises(ValueError):
        validate_geometry(cal, bad_bench)


def test_schedule_cold_and_warm_balance() -> None:
    arms = fast_benchmark.METHODS
    runs = fast_benchmark.build_schedule(12, arms, 2)
    balance = fast_benchmark._order_balance(runs, arms)
    for label in ("cold", "warm"):
        subset = [r for r in runs if bool(r["cold"]) == (label == "cold")]
        assert balance[label]["runs"] == len(subset)
        first = balance[label]["first_position_counts"]
        assert len(set(first.values())) == 1
        assert sum(first.values()) == sum(r["position"] == 0 for r in subset)
        positions = balance[label]["position_counts"]
        for arm, counts in positions.items():
            assert len(set(counts)) == 1, (label, arm, counts)
            assert sum(counts) == len(subset) // len(arms)
    # 每个 (block,target,repeat) 每种方法恰好一次，repeat 对为镜像顺序
    seen: dict[tuple[int, int, int], list[tuple[int, str]]] = {}
    for run in runs:
        key = (run["block"], run["target_index"], run["repeat"])
        seen.setdefault(key, []).append((run["position"], run["method"]))
    for key, entries in seen.items():
        assert sorted(m for _, m in entries) == sorted(arms)
    for block in range(1, 3):
        for target in range(12):
            first = sorted(seen[(block, target, 2 * block - 1)])
            second = sorted(seen[(block, target, 2 * block)])
            assert [m for _, m in first] == [m for _, m in reversed(second)]


def test_paired_quality_and_separate_verdicts() -> None:
    def row(
        method: str,
        name: str,
        repeat: int,
        pearson: float,
        cv: float,
        total_ms: float,
        *,
        gate: bool = True,
        status: str = "passed",
    ) -> dict[str, Any]:
        return {
            "method": method,
            "name": name,
            "repeat": repeat,
            "block": 1,
            "seed": repeat + 1,
            "status": status,
            "gate": gate,
            "total_ms": total_ms,
            "valid_frame": bool(gate and status == "passed"),
            "feedback_gate_ms": total_ms - 20.0,
            "rounds": [
                {
                    "gate": gate,
                    "elapsed_ms": total_ms - 20.0,
                    "metrics": {
                        "target_pearson_roi": pearson,
                        "core_cv_bgsub": cv,
                        "ee_window": 0.9,
                        "roi_snr": 800.0,
                        "saturated_px": 0,
                    },
                }
            ],
        }

    base_rows = [
        row("baseline", "square", 0, 0.90, 0.20, 500.0),
        row("baseline", "circle", 0, 0.90, 0.20, 500.0),
    ]
    fast_rows = [
        row("fast", "square", 0, 0.89, 0.21, 480.0),
        row("fast", "circle", 0, 0.87, 0.19, 490.0),
        row("fast", "orphan", 0, 0.99, 0.01, 100.0),
    ]
    results = {
        "deadline_ms": 1000.0,
        "complete": True,
        "methods": {
            "baseline": {"rows": base_rows},
            "fast": {"rows": fast_rows},
        },
    }
    pairs = fast_benchmark._paired_deltas(results, "baseline", "fast")
    # 同名同 repeat 各只配对一次，孤立 fast 行不参与
    assert len(pairs) == 2
    square = next(p for p in pairs if p["name"] == "square")
    circle = next(p for p in pairs if p["name"] == "circle")
    assert square["within_tolerance"] is True
    assert circle["within_tolerance"] is False
    assert square["total_delta_ms"] == pytest.approx(-20.0)
    results["paired_quality"] = pairs
    verdicts = fast_benchmark._verdicts(results)
    assert verdicts["simulation_quality_pass"] is True
    assert verdicts["paired_quality_equivalent"] is False
    assert verdicts["relative_speedup"] is True  # fast 两项均更快
    assert verdicts["simulation_1s_pass"] is True
    assert verdicts["exit_bits"] == {
        "quality_failed": False,
        "paired_quality_failed": True,
        "speedup_failed": False,
        "deadline_failed": False,
        "integrity_failed": False,
    }
    assert verdicts["exit_code"] == 2

    # 质量失败与 1s 失败也各占独立位
    fast_rows[0] = row("fast", "square", 0, 0.89, 0.21, 480.0, gate=False)
    fast_rows[1] = row("fast", "circle", 0, 0.89, 0.20, 1200.0)
    failed = fast_benchmark._verdicts(results)
    assert not failed["simulation_quality_pass"]
    assert not failed["simulation_1s_pass"]
    assert failed["exit_code"] & 1
    assert failed["exit_code"] & 8


def test_exit_bits_are_independent() -> None:
    ok = _result()
    bits, info = fast_benchmark._row_exit_bits(ok, ok.evidence, 1000.0)
    assert bits == {"gate": True, "deadline": True, "capture": True, "release": True}
    assert info["valid_frame"] is True

    late = _result(
        status="failed_timeout",
        gate=True,
        elapsed_ms=1200.0,
        deadline_exceeded=True,
    )
    bits, info = fast_benchmark._row_exit_bits(late, late.evidence, 1000.0)
    assert bits == {"gate": True, "deadline": False, "capture": True, "release": True}
    assert info["valid_frame"] is False

    bad_capture = _result(status="failed_capture", gate=False, linked=False)
    bits, info = fast_benchmark._row_exit_bits(
        bad_capture, bad_capture.evidence, 1000.0
    )
    assert bits == {"gate": False, "deadline": True, "capture": False, "release": True}
    assert info["valid_frame"] is False

    pending = _result(status="failed_timeout", worker_pending=True)
    bits, info = fast_benchmark._row_exit_bits(pending, pending.evidence, 1000.0)
    assert bits == {"gate": True, "deadline": True, "capture": True, "release": False}
    assert info["valid_frame"] is True


def test_benchmark_cross_ablation_and_schema(
    cal: Stage1Calibration, tmp_path: Path, runtime: _Runtime
) -> None:
    targets = {
        name: TargetSpec(shape=name) for name in ("square", "circle", "cross", "star")
    }
    output = tmp_path / "bench"
    results = fast_benchmark.benchmark(cal, targets, output, "cpu", 1)
    assert results["complete"] is True
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert set(saved["methods"]) == set(fast_benchmark.METHODS)
    expected_axes = {
        "baseline": ("default", "serial"),
        "fast": ("quadratic", "overlap"),
        "quadratic_serial": ("quadratic", "serial"),
        "default_overlap": ("default", "overlap"),
    }
    for method, (init, refine) in expected_axes.items():
        entry = saved["methods"][method]
        assert entry["strategy"]["initialization"] == init
        assert entry["strategy"]["refinement"] == refine
        assert len(entry["rows"]) == 4 * 3
        for row in entry["rows"]:
            assert "block" in row and "raw" in row and "rounds" in row
            assert row["initialization"] == init
            assert row["refinement"] == refine
            assert row["evidence"]["target_version"] == "sha256:fake-target"
            assert row["evidence"]["started_s"] == 100.0
            assert row["evidence"]["worker_pending"] is False
            assert row["evidence"]["release"]["ok"] is True
            assert set(row["exit_bits"]) == set(fast_benchmark.EXIT_BIT_KEYS)
            assert row["valid_frame"] is True
            assert (output / row["raw"]).exists()
    assert saved["ablation"]["arms"].keys() == set(fast_benchmark.METHODS)
    assert len(saved["paired_quality"]) == 4 * 3
    assert set(saved["exit_bits"]["criteria"]) == set(fast_benchmark.EXIT_BIT_KEYS)
    for method in fast_benchmark.METHODS:
        assert saved["methods"][method]["summary"]["exit_bits"] == {
            key: True for key in fast_benchmark.EXIT_BIT_KEYS
        }
    # 配对种子：同一 (target, repeat) 跨方法一致
    seeds: dict[tuple[str, int], set[int]] = {}
    for method in fast_benchmark.METHODS:
        for row in saved["methods"][method]["rows"]:
            seeds.setdefault((row["name"], row["repeat"]), set()).add(row["seed"])
    assert all(len(values) == 1 for values in seeds.values())
    # 调用参数：baseline/init/refine 与策略一致
    for call in runtime.calls:
        kwargs = call["kwargs"]
        assert set(kwargs) >= {"baseline", "initialization", "refinement", "deadline_s"}
    # 每个台架都新开并关闭，从不复用
    assert len(runtime.benches) == 4 * 4 * 3
    assert all(bench.opened == 1 and bench.closed == 1 for bench in runtime.benches)
    assert len({id(bench) for bench in runtime.benches}) == len(runtime.benches)
    # 进程冷启动只有全局第一条；目标首次按 (方法, 目标) 计，两者不得混为一谈
    all_rows = [
        row for method in fast_benchmark.METHODS
        for row in saved["methods"][method]["rows"]
    ]
    process_cold = [row for row in all_rows if row["process_cold"]]
    assert len(process_cold) == 1
    assert process_cold[0]["run_index"] == 0
    assert all(row["valid_frame"] for row in all_rows)
    for method in fast_benchmark.METHODS:
        summary = saved["methods"][method]["summary"]
        assert summary["cold_count"] == 4  # 每目标首次
        assert summary["process_cold_count"] == (
            1
            if any(row["process_cold"] for row in saved["methods"][method]["rows"])
            else 0
        )
    # 完整结果：完整性位为 0（本合成数据时间为常数，故加速/1s 位由各自判定决定）
    assert saved["verdicts"]["integrity"]["ok"] is True
    assert saved["verdicts"]["exit_code"] & 16 == 0


def test_benchmark_incremental_exception_persists(
    cal: Stage1Calibration, tmp_path: Path, runtime: _Runtime
) -> None:
    targets = {"square": TargetSpec(shape="square")}

    def behavior(index: int, kwargs: dict[str, Any], bench: _FakeBench) -> LoopResult:
        if index == 1:
            raise RuntimeError("模拟运行崩溃")
        return _result()

    runtime.behavior = behavior
    output = tmp_path / "bench"
    with pytest.raises(RuntimeError, match="模拟运行崩溃"):
        fast_benchmark.benchmark(cal, targets, output, "cpu", 1)
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert saved["complete"] is False
    assert saved["interrupted"] is True
    assert "模拟运行崩溃" in saved["error"]
    assert saved["failed_at"]["method"] == "fast"
    baseline_rows = saved["methods"]["baseline"]["rows"]
    assert len(baseline_rows) == 1
    assert baseline_rows[0]["status"] == "passed"
    assert (output / baseline_rows[0]["raw"]).exists()
    fast_rows = saved["methods"]["fast"]["rows"]
    assert len(fast_rows) == 1
    assert fast_rows[0]["status"] == "failed_exception"
    assert "模拟运行崩溃" in fast_rows[0]["evidence"]["error"]
    assert fast_rows[0]["bench_quarantined"] is True
    assert runtime.benches[0].closed == 1


def test_benchmark_quarantines_tainted_bench(
    cal: Stage1Calibration, tmp_path: Path, runtime: _Runtime
) -> None:
    targets = {"square": TargetSpec(shape="square")}

    def behavior(index: int, kwargs: dict[str, Any], bench: _FakeBench) -> LoopResult:
        if index == 0:
            return _result(
                status="failed_capture",
                gate=False,
                linked=False,
                error="capture boom",
            )
        if index == 1:
            return _result(status="failed_timeout", worker_pending=True)
        return _result()

    runtime.behavior = behavior
    output = tmp_path / "bench"
    saved = fast_benchmark.benchmark(cal, targets, output, "cpu", 1)
    rows = [
        row
        for method in fast_benchmark.METHODS
        for row in saved["methods"][method]["rows"]
    ]
    assert len(rows) == 4 * 3
    quarantined = [row for row in rows if row["bench_quarantined"]]
    assert len(quarantined) == 2
    assert {row["status"] for row in quarantined} == {
        "failed_capture",
        "failed_timeout",
    }
    # 不可取消的工作线程仍持有台架，主线程不得关闭或复用。
    assert len(runtime.benches) == len(rows)
    assert runtime.benches[1].closed == 0
    assert all(bench.closed == 1 for i, bench in enumerate(runtime.benches) if i != 1)
    assert saved["verdicts"]["exit_bits"]["integrity_failed"]
    assert not next(r for r in quarantined if r["status"] == "failed_timeout")["release_ok"]
    assert len({id(call["bench"]) for call in runtime.calls}) == len(rows)
    # 成功完成时不得出现中断/失败定位字段
    assert "failed_at" not in saved
    assert saved["complete"] is True
    assert saved["errors"] == []


def test_cli_dry_run_and_exit_codes(
    cal: Stage1Calibration, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("干跑禁止打开台架或启动基准")

    monkeypatch.setattr(fast_benchmark, "benchmark", forbidden)
    cli = CliRunner()
    result = cli.invoke(fast_benchmark.main, ["plan", "--dry-run"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["hardware"] is False
    assert set(payload["methods"]) == set(fast_benchmark.METHODS)
    assert payload["geometry"]["roi_size"] == list(cal.roi_size)

    mask = tmp_path / "zeros.npy"
    np.save(mask, np.zeros(cal.roi_size[::-1], dtype=bool))
    assert (
        cli.invoke(
            fast_benchmark.main, ["plan", "--dry-run", "--mask", str(mask)]
        ).exit_code
        == 1
    )
    # 不提供真机入口：未知 --execute 被 click 拒绝（退出码 2）
    assert cli.invoke(fast_benchmark.main, ["--execute"]).exit_code == 2

    crafted = {
        "methods": {
            "fast": {
                "rows": [
                    {"status": "passed", "valid_frame": True},
                ]
            }
        }
    }
    monkeypatch.setattr(fast_benchmark, "benchmark", lambda *a, **k: crafted)
    ok = cli.invoke(fast_benchmark.main, ["benchmark"])
    assert ok.exit_code == 0, ok.output
    crafted["methods"]["fast"]["rows"][0]["valid_frame"] = False
    bad = cli.invoke(fast_benchmark.main, ["benchmark"])
    assert bad.exit_code == 1


def _integrity_results() -> dict[str, Any]:
    """构造一份"四项判定全靠"的完整结果，用于只针对完整性的反例测试。"""

    def row(method: str, name: str, repeat: int = 0, total: float = 500.0) -> dict[str, Any]:
        return {
            "method": method,
            "name": name,
            "repeat": repeat,
            "block": 1,
            "status": "passed",
            "gate": True,
            "total_ms": total,
            "valid_frame": True,
            "feedback_gate_ms": total - 20.0,
            "evidence": {},
            "rounds": [
                {
                    "gate": True,
                    "elapsed_ms": total - 20.0,
                    "metrics": {
                        "target_pearson_roi": 0.9,
                        "core_cv_bgsub": 0.2,
                        "ee_window": 0.9,
                        "roi_snr": 800.0,
                        "saturated_px": 0,
                    },
                }
            ],
        }

    results: dict[str, Any] = {
        "deadline_ms": 1000.0,
        "complete": True,
        "methods": {
            "baseline": {"rows": [row("baseline", "square"), row("baseline", "circle")]},
            "fast": {
                "rows": [
                    row("fast", "square", 0, 480.0),
                    row("fast", "circle", 0, 490.0),
                ]
            },
        },
    }
    results["paired_quality"] = fast_benchmark._paired_deltas(results, "baseline", "fast")
    return results


def test_integrity_failures_exit_nonzero() -> None:
    """缺结果/缺配对/重复行/缺指标/关闭异常都必须由 exit bit 16 报非零。"""
    baseline = fast_benchmark._verdicts(_integrity_results())
    assert baseline["integrity"]["ok"] is True
    assert baseline["exit_code"] & 16 == 0

    incomplete = _integrity_results()
    incomplete["complete"] = False
    assert fast_benchmark._verdicts(incomplete)["exit_code"] & 16

    unpaired = _integrity_results()
    unpaired["paired_quality"] = unpaired["paired_quality"][:1]
    verdict = fast_benchmark._verdicts(unpaired)
    # 只剩 1 对时"现有的那对"仍等价，旧的配对位不会报警——
    # 这正是审计缺陷③（39 条 fast 仅 1 对却无人发现），故由完整性位兜住。
    assert verdict["exit_code"] & 16
    assert verdict["integrity"]["missing_pairs"] == [{"name": "circle", "repeat": 0}]
    assert verdict["integrity"]["expected_pairs"] == 2
    assert verdict["integrity"]["observed_pairs"] == 1

    duplicated = _integrity_results()
    duplicated["methods"]["fast"]["rows"].append(
        dict(duplicated["methods"]["fast"]["rows"][0])
    )
    verdict = fast_benchmark._verdicts(duplicated)
    assert verdict["exit_code"] & 16
    assert verdict["integrity"]["duplicates"]

    metricless = _integrity_results()
    metricless["methods"]["fast"]["rows"][0]["rounds"][0]["metrics"].pop("roi_snr")
    verdict = fast_benchmark._verdicts(metricless)
    assert verdict["exit_code"] & 16
    assert verdict["integrity"]["missing_metrics"][0]["missing"] == ["roi_snr"]

    close_failed = _integrity_results()
    close_failed["methods"]["fast"]["rows"][0]["evidence"]["close_error"] = "RuntimeError('close')"
    verdict = fast_benchmark._verdicts(close_failed)
    assert verdict["exit_code"] & 16
    assert verdict["integrity"]["close_errors"]


def test_cli_integrity_failure_is_nonzero(
    cal: Stage1Calibration, tmp_path: Path, runtime: _Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI 端：close 抛异常必须让退出码非零，而不是只写进 results.json。"""
    targets = {"square": TargetSpec(shape="square")}

    def damaged_close(self: _FakeBench, keep_phase: bool = False) -> None:
        self.closed += 1
        self._opened = False
        raise RuntimeError("close boom")

    monkeypatch.setattr(_FakeBench, "close", damaged_close)
    output = tmp_path / "bench"
    args = ["benchmark", "--output", str(output), "--device", "cpu", "--repeats", "1"]
    result = CliRunner().invoke(fast_benchmark.main, args)
    assert result.exit_code != 0, result.output
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert saved["verdicts"]["exit_code"] & 16
    assert saved["verdicts"]["integrity"]["close_errors"]
