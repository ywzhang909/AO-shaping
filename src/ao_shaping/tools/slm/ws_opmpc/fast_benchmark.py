"""离轴闭环离线配对基准及只读上机计划校验。

检查点：
* 独立四项退出位（gate/deadline/capture/release）逐行记录并汇总；
* 冷启动与热重复均做方法顺序平衡（旋转 + 回文配对）；
* 2×2 交叉消融（initialization × refinement）；
* 每行增量原子落盘，异常/中断仍保留已完成结果与当前失败行；
* 标定与台架几何由 ``fast_geometry.validate_geometry`` 校验。

限制：仅离线仿真台架；不提供真机执行入口。
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import click
import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.tools.slm.ws_opmpc.fast_geometry import (
    validate_calibration,
    validate_geometry,
)
from ao_shaping.tools.slm.ws_opmpc.fast_loop import CancellableSimulatedBench, check_target, run_target
from ao_shaping.tools.slm.ws_opmpc.session import WSOPMPCConfig
from ao_shaping.utils.image.offaxis_roi import TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

Target = TargetSpec | np.ndarray

DEADLINE_MS = 1000.0
EXIT_BIT_KEYS = ("gate", "deadline", "capture", "release")

#: 2×2 交叉消融：initialization ∈ {default, quadratic} × refinement ∈ {serial, overlap}
STRATEGIES: dict[str, dict[str, Any]] = {
    "baseline": {
        "baseline": True,
        "initialization": "default",
        "refinement": "serial",
    },
    "fast": {
        "baseline": False,
        "initialization": "quadratic",
        "refinement": "overlap",
    },
    "quadratic_serial": {
        "baseline": False,
        "initialization": "quadratic",
        "refinement": "serial",
    },
    "default_overlap": {
        "baseline": False,
        "initialization": "default",
        "refinement": "overlap",
    },
}
METHODS: tuple[str, ...] = tuple(STRATEGIES)

#: 这些状态或 worker_pending 表示台架可能被遗留线程占用/已损坏，禁止复用。
_BENCH_TAINT_STATUSES = frozenset(
    {
        "failed_capture",
        "failed_evaluation",
        "failed_release",
        "failed_stale_frame",
        "failed_unchanged_phase",
    }
)


def cases(cal: Stage1Calibration, mask: Path | None) -> dict[str, Target]:
    if mask is not None:
        return {"custom": np.load(mask, allow_pickle=False)}
    targets: dict[str, Target] = {
        name: TargetSpec(shape=name)
        for name in (
            "square",
            "circle",
            "cross",
            "star",
            "ring",
            "dual_spot",
            "triangle",
        )
    }
    w, h = cal.roi_size
    y, x = np.ogrid[:h, :w]
    x, y = x - w // 2, y - h // 2
    targets["concave"] = (abs(x) < 100) & (abs(y) < 105) & ((abs(x) > 35) | (y > 35))
    targets["hole"] = ((x / 130) ** 2 + (y / 110) ** 2 <= 1) & (
        ((x - 29) / 55) ** 2 + ((y + 16) / 45) ** 2 > 1
    )
    targets["separate"] = (
        ((x + 76) ** 2 + (y + 56) ** 2 < 55**2)
        | ((x - 84) ** 2 + (y + 26) ** 2 < 45**2)
        | (x**2 + (y - 104) ** 2 < 35**2)
    )
    targets["diagonal"] = (abs(x - y) <= 18) & (abs(x) <= 150) & (abs(y) <= 150)
    targets["nested"] = (abs(np.hypot(x, y) - 145) <= 15) | (
        abs(np.hypot(x, y) - 85) <= 10
    )
    rng = np.random.default_rng(1228)
    blobs = np.zeros((h, w), dtype=bool)
    for cx, cy, radius in rng.uniform([-130, -130, 18], [130, 130, 55], (7, 3)):
        blobs |= (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
    targets["unseen"] = blobs
    return targets


def validate_plan(cal: Stage1Calibration, targets: dict[str, Target]) -> None:
    """校验标定几何与全部目标（含零级隔离与安全边距）。"""
    validate_calibration(cal)
    for target in targets.values():
        check_target(target, cal)


def build_schedule(
    n_targets: int,
    methods: Sequence[str] = METHODS,
    repeats: int = 1,
) -> list[dict[str, Any]]:
    """构造冷/热平衡执行顺序。

    * 冷启动（block=0, repeat=0）：所有目标各跑一轮，方法顺序按目标编号旋转，
      各方法出现在首位/各位置的次数均等；
    * 热重复（block=1..repeats）：每个目标每个块用 ``forward + reversed(forward)``
      回文顺序，两个 repeat 互为镜像以抵消漂移；旋转偏移随块与目标变化。
    """
    if n_targets <= 0:
        raise ValueError("目标数量必须为正")
    if repeats < 1:
        raise ValueError("repeats 必须 >= 1")
    arms = list(methods)
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("方法列表为空或存在重复")
    m = len(arms)
    runs: list[dict[str, Any]] = []
    for i in range(n_targets):
        shift = i % m
        order = arms[shift:] + arms[:shift]
        for position, method in enumerate(order):
            runs.append(
                dict(
                    block=0,
                    target_index=i,
                    repeat=0,
                    method=method,
                    position=position,
                    cold=True,
                )
            )
    for block in range(1, repeats + 1):
        repeat_first = 2 * block - 1
        repeat_second = 2 * block
        for i in range(n_targets):
            shift = (i + block) % m
            forward = arms[shift:] + arms[:shift]
            order = forward + forward[::-1]
            for position, method in enumerate(order):
                repeat = repeat_first if position < m else repeat_second
                runs.append(
                    dict(
                        block=block,
                        target_index=i,
                        repeat=repeat,
                        method=method,
                        position=position,
                        cold=False,
                    )
                )
    return runs


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
    tmp.write_text(text, encoding="utf8")
    os.replace(tmp, path)


def _save_run_npz(path: Path, result: Any) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, frames=result.frames, panels=result.panels)
    os.replace(tmp, path)


def _last_eval_round(rounds: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((r for r in reversed(rounds) if "metrics" in r), None)


def _row_exit_bits(
    result: Any,
    evidence: dict[str, Any],
    deadline_ms: float,
) -> tuple[dict[str, bool], dict[str, Any]]:
    """由原始结果计算独立四项退出位与有效帧判定。"""
    rounds = list(result.rounds)
    last_eval = _last_eval_round(rounds)
    gate = bool(last_eval.get("gate")) if last_eval else False
    elapsed_ms = last_eval.get("elapsed_ms") if last_eval else None
    if elapsed_ms is None:
        elapsed_ms = next(
            (
                r.get("elapsed_ms")
                for r in reversed(rounds)
                if r.get("elapsed_ms") is not None
            ),
            None,
        )
    elapsed = float(elapsed_ms) if elapsed_ms is not None else None
    deadline_ok = bool(
        elapsed is not None
        and elapsed <= deadline_ms
        and not bool(evidence.get("deadline_exceeded", False))
    )
    last_capture = next((r for r in reversed(rounds) if "linked" in r), None)
    capture_ok = bool(
        last_capture is not None
        and last_capture.get("linked") is True
        and result.status not in {"failed_capture", "failed_stale_frame"}
    )
    last_round = rounds[-1] if rounds else {}
    release = last_round.get("release") if isinstance(last_round, dict) else None
    release_ok = bool(
        not bool(evidence.get("worker_pending", False))
        and result.status != "failed_release"
        and not (isinstance(release, dict) and release.get("ok") is False)
    )
    bits = {
        "gate": gate,
        "deadline": deadline_ok,
        "capture": capture_ok,
        "release": release_ok,
    }
    info = {
        "gate": gate,
        "elapsed_ms": elapsed,
        "deadline_ms": float(deadline_ms),
        "valid_frame": bool(gate and deadline_ok),
        "deadline_ok": deadline_ok,
        "capture_ok": capture_ok,
        "release_ok": release_ok,
        "exit_bits": bits,
    }
    return bits, info


def _make_row(
    result: Any,
    *,
    name: str,
    block: int,
    position: int,
    repeat: int,
    cold: bool,
    process_cold: bool,
    run_index: int,
    method: str,
    strategy: dict[str, Any],
    pair_seed: int,
    bench_setup_ms: float,
    raw: str,
    deadline_ms: float,
    bench_quarantined: bool,
) -> dict[str, Any]:
    evidence = dict(result.evidence)
    if result.status != "passed" and "failure" not in evidence:
        evidence["failure"] = evidence.get("error", result.status)
    rounds = result.rounds
    last_round = rounds[-1] if rounds else {}
    release = last_round.get("release") if isinstance(last_round, dict) else None
    if isinstance(release, dict):
        evidence.setdefault("release", release)
    _, info = _row_exit_bits(result, evidence, deadline_ms)
    quarantine = bool(
        bench_quarantined
        or result.status in _BENCH_TAINT_STATUSES
        or bool(evidence.get("worker_pending", False))
    )
    return dict(
        name=name,
        method=method,
        block=block,
        position=position,
        cold=cold,
        process_cold=process_cold,
        run_index=run_index,
        seed=pair_seed,
        initialization=strategy["initialization"],
        refinement=strategy["refinement"],
        baseline=strategy["baseline"],
        first_gate_ms=next((r["elapsed_ms"] for r in rounds if r.get("gate")), None),
        feedback_gate_ms=next(
            (r["elapsed_ms"] for r in rounds[1:] if r.get("gate")), None
        ),
        bench_setup_ms=bench_setup_ms,
        repeat=repeat,
        raw=raw,
        status=result.status,
        total_ms=result.total_ms,
        context_ms=result.context_ms,
        init_ms=result.init_ms,
        rounds=rounds,
        evidence=evidence,
        bench_quarantined=quarantine,
        frames_saved=len(result.frames),
        panels_saved=len(result.panels),
        **info,
    )


def _failed_row(
    exc: BaseException,
    *,
    name: str,
    block: int,
    position: int,
    repeat: int,
    cold: bool,
    process_cold: bool,
    run_index: int,
    method: str,
    strategy: dict[str, Any],
    pair_seed: int,
    bench_setup_ms: float | None,
    deadline_ms: float,
    stage: str,
) -> dict[str, Any]:
    now = perf_counter()
    evidence = dict(
        mode="simulation",
        hardware_accepted=False,
        started_s=now,
        finished_s=now,
        deadline_s=deadline_ms / 1000.0,
        initialization=strategy["initialization"],
        refinement=strategy["refinement"],
        worker_pending=False,
        stage=stage,
        error=repr(exc),
        failure=type(exc).__name__,
    )
    bits = {key: False for key in EXIT_BIT_KEYS}
    return dict(
        name=name,
        method=method,
        block=block,
        position=position,
        cold=cold,
        process_cold=process_cold,
        run_index=run_index,
        seed=pair_seed,
        initialization=strategy["initialization"],
        refinement=strategy["refinement"],
        baseline=strategy["baseline"],
        first_gate_ms=None,
        feedback_gate_ms=None,
        bench_setup_ms=None if bench_setup_ms is None else bench_setup_ms,
        repeat=repeat,
        raw=None,
        status="failed_exception",
        total_ms=0.0,
        context_ms=0.0,
        init_ms=0.0,
        rounds=[],
        evidence=evidence,
        bench_quarantined=True,
        frames_saved=0,
        panels_saved=0,
        gate=False,
        elapsed_ms=None,
        deadline_ms=float(deadline_ms),
        valid_frame=False,
        deadline_ok=False,
        capture_ok=False,
        release_ok=False,
        exit_bits=bits,
    )


def _last_metrics(row: dict[str, Any]) -> dict[str, Any] | None:
    for round_row in reversed(row.get("rounds", [])):
        if "metrics" in round_row:
            return round_row["metrics"]
    return None


def _paired_deltas(
    results: dict[str, Any], ref: str, test: str
) -> list[dict[str, Any]]:
    ref_rows = results["methods"].get(ref, {}).get("rows", [])
    test_rows = results["methods"].get(test, {}).get("rows", [])
    test_by_key = {(row["name"], row["repeat"]): row for row in test_rows}
    deltas: list[dict[str, Any]] = []
    for a in ref_rows:
        b = test_by_key.get((a["name"], a["repeat"]))
        if b is None:
            continue
        ma, mb = _last_metrics(a), _last_metrics(b)
        if not ma or not mb:
            continue
        dp = mb["target_pearson_roi"] - ma["target_pearson_roi"]
        dc = mb["core_cv_bgsub"] - ma["core_cv_bgsub"]
        deltas.append(
            dict(
                name=a["name"],
                repeat=a["repeat"],
                block=a.get("block"),
                pearson_delta=dp,
                cv_delta=dc,
                total_delta_ms=float(b["total_ms"]) - float(a["total_ms"]),
                within_tolerance=dp >= -0.02 and dc <= 0.02,
            )
        )
    return deltas


#: 一条"已通过"的行必须带齐的度量字段；缺任何一个都不能当作有效质量证据。
REQUIRED_METRIC_KEYS = (
    "target_pearson_roi",
    "core_cv_bgsub",
    "ee_window",
    "roi_snr",
    "saturated_px",
)


def _integrity(results: dict[str, Any]) -> dict[str, Any]:
    """结果文件的完整性：缺结果、重复行、缺指标、缺配对、关闭异常都算失败。

    这些都不是"质量不达标"，而是"证据本身不可用"，因此与四项判定分开计一位
    （exit bit 16），避免把不完整的结果误读成"只是质量没达标"。
    """
    methods = results.get("methods", {})
    pairs = results.get("paired_quality") or []
    seen: set[tuple[str, Any, Any]] = set()
    duplicates: list[dict[str, Any]] = []
    missing_metrics: list[dict[str, Any]] = []
    close_errors: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    total_rows = 0
    for method, entry in methods.items():
        for row in entry.get("rows", []):
            total_rows += 1
            key = (method, row.get("name"), row.get("repeat"))
            if key in seen:
                duplicates.append(
                    dict(method=method, name=row.get("name"), repeat=row.get("repeat"))
                )
            seen.add(key)
            if row.get("status") == "passed":
                metrics = _last_metrics(row) or {}
                lacking = [k for k in REQUIRED_METRIC_KEYS if k not in metrics]
                if lacking:
                    missing_metrics.append(
                        dict(
                            method=method,
                            name=row.get("name"),
                            repeat=row.get("repeat"),
                            missing=lacking,
                        )
                    )
                if not row.get("valid_frame", False):
                    invalid_rows.append(
                        dict(
                            method=method,
                            name=row.get("name"),
                            repeat=row.get("repeat"),
                            status=row.get("status"),
                        )
                    )
            err = (row.get("evidence") or {}).get("close_error")
            if err:
                close_errors.append(
                    dict(method=method, name=row.get("name"), repeat=row.get("repeat"), error=err)
                )
    baseline_rows = methods.get("baseline", {}).get("rows", [])
    observed = {(p.get("name"), p.get("repeat")) for p in pairs}
    expected = {(r.get("name"), r.get("repeat")) for r in baseline_rows}
    missing_pairs = sorted(
        (dict(name=name, repeat=repeat) for name, repeat in expected - observed),
        key=lambda item: (str(item["name"]), -1 if item["repeat"] is None else int(item["repeat"])),
    )
    complete = bool(results.get("complete"))
    ok = bool(
        complete
        and total_rows
        and not duplicates
        and not missing_metrics
        and not close_errors
        and not missing_pairs
        and not invalid_rows
    )
    return dict(
        ok=ok,
        complete=complete,
        interrupted=bool(results.get("interrupted", False)),
        total_rows=total_rows,
        duplicates=duplicates,
        missing_metrics=missing_metrics,
        close_errors=close_errors,
        missing_pairs=missing_pairs,
        expected_pairs=len(expected),
        observed_pairs=len(observed),
        invalid_rows=invalid_rows,
    )


def _verdicts(results: dict[str, Any]) -> dict[str, Any]:
    """分别判定模拟质量、配对质量等价、相对加速与模拟 1s。"""
    fast_rows = results.get("methods", {}).get("fast", {}).get("rows", [])
    pairs = results.get("paired_quality", [])
    deadline_ms = float(results.get("deadline_ms", DEADLINE_MS))
    integrity = _integrity(results)
    quality = bool(fast_rows) and all(
        row.get("status") == "passed" and bool(row.get("gate")) for row in fast_rows
    )
    paired_ok = bool(pairs) and all(
        bool(pair.get("within_tolerance")) for pair in pairs
    )
    deltas = [
        float(pair["total_delta_ms"])
        for pair in pairs
        if pair.get("total_delta_ms") is not None
    ]
    speedup = bool(deltas) and float(np.median(deltas)) < 0.0
    within_deadline = quality and all(
        float(row.get("total_ms", float("inf"))) <= deadline_ms
        and row.get("feedback_gate_ms") is not None
        and float(row["feedback_gate_ms"]) <= deadline_ms
        for row in fast_rows
    )
    exit_bits = dict(
        quality_failed=not quality,
        paired_quality_failed=not paired_ok,
        speedup_failed=not speedup,
        deadline_failed=not within_deadline,
        integrity_failed=not integrity["ok"],
    )
    exit_code = (
        (1 if exit_bits["quality_failed"] else 0)
        | (2 if exit_bits["paired_quality_failed"] else 0)
        | (4 if exit_bits["speedup_failed"] else 0)
        | (8 if exit_bits["deadline_failed"] else 0)
        | (16 if exit_bits["integrity_failed"] else 0)
    )
    return dict(
        simulation_quality_pass=quality,
        paired_quality_equivalent=paired_ok,
        relative_speedup=speedup,
        simulation_1s_pass=within_deadline,
        paired_median_delta_ms=float(np.median(deltas)) if deltas else None,
        paired_count=len(pairs),
        paired_equivalent_count=sum(
            bool(pair.get("within_tolerance")) for pair in pairs
        ),
        integrity=integrity,
        exit_bits=exit_bits,
        exit_code=exit_code,
    )


def _refresh_results(results: dict[str, Any]) -> None:
    """刷新各方法汇总、配对质量、交叉消融与四项退出位。"""
    methods = list(results["methods"])
    for method in methods:
        entry = results["methods"][method]
        rows = entry.get("rows", [])
        setup_ms = entry.get("setup_ms", 0.0)
        # cold = 该目标首次（block=0）；process_cold = 进程级冷启动（全局第一条）。
        # 分开统计后，"目标首次"不再被进程一次性开销污染。
        cold_rows = [r for r in rows if r.get("cold")]
        warm_rows = [r for r in rows if not r.get("cold")]
        process_cold_rows = [r for r in rows if r.get("process_cold")]
        cold_times = [float(r["total_ms"]) for r in cold_rows]
        warm_times = [float(r["total_ms"]) for r in warm_rows]
        process_cold_times = [float(r["total_ms"]) for r in process_cold_rows]
        all_times = cold_times + warm_times
        if not warm_times:
            warm_times = [float(r["total_ms"]) for r in rows[1:]]
        summary = dict(
            setup_ms=setup_ms,
            cold_ms=float(rows[0]["total_ms"]) if rows else 0.0,
            cold_median_ms=float(np.median(cold_times)) if cold_times else 0.0,
            cold_count=len(cold_rows),
            process_cold_ms=(
                float(process_cold_times[0]) if process_cold_times else None
            ),
            process_cold_count=len(process_cold_rows),
            warm_median_ms=float(np.median(warm_times)) if warm_times else 0.0,
            warm_max_ms=float(max(warm_times)) if warm_times else 0.0,
            warm_p95_ms=(
                float(np.percentile(warm_times, 95)) if warm_times else 0.0
            ),
            worst_ms=float(max(all_times)) if all_times else 0.0,
            passed=sum(row["status"] == "passed" for row in rows),
            count=len(rows),
            valid_frames=sum(bool(row.get("valid_frame")) for row in rows),
            invalid_frames=sum(not bool(row.get("valid_frame")) for row in rows),
            quarantined=sum(bool(row.get("bench_quarantined")) for row in rows),
            exit_bits={
                key: (
                    bool(rows)
                    and all(bool(row.get("exit_bits", {}).get(key)) for row in rows)
                )
                for key in EXIT_BIT_KEYS
            },
            exit_bit_counts={
                key: int(sum(bool(row.get("exit_bits", {}).get(key)) for row in rows))
                for key in EXIT_BIT_KEYS
            },
        )
        entry["summary"] = summary
    results["paired_quality"] = _paired_deltas(results, "baseline", "fast")
    results["verdicts"] = _verdicts(results)
    ablation_deltas: dict[str, list[dict[str, Any]]] = {}
    ablation_summary: dict[str, dict[str, Any]] = {}
    for method in methods:
        if method == "baseline":
            continue
        deltas = _paired_deltas(results, "baseline", method)
        ablation_deltas[method] = deltas
        if deltas:
            ablation_summary[method] = dict(
                pairs=len(deltas),
                mean_pearson_delta=float(np.mean([d["pearson_delta"] for d in deltas])),
                mean_cv_delta=float(np.mean([d["cv_delta"] for d in deltas])),
                within_tolerance_rate=float(
                    np.mean([d["within_tolerance"] for d in deltas])
                ),
            )
        else:
            ablation_summary[method] = dict(pairs=0)
    results["ablation"] = dict(
        arms={method: STRATEGIES[method] for method in methods if method in STRATEGIES},
        design="2x2 cross ablation: initialization {default, quadratic} x refinement {serial, overlap}",
        deltas_vs_baseline=ablation_deltas,
        summary=ablation_summary,
    )
    results["exit_bits"] = dict(
        criteria=list(EXIT_BIT_KEYS),
        independent=True,
        valid_frame_rule="gate and elapsed_ms <= deadline_ms",
        methods={
            method: results["methods"][method]["summary"]["exit_bits"]
            for method in methods
        },
    )


def _persist_results(results: dict[str, Any], output: Path) -> None:
    _refresh_results(results)
    _atomic_write_json(output / "results.json", results)


def _order_balance(
    runs: list[dict[str, Any]], methods: Sequence[str]
) -> dict[str, Any]:
    arms = list(methods)
    balance: dict[str, Any] = {}
    for label, cold in (("cold", True), ("warm", False)):
        subset = [r for r in runs if bool(r["cold"]) == cold]
        max_pos = max((int(r["position"]) for r in subset), default=-1) + 1
        first = {arm: 0 for arm in arms}
        positions = {arm: [0] * max_pos for arm in arms}
        for run in subset:
            if run["position"] == 0:
                first[run["method"]] += 1
            positions[run["method"]][int(run["position"])] += 1
        balance[label] = dict(
            runs=len(subset),
            first_position_counts=first,
            position_counts=positions,
        )
    return balance


def benchmark(
    cal: Stage1Calibration,
    targets: dict[str, Target],
    output: Path,
    device: str,
    repeats: int,
    *,
    deadline_s: float = 1.0,
    methods: Sequence[str] | None = None,
    residual_overlap: bool = False,
) -> dict[str, Any]:
    if not math.isfinite(deadline_s) or deadline_s <= 0:
        raise ValueError("时限必须为有限正数")
    if repeats < 1:
        raise ValueError("repeats 必须 >= 1")
    arms = tuple(METHODS if methods is None else methods)
    unknown = [m for m in arms if m not in STRATEGIES]
    if unknown:
        raise ValueError(f"未知方法: {unknown!r}")
    if len(set(arms)) != len(arms):
        raise ValueError("方法列表存在重复")
    cal_geometry = validate_calibration(cal)
    deadline_ms = float(deadline_s) * 1000.0
    output.mkdir(parents=True, exist_ok=False)
    seed = 20261223
    results: dict[str, Any] = {
        "source": "CancellableSimulatedBench",
        "command": sys.orig_argv,
        "overlap_feedback": "measured_residual" if residual_overlap else "citl",
        "calibration": asdict(cal),
        "device": device,
        "torch": str(torch.__version__),
        "seed": seed,
        "session_defaults": asdict(WSOPMPCConfig(adaptive_settle=False)),
        "deadline_ms": deadline_ms,
        "min_captures": 2,
        "eval_size": [128, 128],
        "ctrl_grid": 256,
        "fft_size": 512,
        "note": "冷启动与热重复均做顺序平衡；有效帧按 gate/elapsed_ms 独立判定；四项退出位独立；2x2 交叉消融；逐行增量原子落盘。",
        "geometry": {"calibration": cal_geometry},
        "methods": {},
        "complete": False,
        "errors": [],
    }
    if device == "cuda":
        results["gpu"] = torch.cuda.get_device_name()
    for name, target in targets.items():
        if isinstance(target, np.ndarray):
            np.save(output / f"{name}.npy", target)
        else:
            results.setdefault("specs", {})[name] = asdict(target)
    geometry = dict(device=device, eval_size=(128, 128), ctrl_grid=256, fft_size=512)
    controllers: dict[str, OffAxisPhysicalShaper] = {}
    for method in arms:
        start = perf_counter()
        controllers[method] = OffAxisPhysicalShaper(cal, **geometry)
        if device == "cuda":
            torch.cuda.synchronize()
        setup_ms = (perf_counter() - start) * 1000
        results["methods"][method] = dict(
            strategy=dict(STRATEGIES[method]),
            setup_ms=setup_ms,
            rows=[],
        )
    target_items = list(targets.items())
    runs = build_schedule(len(target_items), arms, repeats)
    results["order_balance"] = _order_balance(runs, arms)
    results["schedule"] = [
        dict(
            block=run["block"],
            target=target_items[run["target_index"]][0],
            repeat=run["repeat"],
            method=run["method"],
            position=run["position"],
            cold=run["cold"],
        )
        for run in runs
    ]
    _persist_results(results, output)
    current: dict[str, Any] = {}
    try:
        for run_index, run in enumerate(runs):
            name, target = target_items[run["target_index"]]
            method = run["method"]
            repeat = int(run["repeat"])
            block = int(run["block"])
            cold = bool(run["cold"])
            position = int(run["position"])
            # 两种"冷"必须分开：``cold`` 是该目标在本进程内的首次测量，
            # ``process_cold`` 才是进程级冷启动（本进程第一条测量，含 CUDA 上下文、
            # 控制器首次编译等一次性开销）。混为一谈会把进程开销摊到所有目标的首次上。
            process_cold = run_index == 0
            pair_seed = seed + repeat * len(target_items) + int(run["target_index"])
            strategy = STRATEGIES[method]
            current = dict(
                name=name,
                method=method,
                block=block,
                repeat=repeat,
                position=position,
                cold=cold,
                process_cold=process_cold,
                run_index=run_index,
                pair_seed=pair_seed,
            )
            shaper = controllers[method]
            shaper.reset_online_bench_model()
            bench: CancellableSimulatedBench | None = None
            result: Any = None
            failure: BaseException | None = None
            failure_stage = "bench_setup"
            bench_started = perf_counter()
            bench_ms = 0.0
            try:
                bench = CancellableSimulatedBench(cal, seed=pair_seed, **geometry)
                bench_geometry = validate_geometry(cal, bench)
                if "bench" not in results["geometry"]:
                    results["geometry"]["bench"] = bench_geometry["bench"]
                bench.open()
                if device == "cuda":
                    torch.cuda.synchronize()
                bench_ms = (perf_counter() - bench_started) * 1000
                failure_stage = "run_target"
                result = run_target(
                    shaper,
                    bench,
                    target,
                    baseline=bool(strategy["baseline"]),
                    initialization=str(strategy["initialization"]),
                    refinement=str(strategy["refinement"]),
                    deadline_s=deadline_s,
                    **({"residual_feedback": True} if residual_overlap and strategy["refinement"] == "overlap" else {}),
                )
                if device == "cuda":
                    torch.cuda.synchronize()
            except BaseException as exc:  # 含中断：先落盘再抛出
                failure = exc
            finally:
                close_error: BaseException | None = None
                pending = bool(getattr(bench, "_capture_pending", False)) or bool(
                    result is not None and result.evidence.get("worker_pending")
                )
                if pending:
                    close_error = RuntimeError("采集未终止，台架已隔离，未并发关闭")
                elif bench is not None:
                    try:
                        bench.close()
                    except BaseException as exc:
                        close_error = exc
                if result is not None:
                    file = f"{method}_{repeat}_{name}.npz"
                    _save_run_npz(output / file, result)
                    row = _make_row(
                        result,
                        name=name,
                        block=block,
                        position=position,
                        repeat=repeat,
                        cold=cold,
                        process_cold=process_cold,
                        run_index=run_index,
                        method=method,
                        strategy=strategy,
                        pair_seed=pair_seed,
                        bench_setup_ms=bench_ms,
                        raw=file,
                        deadline_ms=deadline_ms,
                        bench_quarantined=close_error is not None,
                    )
                    if close_error is not None:
                        row["evidence"]["close_error"] = repr(close_error)
                else:
                    exc_for_row = (
                        failure if failure is not None else RuntimeError("未产生结果")
                    )
                    row = _failed_row(
                        exc_for_row,
                        name=name,
                        block=block,
                        position=position,
                        repeat=repeat,
                        cold=cold,
                        process_cold=process_cold,
                        run_index=run_index,
                        method=method,
                        strategy=strategy,
                        pair_seed=pair_seed,
                        bench_setup_ms=(perf_counter() - bench_started) * 1000
                        if bench is not None
                        else None,
                        deadline_ms=deadline_ms,
                        stage=failure_stage,
                    )
                    if close_error is not None:
                        row["evidence"]["close_error"] = repr(close_error)
            results["methods"][method]["rows"].append(row)
            _persist_results(results, output)
            if failure is not None:
                if isinstance(failure, Exception):
                    results["errors"].append(
                        dict(
                            **current,
                            error=repr(failure),
                            stage=failure_stage,
                        )
                    )
                raise failure
        results["complete"] = True
    except BaseException as exc:
        results["complete"] = False
        results["interrupted"] = True
        results["error"] = repr(exc)
        results["failed_at"] = current
        _persist_results(results, output)
        raise
    _persist_results(results, output)
    for method in arms:
        click.echo(f"{method} {results['methods'][method]['summary']}")
    return results


@click.command()
@click.option("--residual-overlap", is_flag=True, help="对两个预取组启用实测残差反馈，串行对照不变。")
@click.argument("mode", type=click.Choice(["benchmark", "plan"]), default="benchmark")
@click.option("--dry-run", is_flag=True, help="仅校验上机计划，不加载设备。")
@click.option("--record", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--mask", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default="data/debug/offaxis_closed_loop_1s_20261228/benchmark",
)
@click.option("--device", type=click.Choice(["cuda", "cpu"]), default="cuda")
@click.option("--repeats", type=click.IntRange(min=1), default=1)
def main(
    residual_overlap: bool,
    mode: str,
    dry_run: bool,
    record: Path | None,
    mask: Path | None,
    output: Path,
    device: str,
    repeats: int,
) -> None:
    """默认只运行离线仿真。--mask 接收与标定 ROI 同尺寸的非负二维 .npy。"""
    try:
        cal = (
            Stage1Calibration.from_record_file(record)
            if record
            else Stage1Calibration.default_simulated()
        )
        targets = cases(cal, mask)
        validate_plan(cal, targets)
        if dry_run or mode == "plan":
            click.echo(
                json.dumps(
                    dict(
                        dry_run=True,
                        hardware=False,
                        calibration=str(cal.source_path),
                        roi=cal.roi_size,
                        targets=list(targets),
                        deadline_ms=int(DEADLINE_MS),
                        methods={
                            method: dict(STRATEGIES[method]) for method in METHODS
                        },
                        initialization_options=["default", "quadratic"],
                        refinement_options=["serial", "overlap"],
                        geometry=validate_calibration(cal),
                        steps=[
                            "核验标定及光路与曝光",
                            "下发并采集",
                            "反馈修正与复测",
                            "超时或饱和停止",
                            "归零释放",
                        ],
                    ),
                    ensure_ascii=False,
                )
            )
            return
        results = benchmark(cal, targets, output, device, repeats, residual_overlap=residual_overlap)
    except (
        ValueError,
        FileExistsError,
        KeyError,
        RuntimeError,
        PermissionError,
        OSError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    fast_rows = results["methods"]["fast"]["rows"]
    if not fast_rows or any(
        row.get("status") != "passed" or not row.get("valid_frame", True)
        for row in fast_rows
    ):
        raise click.ClickException("加速组存在超时或质量未通过，详见 results.json")
    verdicts = results.get("verdicts")
    if isinstance(verdicts, dict) and verdicts.get("exit_code"):
        raise click.exceptions.Exit(int(verdicts["exit_code"]))


if __name__ == "__main__":
    main()
