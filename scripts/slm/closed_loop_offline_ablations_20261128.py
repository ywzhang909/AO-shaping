"""闭环候选离线消融：信赖域扫描与两类消融（只读，不接触设备）。

上一轮逐轮归因已量到：生产历史目标（未归一化 ``(1-corr)+rel_l2``）的梯度被窗口
绝对强度支配 789–1931 倍，6 轮候选在验收口径下全部比起点更差。本脚本回答两个
后续问题，全部输入都是已落盘的 ``npz`` / ``json``，不 import 相机或 SLM 驱动，
不申请 ``DeviceLock``，也不写回任何原始数据：

* **E0 自检**：用 ``legacy`` 口径 + ``promoted_0015`` + 起点 ``sample_0014`` 跑
  60 步，``best_loss`` 必须等于 1517.83（相对误差 ``<= 1e-6``）。对不上说明网格、
  超参或口径任一错位，直接退出 1。
* **E1 信赖域扫描**：6 个 ``(checkpoint, 起点)`` 组合 ×
  ``max_step_rad ∈ {0.05, 0.10, 0.20, 0.35}``，用与验收同口径的 ``production``
  损失各跑 60 步，记录 ``init_score`` / ``cand_score`` / ``gain`` / 步长与预测窗口量，
  并给出选型建议。
* **E2 固定检查点消融**：只加载种子检查点一个 ``forward``，同样 6 个起点、
  ``max_step_rad=0.35``，与 E1 同一取值逐轮并列。
* **E3 冻结 radiometry 消融**：保持各 ``promoted_*`` 检查点的形状参数，把
  ``gain`` / ``background`` / ``bias_counts`` 钉在种子值，其余同 E1。
* **E4 bias=0 消融**：同 6 个组合、``max_step_rad=0.35``，但显式传 ``bias=0.0``
  抑制 :func:`forward_bias` 的自动取值，与 E1 的 0.35 档逐轮并排；另记录模型侧
  自动偏置与实测帧本底的对照事实。

三个口径：

* ``legacy``：``pred = forward.predict(phase, exposure_ms=0.05)``，
  ``loss = (1-pearson(pred, TARGET)) + ||pred-TARGET|| / ||TARGET||``。
* ``production``：优先直接调用
  :func:`ao_shaping.gui.slm.closed_loop_shaping.refine_phase`；其签名不含 ``bias``
  时回退到本地同式内核，并在报告里标注 ``fallback``。
* 验收打分：``score_from_metrics(compare_to_target(prediction, TARGET))``，与
  ``measured_score`` 同尺，任何相位都用它评价。

用法::

    python scripts/slm/closed_loop_offline_ablations_20261128.py
    python scripts/slm/closed_loop_offline_ablations_20261128.py --out <json>
    python scripts/slm/closed_loop_offline_ablations_20261128.py --self-test
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)
from ao_shaping.gui.slm.closed_loop_shaping import (
    analysis_grid,
    compare_to_target,
    forward_bias,
    measured_frame_bias,
    refine_phase,
    sample_on_grid,
    score_from_metrics,
    target_field,
)

# --------------------------------------------------------------------------- #
# 与生产闭环一致的常量：改动任何一个都会让 E0 对不上 1517.83
# --------------------------------------------------------------------------- #

SESSION_RUN = ROOT / "data/debug/closed_loop_timing_20261128_fix_validation"
SESSION = SESSION_RUN / "session"
SEED = ROOT / "data/debug/slm_transfer/ab_session_20261124/refit_forward/frozen_parameters.json"
DEFAULT_OUT = (
    ROOT / "report/shape_trials/closed_loop_offline_ablations_20261128/ablations.json"
)

CENTRE_XY = (1228.0, 1107.0)
SPAN = 4
HALF_WIDTH = 2.0
HALF_HEIGHT = 2.0
EXPOSURE_MS = 0.05
LR = 0.02
ITERATIONS = 60
PHASE_RMS_CAP = 1.2
MAX_STEP_RAD = 0.35

# 轮次 ↔ 文件：r02 用 promoted_0015 + 起点 sample_0014；
# r03–r07 全部用各自 promoted_001N + 起点 sample_0015（r02 之后 5 轮全被拒）。
ROUNDS: tuple[tuple[int, str, str], ...] = (
    (2, "promoted_0015", "sample_0014"),
    (3, "promoted_0016", "sample_0015"),
    (4, "promoted_0017", "sample_0015"),
    (5, "promoted_0018", "sample_0015"),
    (6, "promoted_0019", "sample_0015"),
    (7, "promoted_0020", "sample_0015"),
)

SWEEP_STEPS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35)
E0_EXPECTED_BEST_LOSS = 1517.83
E0_REL_TOL = 1e-6

XY = analysis_grid(CENTRE_XY, SPAN)
TARGET = target_field(
    XY, centre_xy=CENTRE_XY, half_width=HALF_WIDTH, half_height=HALF_HEIGHT
)
TARGET_F32 = torch.tensor(TARGET.astype(np.float32))

PRODUCTION_PATH = (
    "refine_phase" if "bias" in inspect.signature(refine_phase).parameters else "fallback"
)


# --------------------------------------------------------------------------- #
# 三个口径的纯函数内核（自检也用它们，不依赖 forward）
# --------------------------------------------------------------------------- #


def _pearson(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    pc = p - p.mean()
    tc = t - t.mean()
    denom = (torch.linalg.norm(pc) * torch.linalg.norm(tc)).clamp_min(1e-9)
    return (pc * tc).sum() / denom


def legacy_loss_from_prediction(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """历史生产口径：``(1-corr) + ||pred-target||/||target||``，不减偏置、不归一化。"""
    return (1.0 - _pearson(pred, target)) + torch.linalg.norm(
        pred - target
    ) / torch.linalg.norm(target)


def production_loss_from_prediction(
    pred: torch.Tensor, target: torch.Tensor, bias: float
) -> torch.Tensor:
    """验收同口径：减偏置、夹 0，两侧各自均值归一后再算两项。

    ``mean(field)`` 近乎 0 时没有可用梯度，按最坏分数 ``2.0`` 记。
    """
    field = torch.clamp_min(pred - float(bias), 0.0)
    mean_field = float(field.detach().mean())
    if mean_field <= 1e-12:
        return torch.full((), 2.0, dtype=pred.dtype, device=pred.device)
    field_n = field / field.mean()
    target_n = target / target.mean()
    rel_l2 = torch.linalg.norm(field_n - target_n) / torch.linalg.norm(target_n)
    return (1.0 - _pearson(field, target)) + rel_l2


def _squeeze_grid(value: Any) -> np.ndarray:
    out = np.asarray(value)
    while out.ndim > 2:
        out = out[0]
    if out.shape != TARGET.shape:
        raise ValueError(
            f"prediction grid {out.shape} != target grid {TARGET.shape}; "
            "analysis_grid span 与检查点必须一致"
        )
    return out


def _predict_grid(forward: FrozenDefocusForward, phase: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        pred = forward.predict(
            torch.tensor(np.asarray(phase, dtype=np.float32)),
            exposure_ms=EXPOSURE_MS,
        )
    return _squeeze_grid(pred)


def score_phase(forward: FrozenDefocusForward, phase: np.ndarray) -> float:
    """验收打分：与 ``measured_score`` 同尺，越低越好。"""
    return float(
        score_from_metrics(compare_to_target(_predict_grid(forward, phase), TARGET))
    )


def _phase_of(name: str) -> np.ndarray:
    with np.load(SESSION / f"{name}.npz") as data:
        return np.asarray(data["model_phase"], dtype=np.float32)


_FORWARD_CACHE: dict[str, FrozenDefocusForward] = {}


def _forward_of(checkpoint: str | Path) -> FrozenDefocusForward:
    key = str(checkpoint)
    if key not in _FORWARD_CACHE:
        _FORWARD_CACHE[key] = FrozenDefocusForward(
            load_frozen_parameters(checkpoint), XY, device="cpu"
        )
    return _FORWARD_CACHE[key]


# --------------------------------------------------------------------------- #
# 优化循环：``legacy`` 用本地内核；``production`` 优先直接调 refine_phase
# --------------------------------------------------------------------------- #


def _trust_region(init: np.ndarray, max_step_rad: float) -> tuple[torch.Tensor, torch.Tensor]:
    start = torch.tensor(np.asarray(init, dtype=np.float32))
    raw = torch.zeros_like(start, requires_grad=True)
    return start, raw


def _step_from_raw(
    raw: torch.Tensor, max_step_rad: float
) -> tuple[torch.Tensor, float]:
    delta = float(max_step_rad) * torch.tanh(raw / float(max_step_rad))
    rms = torch.sqrt((delta * delta).mean().clamp_min(1e-12))
    cap = torch.as_tensor(float(PHASE_RMS_CAP), dtype=delta.dtype)
    delta = delta * torch.clamp(cap / rms, max=1.0)
    return delta, float(torch.sqrt((delta * delta).mean().detach()))


def _optimise(
    forward: FrozenDefocusForward,
    init: np.ndarray,
    *,
    max_step_rad: float,
    loss_of: Callable[[torch.Tensor], torch.Tensor],
) -> dict[str, Any]:
    """``max_step_rad * tanh`` 信赖域 + 全局 RMS 上限，60 步，取 loss 最小的相位。"""
    start, raw = _trust_region(init, max_step_rad)
    optimiser = torch.optim.Adam([raw], lr=LR)
    best_loss = float("inf")
    best_phase = start.detach().clone()
    for _ in range(ITERATIONS):
        delta, _ = _step_from_raw(raw, max_step_rad)
        phase = start + delta
        loss = loss_of(phase)
        value = float(loss.detach())
        if value < best_loss:
            best_loss = value
            best_phase = phase.detach().clone()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    step = (best_phase - start).detach().numpy()
    return {
        "best_phase": best_phase.detach().numpy(),
        "best_loss": best_loss,
        "step_rms": float(np.sqrt((step * step).mean())),
        "step_max": float(np.abs(step).max()),
    }


def _legacy_loss_of(forward: FrozenDefocusForward) -> Callable[[torch.Tensor], torch.Tensor]:
    def loss_of(phase: torch.Tensor) -> torch.Tensor:
        prediction = forward.predict(phase, exposure_ms=EXPOSURE_MS)
        while prediction.ndim > 2:
            prediction = prediction[0]
        return legacy_loss_from_prediction(prediction, TARGET_F32)

    return loss_of


def _fallback_production_loss_of(
    forward: FrozenDefocusForward, bias: float | None = None
) -> Callable[[torch.Tensor], torch.Tensor]:
    if bias is None:
        bias = forward_bias(forward, EXPOSURE_MS)

    def loss_of(phase: torch.Tensor) -> torch.Tensor:
        prediction = forward.predict(phase, exposure_ms=EXPOSURE_MS)
        while prediction.ndim > 2:
            prediction = prediction[0]
        return production_loss_from_prediction(prediction, TARGET_F32, bias)

    return loss_of


_PROPOSAL_PHASE_ATTRS = ("best_phase", "phase")
_PROPOSAL_LOSS_ATTRS = ("best_loss", "predicted_score")


def _proposal_value(proposal: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        if hasattr(proposal, name):
            return getattr(proposal, name)
    raise AttributeError(f"PhaseProposal 缺字段 {names}")


def _run_optimisation(
    forward: FrozenDefocusForward,
    init: np.ndarray,
    max_step_rad: float,
    *,
    bias_override: float | None = None,
) -> dict[str, Any]:
    """``production`` 口径跑 60 步；返回 ``best_phase`` / ``best_loss`` / 步长。

    ``bias_override`` 非 ``None`` 时显式传给 ``refine_phase``（E4 用 ``0.0``
    抑制 ``forward_bias`` 自动取值）；``None`` 即沿用生产行为。
    """
    if PRODUCTION_PATH == "refine_phase":
        kwargs: dict[str, Any] = {}
        if bias_override is not None:
            kwargs["bias"] = float(bias_override)
        proposal = refine_phase(
            forward,
            TARGET,
            init,
            iterations=ITERATIONS,
            lr=LR,
            max_step_rad=max_step_rad,
            phase_rms_cap=PHASE_RMS_CAP,
            exposure_ms=EXPOSURE_MS,
            device="cpu",
            **kwargs,
        )
        best_phase = np.asarray(
            _proposal_value(proposal, _PROPOSAL_PHASE_ATTRS), dtype=np.float32
        )
        best_loss = float(_proposal_value(proposal, _PROPOSAL_LOSS_ATTRS))
    else:  # pragma: no cover - 仅当生产 refine_phase 被回退时
        result = _optimise(
            forward,
            init,
            max_step_rad=max_step_rad,
            loss_of=_fallback_production_loss_of(forward, bias_override),
        )
        best_phase = np.asarray(result["best_phase"], dtype=np.float32)
        best_loss = float(result["best_loss"])
    step = best_phase.astype(np.float64) - np.asarray(init, dtype=np.float64)
    return {
        "best_phase": best_phase,
        "best_loss": best_loss,
        "step_rms": float(np.sqrt((step * step).mean())),
        "step_max": float(np.abs(step).max()),
    }


# --------------------------------------------------------------------------- #
# 表格格式
# --------------------------------------------------------------------------- #


def _num(value: float | None, width: int = 10, digits: int = 4) -> str:
    if value is None:
        return f"{'-':>{width}}"
    return f"{value:>{width}.{digits}f}"


E1_HEADER = (
    f"{'step':>6}  {'round':>5}  {'init_score':>10}  {'cand_score':>10}"
    f"  {'gain':>10}  {'step_rms':>10}  {'step_max':>10}  {'best_loss':>10}"
    f"  {'win_sum':>10}  {'win_peak':>10}  {'secs':>8}  {'gain/rad':>10}"
)


def _print_e1_row(row: dict[str, Any]) -> None:
    print(
        f"{row['max_step_rad']:>6.2f}  {'r' + str(row['round']).zfill(2):>5}"
        f"  {_num(row['init_score'])}  {_num(row['cand_score'])}"
        f"  {_num(row['gain'])}  {_num(row['step_rms'])}  {_num(row['step_max'])}"
        f"  {_num(row['best_loss'])}  {_num(row['predicted_window_sum'])}"
        f"  {_num(row['predicted_window_peak'])}  {_num(row['wall_seconds'], 8)}"
        f"  {_num(row['gain_per_rad'])}"
    )


def _evaluate(
    forward: FrozenDefocusForward,
    round_index: int,
    checkpoint: str,
    init_name: str,
    max_step_rad: float,
    *,
    bias_override: float | None = None,
) -> dict[str, Any]:
    init = _phase_of(init_name)
    init_score = score_phase(forward, init)
    started = time.perf_counter()
    optimised = _run_optimisation(
        forward, init, max_step_rad, bias_override=bias_override
    )
    wall_seconds = time.perf_counter() - started
    best_phase = optimised["best_phase"]
    cand_score = score_phase(forward, best_phase)
    prediction = _predict_grid(forward, best_phase)
    step_rms = float(optimised["step_rms"])
    gain = float(init_score - cand_score)
    return {
        "round": round_index,
        "checkpoint": checkpoint,
        "init": init_name,
        "max_step_rad": float(max_step_rad),
        "bias_override": None if bias_override is None else float(bias_override),
        "init_score": float(init_score),
        "cand_score": float(cand_score),
        "gain": gain,
        "step_rms": step_rms,
        "step_max": float(optimised["step_max"]),
        "best_loss": float(optimised["best_loss"]),
        "predicted_window_sum": float(np.asarray(prediction).sum()),
        "predicted_window_peak": float(np.asarray(prediction).max()),
        "wall_seconds": float(wall_seconds),
        "gain_per_rad": float(gain / step_rms) if step_rms > 0.0 else None,
    }


# --------------------------------------------------------------------------- #
# 实验段
# --------------------------------------------------------------------------- #


def section_e0() -> dict[str, Any]:
    """E0：复现 r02 的历史生产 best_loss，对不上即停。"""
    forward = _forward_of(SESSION / "promoted_0015")
    init = _phase_of("sample_0014")
    started = time.perf_counter()
    result = _optimise(
        forward, init, max_step_rad=MAX_STEP_RAD, loss_of=_legacy_loss_of(forward)
    )
    wall_seconds = time.perf_counter() - started
    best_loss = float(result["best_loss"])
    rel_error = abs(best_loss - E0_EXPECTED_BEST_LOSS) / E0_EXPECTED_BEST_LOSS
    passed = rel_error <= E0_REL_TOL
    print("== E0 自检（legacy 口径，promoted_0015 + sample_0014，60 步）==")
    print(
        f"  best_loss = {best_loss:.6f}   期望 = {E0_EXPECTED_BEST_LOSS:.6f}"
        f"   相对误差 = {rel_error:.3e}   {'通过' if passed else '不通过'}"
    )
    return {
        "expected_best_loss": E0_EXPECTED_BEST_LOSS,
        "measured_best_loss": best_loss,
        "rel_error": float(rel_error),
        "passed": bool(passed),
        "objective": "legacy",
        "checkpoint": "promoted_0015",
        "init": "sample_0014",
        "wall_seconds": float(wall_seconds),
    }


def section_e1() -> list[dict[str, Any]]:
    """E1：6 个组合 × 4 个 max_step_rad，production 口径。"""
    print()
    print("== E1 信赖域扫描（production 口径，60 步）==")
    print(E1_HEADER)
    rows: list[dict[str, Any]] = []
    for max_step_rad in SWEEP_STEPS:
        for round_index, checkpoint, init_name in ROUNDS:
            forward = _forward_of(SESSION / checkpoint)
            row = _evaluate(forward, round_index, checkpoint, init_name, max_step_rad)
            rows.append(row)
            _print_e1_row(row)
        print("-" * len(E1_HEADER))
    return rows


def _select_step(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """全部 6 轮 ``gain > 0`` 的取值里选 ``min(gain)`` 最大者，并列取较小步长。"""
    summary: list[dict[str, Any]] = []
    for max_step_rad in SWEEP_STEPS:
        group = [row for row in rows if row["max_step_rad"] == max_step_rad]
        gains = [row["gain"] for row in group]
        step_rms = [row["step_rms"] for row in group]
        summary.append(
            {
                "max_step_rad": float(max_step_rad),
                "min_gain": float(min(gains)),
                "mean_gain": float(np.mean(gains)),
                "all_positive": bool(all(gain > 0.0 for gain in gains)),
                "mean_step_rms": float(np.mean(step_rms)),
            }
        )
    eligible = [item for item in summary if item["all_positive"]]
    best = None
    ties: list[float] = []
    if eligible:
        top = max(item["min_gain"] for item in eligible)
        ties = [
            item["max_step_rad"]
            for item in eligible
            if abs(item["min_gain"] - top) <= 1e-9
        ]
        best = min(
            (item for item in eligible if item["max_step_rad"] in ties),
            key=lambda item: item["mean_step_rms"],
        )
    return {"per_step": summary, "eligible": eligible, "best": best, "ties": ties}


def section_e2(e1_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """E2：只加载种子检查点，同样 6 个起点、max_step_rad=0.35。"""
    print()
    print("== E2 固定检查点消融（种子 forward，max_step_rad=0.35，production 口径）==")
    print(
        f"{'round':>5}  {'init_score':>10}  {'cand_score':>10}  {'gain':>10}"
        f"  {'step_rms':>10}  {'step_max':>10}  {'best_loss':>10}  {'secs':>8}"
    )
    forward = _forward_of(SEED)
    rows: list[dict[str, Any]] = []
    for round_index, _checkpoint, init_name in ROUNDS:
        row = _evaluate(forward, round_index, "seed", init_name, MAX_STEP_RAD)
        rows.append(row)
        print(
            f"{'r' + str(round_index).zfill(2):>5}  {_num(row['init_score'])}"
            f"  {_num(row['cand_score'])}  {_num(row['gain'])}"
            f"  {_num(row['step_rms'])}  {_num(row['step_max'])}"
            f"  {_num(row['best_loss'])}  {_num(row['wall_seconds'], 8)}"
        )
    return rows


def section_e3() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """E3：形状参数保留、radiometry 钉在种子值。"""
    seed_params = load_frozen_parameters(SEED)
    print()
    print("== E3 冻结 radiometry 消融（max_step_rad=0.35，production 口径）==")
    print(
        f"{'checkpoint':>13}  {'field':>12}  {'original':>12}  {'seed':>12}"
    )
    radiometry: list[dict[str, Any]] = []
    forwards: list[tuple[int, str, str, FrozenDefocusForward]] = []
    for round_index, checkpoint, init_name in ROUNDS:
        checkpoint_forward = _forward_of(SESSION / checkpoint)
        params = checkpoint_forward.params
        pinned = dataclasses.replace(
            params,
            gain=float(seed_params.gain),
            background=float(seed_params.background),
            bias_counts=float(seed_params.bias_counts),
        )
        pinned_forward = FrozenDefocusForward(pinned, XY, device="cpu")
        forwards.append((round_index, checkpoint, init_name, pinned_forward))
        entry: dict[str, Any] = {"round": round_index, "checkpoint": checkpoint}
        for field in ("gain", "background", "bias_counts"):
            original = float(getattr(params, field))
            seed_value = float(getattr(seed_params, field))
            entry[field] = {"original": original, "seed": seed_value}
            print(
                f"{checkpoint:>13}  {field:>12}  {original:>12.4f}  {seed_value:>12.4f}"
            )
        radiometry.append(entry)

    print()
    print(
        f"{'round':>5}  {'init_score':>10}  {'cand_score':>10}  {'gain':>10}"
        f"  {'step_rms':>10}  {'step_max':>10}  {'best_loss':>10}  {'secs':>8}"
    )
    rows: list[dict[str, Any]] = []
    for round_index, checkpoint, init_name, pinned_forward in forwards:
        row = _evaluate(
            pinned_forward, round_index, checkpoint, init_name, MAX_STEP_RAD
        )
        rows.append(row)
        print(
            f"{'r' + str(round_index).zfill(2):>5}  {_num(row['init_score'])}"
            f"  {_num(row['cand_score'])}  {_num(row['gain'])}"
            f"  {_num(row['step_rms'])}  {_num(row['step_max'])}"
            f"  {_num(row['best_loss'])}  {_num(row['wall_seconds'], 8)}"
        )
    return rows, radiometry


def _radiometry_facts() -> dict[str, Any]:
    """E4 对照事实：模型侧自动偏置与实测帧本底（纯 numpy，无新前向）。"""
    checkpoints: list[dict[str, Any]] = []
    for round_index, checkpoint, init_name in ROUNDS:
        forward = _forward_of(SESSION / checkpoint)
        phase = _phase_of(init_name)
        field = _predict_grid(forward, phase)
        field_mean = float(np.asarray(field).mean())
        bias_auto = float(forward_bias(forward, EXPOSURE_MS))
        checkpoints.append(
            {
                "round": round_index,
                "checkpoint": checkpoint,
                "init": init_name,
                "bias_auto": bias_auto,
                "field_mean": field_mean,
                "bias_over_field_mean": (
                    float(bias_auto / field_mean) if field_mean > 0.0 else None
                ),
            }
        )

    frames: list[dict[str, Any]] = []
    for index in range(14, 21):
        name = f"sample_00{index}"
        with np.load(SESSION / f"{name}.npz") as data:
            frame = np.asarray(data["raw_frames"][0], dtype=np.float64)
        window = sample_on_grid(frame, XY)
        frames.append(
            {
                "file": name,
                "measured_frame_bias": float(measured_frame_bias(frame)),
                "frame_max": float(frame.max()),
                "zero_pixel_fraction": float((frame == 0.0).mean()),
                "window_mean": float(np.asarray(window).mean()),
            }
        )

    print()
    print("  E4 对照事实 1：模型侧自动偏置 vs 同一预测场均值（预测场取该轮起点相位）")
    print(f"  {'round':>5}  {'checkpoint':>13}  {'bias_auto':>12}  {'field_mean':>12}  {'bias/mean':>10}")
    for item in checkpoints:
        print(
            f"  {'r' + str(item['round']).zfill(2):>5}  {item['checkpoint']:>13}"
            f"  {_num(item['bias_auto'], 12)}  {_num(item['field_mean'], 12)}"
            f"  {_num(item['bias_over_field_mean'], 10)}"
        )
    print("  E4 对照事实 2：实测帧侧本底（整帧中位数）与帧统计")
    print(
        f"  {'file':>12}  {'frame_bias':>12}  {'frame_max':>10}"
        f"  {'zero_frac':>10}  {'window_mean':>12}"
    )
    for item in frames:
        print(
            f"  {item['file']:>12}  {_num(item['measured_frame_bias'], 12)}"
            f"  {_num(item['frame_max'], 10)}  {_num(item['zero_pixel_fraction'], 10)}"
            f"  {_num(item['window_mean'], 12)}"
        )
    return {"checkpoints": checkpoints, "frames": frames}


def section_e4(e1_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """E4：同口径、``bias=0.0`` 显式覆盖，与 E1 的 0.35 档逐轮并排。"""
    print()
    print("== E4 bias=0 消融（同 production 口径，max_step_rad=0.35）==")
    auto_bias = {
        row["round"]: float(forward_bias(_forward_of(SESSION / row["checkpoint"]), EXPOSURE_MS))
        for row in e1_rows
    }
    rows: list[dict[str, Any]] = []
    for round_index, checkpoint, init_name in ROUNDS:
        forward = _forward_of(SESSION / checkpoint)
        row = _evaluate(
            forward, round_index, checkpoint, init_name, MAX_STEP_RAD, bias_override=0.0
        )
        row["bias_used_auto"] = auto_bias[round_index]
        rows.append(row)

    baseline = {row["round"]: row for row in e1_rows if row["max_step_rad"] == MAX_STEP_RAD}
    print(
        f"{'round':>5}  {'E1_cand_score':>13}  {'E4_cand_score':>13}"
        f"  {'delta':>10}  {'E1_step_rms':>11}  {'E4_step_rms':>11}"
    )
    deltas: list[float] = []
    for row in rows:
        base = baseline[row["round"]]
        delta = float(row["cand_score"] - base["cand_score"])
        deltas.append(delta)
        print(
            f"{'r' + str(row['round']).zfill(2):>5}  {_num(base['cand_score'], 13)}"
            f"  {_num(row['cand_score'], 13)}  {delta:>10.4f}"
            f"  {_num(base['step_rms'], 11)}  {_num(row['step_rms'], 11)}"
        )
    facts = _radiometry_facts()
    print(
        f"  E4 结论：6 轮 cand_score 相对 E1(0.35) 的差为 "
        f"{[round(value, 4) for value in deltas]}，均值 {np.mean(deltas):+.4f}，"
        f"为正 {sum(1 for value in deltas if value > 0)}/6 轮。"
    )
    return rows, facts


def _compare_rows(
    baseline: list[dict[str, Any]], variant: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    base_by_round = {row["round"]: row for row in baseline}
    out: list[dict[str, Any]] = []
    for row in variant:
        base = base_by_round[row["round"]]
        out.append(
            {
                "round": row["round"],
                "gain_delta": float(row["gain"] - base["gain"]),
                "cand_score_delta": float(row["cand_score"] - base["cand_score"]),
                "step_rms_delta": float(row["step_rms"] - base["step_rms"]),
            }
        )
    return out


def _git_head() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


# --------------------------------------------------------------------------- #
# 自检（不读会话数据）
# --------------------------------------------------------------------------- #


def self_test() -> int:
    assert TARGET.shape == (5, 5), TARGET.shape
    assert abs(float(TARGET.sum()) - 9.0) < 1e-12, float(TARGET.sum())

    perfect = float(score_from_metrics(compare_to_target(TARGET, TARGET)))
    assert perfect < 1e-9, perfect

    # 合成张量：目标掩膜的平滑版本，避免常数场退化分支。
    pred = torch.tensor(
        [[1.0, 2.0, 3.0, 2.0, 1.0],
         [2.0, 4.0, 5.0, 4.0, 2.0],
         [3.0, 5.0, 6.0, 5.0, 3.0],
         [2.0, 4.0, 5.0, 4.0, 2.0],
         [1.0, 2.0, 3.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    target = torch.as_tensor(TARGET.astype(np.float32))
    # 偏置取 0：production 口径只对「减偏置后的场」的绝对量级不敏感。
    production_base = float(production_loss_from_prediction(pred, target, 0.0))
    production_scaled = float(production_loss_from_prediction(pred * 7.0, target, 0.0))
    assert abs(production_scaled - production_base) < 1e-6, (
        production_scaled,
        production_base,
    )
    legacy_base = float(legacy_loss_from_prediction(pred, target))
    legacy_scaled = float(legacy_loss_from_prediction(pred * 7.0, target))
    assert legacy_scaled - legacy_base > 1.0, (legacy_scaled, legacy_base)

    print(
        "self-test: 全部通过（TARGET 5×5 且和 9、完美匹配 0 分、"
        "production 口径对整体 7 倍缩放不变、legacy 口径随缩放显著变大）"
    )
    return 0


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def _conclusions(
    selection: dict[str, Any],
    e1_rows: list[dict[str, Any]],
    e2_rows: list[dict[str, Any]],
    e3_rows: list[dict[str, Any]],
) -> list[str]:
    baseline = [row for row in e1_rows if row["max_step_rad"] == MAX_STEP_RAD]
    best = selection["best"]
    if best is None:
        first = "E1 选型：没有任何取值让 6 轮 gain 全为正。"
    else:
        ties = selection["ties"]
        tie_note = (
            f"min(gain) 并列的取值 {ties}，取 mean step_rms 最小者。"
            if len(ties) > 1
            else "无并列。"
        )
        first = (
            f"E1 选型：max_step_rad={best['max_step_rad']:.2f}，"
            f"6 轮 gain 全为正，min(gain)={best['min_gain']:.4f}，"
            f"mean(gain)={best['mean_gain']:.4f}，"
            f"mean(step_rms)={best['mean_step_rms']:.4f}。{tie_note}"
        )
    e2_delta = _compare_rows(baseline, e2_rows)
    e3_delta = _compare_rows(baseline, e3_rows)
    e2_text = (
        "E2 与 E1(max_step_rad=0.35) 的差：逐轮 gain 差 "
        f"{[round(item['gain_delta'], 4) for item in e2_delta]}，"
        f"均值 {np.mean([item['gain_delta'] for item in e2_delta]):+.4f}；"
        "逐轮 cand_score 差 "
        f"{[round(item['cand_score_delta'], 4) for item in e2_delta]}。"
    )
    e3_text = (
        "E3 与 E1(max_step_rad=0.35) 的差：逐轮 gain 差 "
        f"{[round(item['gain_delta'], 4) for item in e3_delta]}，"
        f"均值 {np.mean([item['gain_delta'] for item in e3_delta]):+.4f}；"
        "逐轮 cand_score 差 "
        f"{[round(item['cand_score_delta'], 4) for item in e3_delta]}。"
    )
    return [first, e2_text, e3_text]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--self-test", action="store_true", help="只跑离线不变量检查，不读会话数据"
    )
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(self_test())

    torch.set_num_threads(int(args.threads))
    print(f"session        {SESSION_RUN.relative_to(ROOT)}")
    print(f"seed           {SEED.relative_to(ROOT)}")
    print(f"production_path {PRODUCTION_PATH}")
    print(f"目标 {TARGET.astype(int).tolist()}  中心 {CENTRE_XY}  span {SPAN}")
    print()

    e0 = section_e0()
    if not e0["passed"]:
        print("E0 未通过：网格 / 超参 / 口径至少一处与生产不一致，停止。")
        raise SystemExit(1)
    ablations_started = time.perf_counter()

    e1_rows = section_e1()
    selection = _select_step(e1_rows)
    e2_rows = section_e2(e1_rows)
    e3_rows, radiometry = section_e3()
    e4_rows, e4_facts = section_e4(e1_rows)
    elapsed = time.perf_counter() - ablations_started

    print()
    print(f"== 运行时长 E1+E2+E3+E4：{elapsed:.1f} s ==")
    print()
    print("== 结论 ==")
    for line in _conclusions(selection, e1_rows, e2_rows, e3_rows):
        print(f"  {line}")

    payload: dict[str, Any] = {
        "schema": "closed_loop_offline_ablations/1",
        "git_head": _git_head(),
        "production_path": PRODUCTION_PATH,
        "score_ruler": {
            "gain": (
                "init_score 与 cand_score 都用 score_from_metrics(compare_to_target(field)) "
                "（bias=0，与实测 measured_frame_bias=0 同式）；gain = init_score - cand_score"
            ),
            "cand_score_vs_best_loss": (
                "cand_score 是同一候选相位的无偏置分数；best_loss 是生产目标"
                "（含 forward_bias）的取值，即 predicted_score。两者可差 0.09 量级，"
                "不可混用（见 E4：目标换 bias 只改落点 0.0009-0.0101）"
            ),
        },
        "grid": {
            "centre_xy": [CENTRE_XY[0], CENTRE_XY[1]],
            "span": SPAN,
            "shape": [int(v) for v in TARGET.shape],
        },
        "target": {
            "half_width": HALF_WIDTH,
            "half_height": HALF_HEIGHT,
            "inside": int(TARGET.sum()),
            "samples": int(TARGET.size),
        },
        "hyper": {
            "exposure_ms": EXPOSURE_MS,
            "lr": LR,
            "iterations": ITERATIONS,
            "phase_rms_cap": PHASE_RMS_CAP,
            "sweep_max_step_rad": list(SWEEP_STEPS),
            "ablation_max_step_rad": MAX_STEP_RAD,
        },
        "e0_selfcheck": e0,
        "e1_sweep": {
            "rows": e1_rows,
            "selection": selection,
        },
        "e2_fixed_checkpoint": {
            "rows": e2_rows,
            "vs_e1_max_step_rad_0_35": _compare_rows(
                [row for row in e1_rows if row["max_step_rad"] == MAX_STEP_RAD], e2_rows
            ),
        },
        "e3_frozen_radiometry": {
            "rows": e3_rows,
            "radiometry": radiometry,
            "vs_e1_max_step_rad_0_35": _compare_rows(
                [row for row in e1_rows if row["max_step_rad"] == MAX_STEP_RAD], e3_rows
            ),
        },
        "e4_bias_zero": {
            "max_step_rad": MAX_STEP_RAD,
            "bias_override": 0.0,
            "rows": e4_rows,
            "vs_e1_max_step_rad_0_35": _compare_rows(
                [row for row in e1_rows if row["max_step_rad"] == MAX_STEP_RAD], e4_rows
            ),
            "facts": e4_facts,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print()
    print(f"JSON  {args.out}")


if __name__ == "__main__":
    main()
