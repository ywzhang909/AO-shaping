"""闭环逐轮归因：r02 为何实测最优、r03–r07 为何不再改善（只读离线）。

全部输入都在 ``data/debug`` 下已落盘的会话产物里，不 import 相机/SLM 模块、
不申请 ``DeviceLock``、不写回任何原始数据。

三件事按顺序复现，任一条对不上就直接判「口径不一致」而不是解释：

1. **实测分数可复现**：用 ``sample_XXXX.npz`` 的 ``raw_frames`` 过
   ``sample_on_grid`` + ``compare_to_target`` + ``score_from_metrics``，逐位对上
   ``rounds.jsonl`` 的 ``measured_score``（``< 1e-9``）。对上说明本脚本的网格、
   目标与生产闭环是同一个尺子。
2. **候选生成可复现**：用 ``promoted_*`` 检查点 + 上一轮相位重放
   ``refine_phase`` 的目标函数与信赖域，输出应与 ``rounds.jsonl`` 的
   ``predicted_score``（= ``best_loss``）一致。
3. **目标函数量纲审计**：在生产目标 ``(1 - correlation) + relative_l2`` 上分别
   取两项的数值与梯度范数，再与「先按均值归一化」的同一目标对照。两者的比值
   决定优化方向被哪一项支配，也决定候选是「整形」还是「压低窗口绝对强度」。

另附两列诊断量：每轮候选相对在位相位的相位 RMS / 逐像素最大步长（看信赖域是否
饱和），以及 2026-11-24 采集里同相位重复帧的分数组内标准差（单帧分数噪声底，
用于判断轮间差异是否可分辨）。

用法::

    python scripts/slm/attribute_closed_loop_rounds_20261128.py
    python scripts/slm/attribute_closed_loop_rounds_20261128.py --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
    sample_on_grid,
    score_from_metrics,
    target_field,
    window_fraction,
)

SESSION_RUN = ROOT / "data/debug/closed_loop_timing_20261128_fix_validation"
SESSION = SESSION_RUN / "session"
NOISE_RUN = ROOT / "data/debug/slm_transfer/ab_session_20261124/capture"
DEFAULT_OUT = (
    ROOT
    / "report/shape_trials/closed_loop_r02_attribution_20261128/attribution.json"
)

CENTRE_XY = (1228.0, 1107.0)
SPAN = 4
HALF_WIDTH = 2.0
HALF_HEIGHT = 2.0
EXPOSURE_MS = 0.05

# 与 ``ClosedLoopConfig`` 默认值一致；重放时不得改动，否则复现不上生产值。
MAX_STEP_RAD = 0.35
PHASE_RMS_CAP = 1.2
STEP_ITERATIONS = 60
LR = 0.02

XY = analysis_grid(CENTRE_XY, SPAN)
TARGET = target_field(
    XY, centre_xy=CENTRE_XY, half_width=HALF_WIDTH, half_height=HALF_HEIGHT
)


def _mean_normalised(a: torch.Tensor) -> torch.Tensor:
    return a / a.mean().clamp_min(1e-9)


def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean()
    b = b - b.mean()
    denom = (torch.linalg.norm(a) * torch.linalg.norm(b)).clamp_min(1e-9)
    return (a * b).sum() / denom


def _objective(
    forward: FrozenDefocusForward,
    phase: torch.Tensor,
    *,
    normalise: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 ``(pred, loss, one_minus_corr, rel_l2)``。

    ``normalise=True`` 时先把预测与目标各自除以均值再算两项 —— 这正是
    ``compare_to_target`` 打分时的口径；``refine_phase`` 的生产目标没有这一步。
    """
    pred = forward.predict(phase, exposure_ms=EXPOSURE_MS)
    while pred.ndim > 2:
        pred = pred[0]
    target = torch.tensor(TARGET.astype(np.float32))
    if normalise:
        pred = _mean_normalised(pred)
        target = _mean_normalised(target)
    one_minus_corr = 1.0 - _pearson(pred, target)
    rel_l2 = torch.linalg.norm(pred - target) / torch.linalg.norm(target).clamp_min(1e-9)
    return pred, one_minus_corr + rel_l2, one_minus_corr, rel_l2


def _predict_grid(
    forward: FrozenDefocusForward, phase: np.ndarray
) -> np.ndarray:
    with torch.no_grad():
        pred = forward.predict(
            torch.tensor(np.asarray(phase, dtype=np.float32)),
            exposure_ms=EXPOSURE_MS,
        )
    out = np.asarray(pred)
    while out.ndim > 2:
        out = out[0]
    return out


def _normalised_score(pred_grid: np.ndarray) -> float:
    """模型预测在**生产打分口径**下的分数，与 ``measured_score`` 同尺。"""
    return float(score_from_metrics(compare_to_target(pred_grid, TARGET)))


def _optimise(
    forward: FrozenDefocusForward,
    init: np.ndarray,
    *,
    normalise: bool,
    iterations: int = STEP_ITERATIONS,
) -> dict[str, Any]:
    """复刻 ``refine_phase``：``max_step_rad * tanh`` 信赖域 + 全局 RMS 上限。"""
    start = torch.tensor(np.asarray(init, dtype=np.float32))
    raw = torch.zeros_like(start, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=LR)
    best_loss = float("inf")
    best_phase = start.detach().clone()
    for _ in range(int(iterations)):
        delta = MAX_STEP_RAD * torch.tanh(raw / MAX_STEP_RAD)
        rms = torch.sqrt((delta * delta).mean().clamp_min(1e-12))
        delta = delta * torch.clamp(
            torch.tensor(PHASE_RMS_CAP) / rms, max=1.0
        )
        phase = start + delta
        _, loss, one_minus_corr, rel_l2 = _objective(
            forward, phase, normalise=normalise
        )
        loss_value = float(loss.detach())
        if loss_value < best_loss:
            best_loss = loss_value
            best_phase = phase.detach().clone()
        opt.zero_grad()
        loss.backward()
        opt.step()
    step = (best_phase - start).numpy()
    return {
        "best_loss": best_loss,
        "best_phase": best_phase.numpy(),
        "delta_rms": float(np.sqrt((step * step).mean())),
        "delta_max": float(np.abs(step).max()),
    }


def _phase_of(name: str) -> np.ndarray:
    with np.load(SESSION / f"{name}.npz") as data:
        return np.asarray(data["model_phase"], dtype=np.float64)


def _frame_of(name: str) -> np.ndarray:
    with np.load(SESSION / f"{name}.npz") as data:
        return np.asarray(data["raw_frames"][0], dtype=np.float64)


def _forward_of(checkpoint: str) -> FrozenDefocusForward:
    return FrozenDefocusForward(
        load_frozen_parameters(SESSION / checkpoint), XY, device="cpu"
    )


def _load_rounds() -> list[dict[str, Any]]:
    text = (SESSION_RUN / "rounds.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _row_meta(name: str) -> dict[str, Any]:
    path = SESSION / f"{name}.row.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def section_measured(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """1) 实测分数逐位复现（文件与轮次的对应关系由 ``row.json`` 的 label 给出）。"""
    rows = []
    worst = 0.0
    for index in range(1, len(rounds)):
        name = f"sample_{13 + index:04d}"
        record = rounds[index]
        meta = _row_meta(name)
        frame = _frame_of(name)
        reproduced = float(
            score_from_metrics(compare_to_target(sample_on_grid(frame, XY), TARGET))
        )
        delta = reproduced - float(record["measured_score"])
        worst = max(worst, abs(delta))
        rows.append(
            {
                "round": record["round_index"],
                "file": name,
                "label": meta.get("label"),
                "split": meta.get("split"),
                "measured_score": float(record["measured_score"]),
                "reproduced": reproduced,
                "delta": delta,
                "phase_rms_vs_applied": None,
                "peak": float(frame.max()),
                "peak_over_total": float(frame.max() / frame.sum()),
                "window_fraction": float(window_fraction(frame, XY)),
            }
        )
    print("== 1. 实测分数复现 ==")
    print("  round file           label     measured  reproduced  delta      peak  peak/total  winfrac")
    for row in rows:
        print(
            f"  r{row['round']:02d}   {row['file']} {str(row['label']):9s}"
            f" {row['measured_score']:.4f}   {row['reproduced']:.4f}"
            f"   {row['delta']:+.2e}  {row['peak']:5.0f}  {row['peak_over_total'] * 1e5:8.3f}"
            f"  {row['window_fraction']:.5f}"
        )
    print(f"  最大偏差 {worst:.2e}（< 1e-9 即同尺）")
    return {"rows": rows, "max_abs_delta": worst}


def section_phases(measured: dict[str, Any], applied: str) -> None:
    """每轮候选相对**在位相位**的步长：看信赖域是否每轮都饱和。"""
    reference = _phase_of(applied)
    print()
    print(f"== 2. 候选步长（相对在位相位 {applied}，max_step_rad={MAX_STEP_RAD}） ==")
    for row in measured["rows"]:
        step = _phase_of(row["file"]) - reference
        row["phase_rms_vs_applied"] = float(np.sqrt((step * step).mean()))
        row["phase_max_vs_applied"] = float(np.abs(step).max())
        print(
            f"  r{row['round']:02d} {row['file']}: rms {row['phase_rms_vs_applied']:.4f}"
            f"  max {row['phase_max_vs_applied']:.4f}"
        )


def section_objective(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """3) 生产目标与其归一化版本：数值与梯度构成。"""
    print()
    print("== 3. 目标函数量纲（候选起点处） ==")
    out = []
    for step in steps:
        forward = _forward_of(step["checkpoint"])
        init = torch.tensor(
            np.asarray(_phase_of(step["init"]), dtype=np.float32), requires_grad=True
        )
        entry: dict[str, Any] = {
            "round": step["round"],
            "checkpoint": step["checkpoint"],
            "init": step["init"],
        }
        for tag, normalise in (("raw", False), ("mean_normalised", True)):
            _, loss, one_minus_corr, rel_l2 = _objective(
                forward, init, normalise=normalise
            )
            grad_corr = torch.autograd.grad(
                one_minus_corr, init, retain_graph=True
            )[0]
            grad_rel = torch.autograd.grad(rel_l2, init, retain_graph=True)[0]
            entry[tag] = {
                "loss": float(loss.detach()),
                "one_minus_corr": float(one_minus_corr.detach()),
                "rel_l2": float(rel_l2.detach()),
                "grad_norm_corr": float(grad_corr.norm()),
                "grad_norm_rel": float(grad_rel.norm()),
                "grad_ratio_rel_over_corr": float(
                    grad_rel.norm() / grad_corr.norm().clamp_min(1e-12)
                ),
            }
        out.append(entry)
        raw, norm = entry["raw"], entry["mean_normalised"]
        print(f"  r{step['round']:02d} ({step['checkpoint']}, init={step['init']})")
        for tag, values in (("生产(未归一化)", raw), ("均值归一化", norm)):
            print(
                f"    {tag:7s}: loss {values['loss']:9.2f}"
                f"  (1-corr) {values['one_minus_corr']:.4f}"
                f"  rel_l2 {values['rel_l2']:8.2f}"
                f"  |g_rel|/|g_corr| {values['grad_ratio_rel_over_corr']:8.1f}x"
            )
    return out


def section_candidates(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """4) 用两个目标各自生成候选，再用**生产打分口径**评价它们。"""
    print()
    print("== 4. 候选生成：生产目标 vs 均值归一化目标（60 步） ==")
    out = []
    for step in steps:
        forward = _forward_of(step["checkpoint"])
        init = _phase_of(step["init"])
        entry: dict[str, Any] = {
            "round": step["round"],
            "checkpoint": step["checkpoint"],
            "init": step["init"],
            "predicted_score_reported": step["predicted_score"],
        }
        init_score = _normalised_score(_predict_grid(forward, init))
        entry["init_normalised_score"] = init_score
        init_grid = _predict_grid(forward, init)
        entry["init_pred_window_sum"] = float(init_grid.sum())
        entry["init_pred_window_peak"] = float(init_grid.max())
        print(f"  r{step['round']:02d}: 起点自洽形状分 {init_score:.4f}"
              f"  预测窗口 sum/peak {entry['init_pred_window_sum']:.1f}"
              f"/{entry['init_pred_window_peak']:.1f}")
        for tag, normalise in (("raw", False), ("mean_normalised", True)):
            result = _optimise(forward, init, normalise=normalise)
            pred = _predict_grid(forward, result["best_phase"])
            score = _normalised_score(pred)
            entry[tag] = {
                "best_loss": result["best_loss"],
                "delta_rms": result["delta_rms"],
                "delta_max": result["delta_max"],
                "normalised_score": score,
                "better_than_init": score < init_score,
                "pred_window_sum": float(pred.sum()),
                "pred_window_peak": float(pred.max()),
            }
            note = ""
            if tag == "raw" and step["predicted_score"] is not None:
                note = f"  生产记录 {step['predicted_score']:.2f}"
                entry["raw"]["matches_reported"] = (
                    abs(result["best_loss"] - float(step["predicted_score"]))
                    <= 1e-3 * max(1.0, abs(float(step["predicted_score"])))
                )
            print(
                f"    {tag:15s}: loss {result['best_loss']:9.2f}"
                f"  步长 rms {result['delta_rms']:.4f} max {result['delta_max']:.4f}"
                f"  自洽形状分 {score:.4f}{note}"
            )
        out.append(entry)
    return out


def section_noise() -> dict[str, Any]:
    """5) 单帧分数噪声底：2026-11-24 采集里每个相位存了 3 帧。"""
    print()
    print("== 5. 单帧分数噪声底（同相位重复帧） ==")
    phases = []
    for path in sorted(NOISE_RUN.glob("sample_*.npz")):
        if path.stat().st_size <= 0:
            continue
        with np.load(path) as data:
            frames = np.asarray(data["raw_frames"])
        scores = [
            float(
                score_from_metrics(
                    compare_to_target(frame.astype(np.float64), TARGET)
                )
            )
            for frame in _sampled(frames)
        ]
        phases.append({"file": path.name, "frames": len(scores), "scores": scores})
    ss = 0.0
    dof = 0
    for phase in phases:
        values = np.asarray(phase["scores"], dtype=np.float64)
        phase["mean"] = float(values.mean())
        if values.size > 1:
            ss += float(((values - values.mean()) ** 2).sum())
            dof += values.size - 1
    pooled = float(np.sqrt(ss / dof)) if dof else float("nan")
    means = np.asarray([phase["mean"] for phase in phases], dtype=np.float64)
    print(f"  相位 {len(phases)} 个、每相位 3 帧；组内合并标准差 {pooled:.4f}（dof {dof}）")
    print(f"  3 帧平均后的标准误 {pooled / 3**0.5:.4f}")
    print(f"  相位均值的标准差 {float(means.std(ddof=1)):.4f}（跨相位真实差异 + 噪声）")
    return {
        "phases": phases,
        "pooled_within_phase_sd": pooled,
        "sem_three_frames": pooled / 3**0.5,
        "sd_of_phase_means": float(means.std(ddof=1)),
    }


def _sampled(frames: np.ndarray) -> list[np.ndarray]:
    return [sample_on_grid(frame.astype(np.float64), XY) for frame in frames]


def self_test() -> int:
    """离线不变量：目标掩模、打分口径、归一化与相关性的自洽性（不读会话数据）。"""
    assert TARGET.shape == (5, 5), TARGET.shape
    assert int(TARGET.sum()) == 9, "目标是 5x5 网格内的 3x3"
    assert int(TARGET.size) - int(TARGET.sum()) == 16

    # 完美匹配时打分口径必须给出 0：把目标本身当作「实测」帧。
    perfect = float(score_from_metrics(compare_to_target(TARGET, TARGET)))
    assert perfect < 1e-9, perfect

    a = torch.tensor([[1.0, 2.0, 4.0], [0.5, 3.0, 1.0]])
    assert abs(float(_pearson(a, a)) - 1.0) < 1e-6
    assert abs(float(_mean_normalised(a).mean()) - 1.0) < 1e-6
    norm = _mean_normalised(a)
    assert float(torch.linalg.norm(norm - norm)) < 1e-9

    # 归一化口径下「绝对亮度」不再影响 rel_l2：同一形状的两倍亮度应给出相同损失。
    scaled = _mean_normalised(a * 7.0)
    assert float(torch.abs(norm - scaled).max()) < 1e-6, "归一化后应消掉绝对量级"

    # 生产（未归一化）口径下同一形状的两倍亮度则损失不同 —— 这正是缺陷的量化来源。
    raw_gap = float(torch.linalg.norm(a - a * 7.0))
    assert raw_gap > 1.0, raw_gap

    print("self-test: 全部通过（目标 9/25、完美匹配 0 分、归一化消量级、相关性自洽）")
    return 0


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
    print(f"session  {SESSION_RUN.relative_to(ROOT)}")
    print(f"目标    {TARGET.astype(int).tolist()}  中心 {CENTRE_XY}  span {SPAN}")
    print()

    rounds = _load_rounds()
    measured = section_measured(rounds)
    # r02 之后每一轮候选都从 r02 的相位重新出发（r03–r07 全被拒，未改 applied）。
    section_phases(measured, "sample_0015")

    # 每轮候选的生成条件：晋级后的检查点 + 当时的在位相位。被拒轮不改变在位相位，
    # 所以 r03–r07 全部从 r02 的相位（sample_0015）重新出发。
    steps = []
    applied = "sample_0014"  # r01 被接受，即位相位成为 r02 的起点
    for index in range(2, len(rounds)):
        steps.append(
            {
                "round": rounds[index]["round_index"],
                "checkpoint": f"promoted_{13 + index:04d}",
                "init": applied,
                "predicted_score": rounds[index]["predicted_score"],
            }
        )
        if rounds[index]["decision"] in ("auto", "accept"):
            applied = f"sample_{13 + index:04d}"
    objective = section_objective(steps)
    candidates = section_candidates(steps)
    noise = section_noise()

    replay_ok = all(
        entry["raw"].get("matches_reported", False) for entry in candidates
    )
    print()
    print(f"候选生成复现（loss 对 predicted_score）：{'全部一致' if replay_ok else '存在偏差'}")
    print(
        "生产目标下候选自洽形状分是否变好："
        + str([entry["raw"]["better_than_init"] for entry in candidates])
    )
    print(
        "归一化目标下候选自洽形状分是否变好："
        + str([entry["mean_normalised"]["better_than_init"] for entry in candidates])
    )

    payload = {
        "schema": "attribute_closed_loop_rounds/1",
        "session": str(SESSION_RUN.relative_to(ROOT)),
        "grid": {"centre_xy": list(CENTRE_XY), "span": SPAN},
        "target": {
            "half_width": HALF_WIDTH,
            "half_height": HALF_HEIGHT,
            "inside": int(TARGET.sum()),
            "samples": int(TARGET.size),
        },
        "hyper": {
            "max_step_rad": MAX_STEP_RAD,
            "phase_rms_cap": PHASE_RMS_CAP,
            "step_iterations": STEP_ITERATIONS,
            "lr": LR,
            "exposure_ms": EXPOSURE_MS,
        },
        "measured": measured,
        "objective": objective,
        "candidates": candidates,
        "noise": noise,
        "replay_matches_reported": replay_ok,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n写入 {args.out}")


if __name__ == "__main__":
    main()