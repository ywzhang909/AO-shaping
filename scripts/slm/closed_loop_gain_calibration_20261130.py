"""模型-实测增益兑现率标定（A3 离线落地）与实测兑现率门禁重放（A2/A5）。

只读已落盘 JSON / JSONL，不重跑优化、不重算前向、不碰 SLM/CCD/激光。

输入
----
* ``rounds.jsonl``：生产闭环每轮 ``measured_score``（r00–r07，每相位 1 帧）。
  注意其中的 ``predicted_score`` 是 legacy 未归一化目标值（~1e3），与
  ``measured_score`` 不同量纲，**禁止直接相除**；预测增益改用 E2 尺（``bias=0``）
  的 ``ablations.json``。
* ``ablations.json``：``e1_sweep``（逐轮自己的 checkpoint）与
  ``e2_fixed_checkpoint``（全程同一 forward）两套 ``gain = init_score − cand_score``。
* ``decision_replay.json``：噪声底 ``pooled_sd = 0.0458``、``SEM_N``、``MDE(N)``。
* ``ruler_gap.json``：同相位「模型场 − 实测帧」常数级偏移（比例之外的系统项）。

配对口径
--------
incumbent 口径（主）：每轮候选的起点是当时的现任最优相位 —— r02 对应
``sample_0014``（r01 的实测分），r03–r07 对应 ``sample_0015``（r02 的实测分）；
与 ``ablations.json`` 的 ``init`` 字段一致。adjacent 口径（次）只作对照，
``measured_gain = score[r-1] − score[r]``。

兑现率与置信区间
----------------
``ratio = measured_gain / predicted_gain``，predicted_gain 视为确定性模型输出，
不确定度只来自实测：单帧 ``σ_gain = sqrt(2)·σ_frame``（两个分数各一次测量），
``ratio 的 95% 半宽 = 1.96·σ_gain / |predicted_gain|``。本会话每相位仅 1 帧，
σ 借用 2026-11-24 会话的 ``pooled_sd``（异会话、异曝光，仅作量级估计）。

实测兑现率门禁（写入决策重放）
----------------------------
1. ``predicted_gain`` **不参与**接受/停止判定，只进标定表（A3）。
2. 接受条件：``measured_gain > margin``，``margin = k·SEM_N``（A4 取 k=2）。
3. 停止规则区分「被拒绝」与「不可分辨」（A5）：
   ``|measured_gain| ≤ MDE(N)`` 记 ``undeterminable``，**不计入连续拒绝**，
   也不清零连续拒绝计数；只有 ``accept`` 清零。连续 5 轮 ``reject`` 才停止。
4. 兑现率门（记录型）：候选 ``predicted_gain > MDE(N)`` 而实测
   ``measured_gain`` 的 95% CI 下界 ≤ 0 时记 ``realization_unproven``，
   禁止以模型声称的增益作为晋级依据；``measured_gain < 0`` 记 ``opposite_sign``。

用法::

    python scripts/slm/closed_loop_gain_calibration_20261130.py
    python scripts/slm/closed_loop_gain_calibration_20261130.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(ROOT / "src")):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

SCHEMA = "closed_loop_gain_calibration/summary/1"
DEFAULT_ROUNDS = ROOT / "data/debug/closed_loop_timing_20261128_fix_validation/rounds.jsonl"
DEFAULT_ABLATIONS = ROOT / "report/shape_trials/closed_loop_offline_ablations_20261128/ablations.json"
DEFAULT_REPLAY = ROOT / "report/shape_trials/closed_loop_decision_replay_20261128/decision_replay.json"
DEFAULT_RULER_GAP = ROOT / "report/shape_trials/closed_loop_ruler_gap_20261128/ruler_gap.json"
DEFAULT_OUT = ROOT / "report/shape_trials/closed_loop_gain_calibration_20261130"

#: 生产停止规则（``session.json`` 的 reason 为「连续 5 轮候选未被接受，已停止」）。
STOP_STREAK = 5
#: A4：判据余量取 ``k · SEM_N``，k=2。
MARGIN_K = 2.0
#: 置信区间用的正态分位（双侧 95%）。
Z95 = 1.959963984540054
N_VALUES = (1, 3, 5, 9)


def git_head() -> str:
    """当前 HEAD 短哈希；失败时返回 ``unknown``。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # pragma: no cover
        return "unknown"
    return out.stdout.strip()[:10] or "unknown"


def load_rounds(path: Path) -> list[dict[str, Any]]:
    rounds = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rounds.sort(key=lambda row: int(row["round_index"]))
    return rounds


def incumbent_gains(rounds: list[dict[str, Any]]) -> dict[int, float]:
    """incumbent 口径实测增益：候选与「当时的现任最优」比，而非与上一轮比。

    r01 对 r00；r02 对 r01；r02 成为新最优后，r03–r07 全部对 r02。
    """
    gains: dict[int, float] = {}
    best = float(rounds[0]["measured_score"])
    for row in rounds[1:]:
        index = int(row["round_index"])
        score = float(row["measured_score"])
        gains[index] = best - score
        if score < best:
            best = score
    return gains


def adjacent_gains(rounds: list[dict[str, Any]]) -> dict[int, float]:
    """adjacent 口径：相邻两轮差，仅作对照。"""
    gains: dict[int, float] = {}
    for previous, row in zip(rounds, rounds[1:]):
        gains[int(row["round_index"])] = float(previous["measured_score"]) - float(row["measured_score"])
    return gains


def select_gains(rows: list[dict[str, Any]], max_step_rad: float = 0.35) -> dict[int, float]:
    """从 ablations 的行里取生产超参档（``max_step_rad=0.35``）的预测增益。"""
    selected = [row for row in rows if abs(float(row["max_step_rad"]) - max_step_rad) < 1e-9]
    return {int(row["round"]): float(row["gain"]) for row in selected}


def ratio_entry(measured_gain: float, predicted_gain: float, sigma_gain: float) -> dict[str, Any]:
    """单轮兑现率与置信区间；``predicted_gain`` 视为确定性。"""
    ci_gain = Z95 * sigma_gain
    entry: dict[str, Any] = {
        "measured_gain": measured_gain,
        "predicted_gain": predicted_gain,
        "measured_gain_ci95": [measured_gain - ci_gain, measured_gain + ci_gain],
        "sigma_gain": sigma_gain,
    }
    if predicted_gain > 0.0:
        ratio = measured_gain / predicted_gain
        half = ci_gain / predicted_gain
        entry.update(
            ratio=ratio,
            ratio_ci95=[ratio - half, ratio + half],
            ci_crosses_zero=bool(ratio - half <= 0.0 <= ratio + half),
        )
    else:
        entry.update(ratio=None, ratio_ci95=None, ci_crosses_zero=None)
    return entry


def classify(measured_gain: float, margin: float, mde: float) -> str:
    """accept / reject / undeterminable（A5：不可分辨不计入连续拒绝）。"""
    if measured_gain > margin:
        return "accept"
    if abs(measured_gain) <= mde:
        return "undeterminable"
    return "reject"


def replay_with_gate(
    measured: list[float],
    gains: dict[int, float],
    predicted: dict[int, float],
    *,
    margin: float,
    mde: float,
    sigma_gain: float,
    streak: int = STOP_STREAK,
) -> dict[str, Any]:
    """在指定 ``margin`` / ``MDE`` 下重放判据与停止规则。"""
    statuses: list[str] = []
    flags: list[str] = []
    consecutive_rejects = 0
    stop_round: int | None = None
    best = measured[0]
    for index, score in enumerate(measured):
        if index == 0:
            statuses.append("baseline")
            flags.append("")
            continue
        gain = gains[index]
        status = classify(gain, margin, mde)
        statuses.append(status)
        predicted_gain = predicted.get(index)
        if predicted_gain is None:
            flags.append("no_predicted_gain")
        elif predicted_gain > mde and gain - Z95 * sigma_gain <= 0.0:
            flags.append("opposite_sign" if gain < 0.0 else "realization_unproven")
        else:
            flags.append("")
        if status == "reject":
            consecutive_rejects += 1
        elif status == "accept":
            consecutive_rejects = 0
        # undeterminable：不累加、不清零
        if consecutive_rejects >= streak and stop_round is None:
            stop_round = index
        if status == "accept" and score < best:
            best = score
    return {
        "margin": margin,
        "mde": mde,
        "statuses": statuses,
        "realization_flags": flags,
        "n_accept": statuses.count("accept"),
        "n_reject": statuses.count("reject"),
        "n_undeterminable": statuses.count("undeterminable"),
        "stop_round": stop_round,
        "stopped": stop_round is not None,
        "final_best": best,
    }


def build_report(
    rounds: list[dict[str, Any]],
    ablations: dict[str, Any],
    replay: dict[str, Any],
    ruler_gap: dict[str, Any] | None,
) -> dict[str, Any]:
    measured = [float(row["measured_score"]) for row in rounds]
    gains = incumbent_gains(rounds)
    adjacent = adjacent_gains(rounds)
    e1 = select_gains(ablations["e1_sweep"]["rows"])
    e2 = select_gains(ablations["e2_fixed_checkpoint"]["rows"])
    sigma_frame = float(replay["noise"]["pooled_sd"])
    sem = {int(n): float(v) for n, v in replay["noise"]["sem"].items()}
    mde_table = {int(row["N"]): float(row["mde"]) for row in replay["mde"]["table"]}
    sigma_gain = math.sqrt(2.0) * sigma_frame

    rows: list[dict[str, Any]] = []
    for index in sorted(e1):
        entry = ratio_entry(gains[index], e1[index], sigma_gain)
        entry["round"] = index
        entry["predicted_gain_e2_fixed"] = e2.get(index)
        entry["measured_gain_adjacent"] = adjacent[index]
        if e2.get(index):
            entry["ratio_e2_fixed"] = gains[index] / e2[index]
        else:
            entry["ratio_e2_fixed"] = None
        entry["sign_opposite"] = bool(e1[index] > 0.0 and gains[index] < 0.0)
        rows.append(entry)

    ratios = [row["ratio"] for row in rows if row["ratio"] is not None]
    calibration = {
        "n_rounds": len(rows),
        "ratio_mean": (sum(ratios) / len(ratios)) if ratios else None,
        "ratio_sd": (
            math.sqrt(sum((value - sum(ratios) / len(ratios)) ** 2 for value in ratios) / (len(ratios) - 1))
            if len(ratios) >= 2
            else None
        ),
        "n_sign_opposite": sum(1 for row in rows if row["sign_opposite"]),
        "n_ci_crosses_zero": sum(1 for row in rows if row["ci_crosses_zero"]),
        "sigma_gain": sigma_gain,
        "sigma_source": replay["noise"].get("source"),
        "sigma_note": replay["noise"].get("note"),
    }

    gate: dict[str, Any] = {}
    for n in N_VALUES:
        gate[f"N{n}"] = replay_with_gate(
            measured,
            gains,
            e1,
            margin=MARGIN_K * sem[n],
            mde=mde_table[n],
            sigma_gain=sigma_gain / math.sqrt(n),
        )

    offset: dict[str, Any] | None = None
    if ruler_gap:
        facts = ruler_gap.get("summary") or ruler_gap.get("facts") or {}
        offset = {"ruler_gap_summary_keys": sorted(facts)[:12]}

    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git_head(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "inputs": {
            "rounds": str(DEFAULT_ROUNDS.relative_to(ROOT)),
            "ablations": str(DEFAULT_ABLATIONS.relative_to(ROOT)),
            "decision_replay": str(DEFAULT_REPLAY.relative_to(ROOT)),
            "ruler_gap": str(DEFAULT_RULER_GAP.relative_to(ROOT)) if ruler_gap else None,
        },
        "conventions": {
            "predicted_ruler": "ablations.json 的 E2 尺（bias=0，score_from_metrics(compare_to_target(...))）",
            "e1_vs_e2": "e1 = 逐轮自己的 checkpoint；e2 = 全程同一 forward（A2 要求候选排序只用同一 forward）",
            "measured_pairing": "incumbent 口径（r02 对 r01，r03–r07 对 r02），与 ablations.init 一致",
            "legacy_predicted_score": "rounds.jsonl 的 predicted_score 为 legacy 未归一化目标值（~1e3），不与 measured_score 相除",
            "margin_rule": f"margin = {MARGIN_K}·SEM_N",
            "stop_rule": f"连续 {STOP_STREAK} 轮 reject 停止；undeterminable 不计入也不清零",
        },
        "measured_scores": measured,
        "incumbent_gains": gains,
        "rounds": rows,
        "calibration": calibration,
        "gate_replay": gate,
        "ruler_gap_offset": offset,
        "device": {"used": False, "note": "纯离线只读 JSON/JSONL，未申请 DeviceLock"},
    }


def render_markdown(report: dict[str, Any]) -> str:
    cal = report["calibration"]
    lines = [
        "# 模型-实测增益兑现率标定（A3）与实测兑现率门禁重放（A2/A5）",
        "",
        "## 摘要",
        "",
        f"- 覆盖轮次：r02–r07（{cal['n_rounds']} 轮，incumbent 口径）。",
        f"- 兑现率均值 **{cal['ratio_mean']:.4f}**、sd **{cal['ratio_sd']:.4f}**；"
        f"符号相反（模型说变好、实测变差）**{cal['n_sign_opposite']}/{cal['n_rounds']}** 轮。",
        f"- 兑现率 95% CI 跨 0 的轮次：**{cal['n_ci_crosses_zero']}/{cal['n_rounds']}** —— "
        "单帧噪声下逐轮兑现率都不是可分辨量，只能作点估计。",
        f"- σ_gain = √2·σ_frame = **{cal['sigma_gain']:.4f}**（σ_frame 借用 2026-11-24 会话 pooled_sd，异会话异曝光）。",
        "",
        "## 逐轮兑现率表",
        "",
        "| 轮 | predicted_gain(E1) | predicted_gain(E2 固定 forward) | measured_gain | "
        "measured_gain 95% CI | ratio(E1) | ratio 95% CI | ratio(E2) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["rounds"]:
        lo, hi = row["measured_gain_ci95"]
        rlo, rhi = row["ratio_ci95"] if row["ratio_ci95"] else (None, None)
        lines.append(
            "| r{i:02d} | {p:.4f} | {p2} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {r:+.4f} | "
            "[{rlo}, {rhi}] | {r2} |".format(
                i=row["round"],
                p=row["predicted_gain"],
                p2=(f"{row['predicted_gain_e2_fixed']:.4f}" if row["predicted_gain_e2_fixed"] else "n/a"),
                m=row["measured_gain"],
                lo=lo,
                hi=hi,
                r=row["ratio"],
                rlo=(f"{rlo:+.4f}" if rlo is not None else "n/a"),
                rhi=(f"{rhi:+.4f}" if rhi is not None else "n/a"),
                r2=(f"{row['ratio_e2_fixed']:+.4f}" if row["ratio_e2_fixed"] is not None else "n/a"),
            )
        )

    lines.extend(
        [
            "",
            "## 实测兑现率门禁重放",
            "",
            "规则：`predicted_gain` 不参与接受/停止；接受 = `measured_gain > k·SEM_N`（k=2）；"
            "`|measured_gain| ≤ MDE(N)` 记 `undeterminable`，不计入连续拒绝；连续 5 轮 `reject` 停止。",
            "",
            "| N | margin=2·SEM_N | MDE(N) | accept | reject | undeterminable | 停止轮 | 序列 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for key, cell in report["gate_replay"].items():
        short = {"accept": "A", "reject": "R", "undeterminable": "U", "baseline": "b"}
        sequence = "".join(short.get(status, "?") for status in cell["statuses"])
        lines.append(
            f"| {key[1:]} | {cell['margin']:.4f} | {cell['mde']:.4f} | {cell['n_accept']} | "
            f"{cell['n_reject']} | {cell['n_undeterminable']} | "
            f"{('r%02d' % cell['stop_round']) if cell['stop_round'] is not None else '不停止'} | `{sequence}` |"
        )

    lines.extend(
        [
            "",
            "兑现率门（记录型）标记：`realization_unproven` = 模型声称增益超过 MDE，"
            "但实测 95% CI 下界 ≤ 0；`opposite_sign` = 实测增益为负。",
            "",
            "## 边界与下一步",
            "",
            "- 本会话每相位仅 1 帧，组内 sd 无自由度；σ 借用异会话 `pooled_sd=0.0458`，CI 只作量级估计。",
            "- `rounds.jsonl` 的 `predicted_score` 是 legacy 未归一化目标值（~1e3），"
            "本表预测增益全部来自 `ablations.json` 的 E2 尺（bias=0）。",
            "- E1（逐轮 refit）与 E2（固定 forward）给出的预测增益不同（例如 r02：0.2538 vs 0.3285），"
            "兑现率随 forward 选择变化约 25%；候选排序必须固定同一个 forward（A2）。",
            "- 同相位「模型场 − 实测帧」存在常数级偏移（`ruler_gap.json`），比例标定不能吸收该项。",
            "- 下一步：每相位 N≥5 帧（`MDE(5)=0.0812`）、曝光 0.05→0.15 ms、"
            "每轮同时落盘 `predicted_gain`/`measured_gain` 与 `window_mean`/`peak`（F1–F4）。",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=Path, default=DEFAULT_ROUNDS)
    parser.add_argument("--ablations", type=Path, default=DEFAULT_ABLATIONS)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--ruler-gap", type=Path, default=DEFAULT_RULER_GAP)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--self-test", action="store_true")
    return parser


def self_test() -> int:
    """合成自检：配对口径、CI 传播、门禁三态与停止规则。"""
    rounds = [
        {"round_index": index, "measured_score": score}
        for index, score in enumerate([2.0, 1.9, 1.8, 1.85, 1.9, 1.95, 2.0, 2.05])
    ]
    gains = incumbent_gains(rounds)
    # r01: 2.0-1.9=0.1；r02: 1.9-1.8=0.1；r03-r07 全部对 r02=1.8
    assert abs(gains[1] - 0.1) < 1e-12 and abs(gains[2] - 0.1) < 1e-12
    assert abs(gains[3] - (1.8 - 1.85)) < 1e-12
    assert abs(gains[7] - (1.8 - 2.05)) < 1e-12

    entry = ratio_entry(0.1, 0.25, math.sqrt(2.0) * 0.0458)
    assert abs(entry["ratio"] - 0.4) < 1e-12
    half = Z95 * math.sqrt(2.0) * 0.0458 / 0.25
    assert abs((entry["ratio_ci95"][1] - entry["ratio"]) - half) < 1e-12
    assert ratio_entry(0.01, 0.25, math.sqrt(2.0) * 0.0458)["ci_crosses_zero"]
    assert ratio_entry(-0.1, 0.0, 0.1)["ratio"] is None

    assert classify(0.2, 0.1, 0.15) == "accept"
    assert classify(0.05, 0.1, 0.15) == "undeterminable"
    assert classify(-0.2, 0.1, 0.15) == "reject"

    measured = [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6]
    gains_all = {index: -0.1 * index for index in range(1, 7)}
    replayed = replay_with_gate(
        measured, gains_all, {}, margin=0.01, mde=0.001, sigma_gain=0.01
    )
    assert replayed["n_reject"] == 6 and replayed["stop_round"] == 5
    # undeterminable 不累加也不清零：插入一轮 U 后仍在第 5 个 R 停止
    replayed_u = replay_with_gate(
        measured, {index: 0.0 for index in range(1, 7)}, {}, margin=0.01, mde=0.5, sigma_gain=0.01
    )
    assert replayed_u["n_undeterminable"] == 6 and replayed_u["stop_round"] is None
    mixed = replay_with_gate(
        measured, {1: -0.1, 2: 0.0, 3: -0.1, 4: -0.1, 5: -0.1, 6: -0.1},
        {}, margin=0.01, mde=0.05, sigma_gain=0.01,
    )
    assert mixed["statuses"][1:] == ["reject", "undeterminable", "reject", "reject", "reject", "reject"]
    # U 在中间不清零：第 5 个 reject 出现在 r06
    assert mixed["n_reject"] == 5 and mixed["stop_round"] == 6
    print("self-test: all checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()

    rounds = load_rounds(args.rounds)
    ablations = json.loads(args.ablations.read_text(encoding="utf-8"))
    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    ruler_gap = (
        json.loads(args.ruler_gap.read_text(encoding="utf-8")) if args.ruler_gap.is_file() else None
    )

    report = build_report(rounds, ablations, replay, ruler_gap)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "gain_calibration.json"
    md_path = out_dir / "gain_calibration.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"写出 {json_path.relative_to(ROOT)} / {md_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
