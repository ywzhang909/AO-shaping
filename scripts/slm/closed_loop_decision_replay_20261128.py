"""闭环晋级/拒绝判据在已量化噪声底上的离线重放（只读、纯算术）。

不 import 相机/SLM 驱动、不申请 ``DeviceLock``、不写回任何原始数据；对
``src/ao_shaping/gui/slm/closed_loop_shaping.py`` 只读 ``import`` 五个纯函数，
用与生产闭环同一把尺子（``analysis_grid`` / ``sample_on_grid`` /
``target_field`` / ``compare_to_target`` / ``score_from_metrics``）打分。

量化的东西只有一件：**判据余量**。已落盘的 ``measured_score`` 一律按原值使用，
任何一步都不生成、不扰动、不模拟新的测量值 —— 噪声底只进入判据余量
``margin = k * SEM_N``，不进入分数。

六节：

* N0 噪声标定：每相位 3 帧的组内合并标准差 ``sd``（dof = Σ(n_i-1)）与
  ``SEM_N = sd / sqrt(N)``，N ∈ {1, 3, 5, 9}。
* N1 判据复现：``margin = 0``、严格小于，逐轮复现 ``rounds.jsonl`` 的
  ``decision``；对不上即退出码 1 并打印差异轮次。
* N2 判据重放：N ∈ {1,3,5} × k ∈ {0,1,2,3}，``margin = k * SEM_N``。
* N3 最小可检测效应与功效：双尾 alpha=0.05、功效 0.8 的 ``MDE(N)``，以
  及真实改善 d 下的 ``power``。
* N4 停止规则的假触发率：连续 5 轮未被接受的 ``0.5**5`` 与
  ``margin = 2*SEM_5`` 下的公式化粗估。
* N5 一致性检查：相邻轮差分的实测 sd 对 ``sqrt(2)*SEM_1``，只报数。

用法::

    python scripts/slm/closed_loop_decision_replay_20261128.py
    python scripts/slm/closed_loop_decision_replay_20261128.py --out <json>
    python scripts/slm/closed_loop_decision_replay_20261128.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_SRC = ROOT / "src"
for _entry in (str(ROOT), str(_SRC)):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

from ao_shaping.gui.slm.closed_loop_shaping import (
    analysis_grid,
    compare_to_target,
    sample_on_grid,
    score_from_metrics,
    target_field,
)

SCHEMA = "closed_loop_decision_replay/1"
ROUNDS_PATH = ROOT / "data/debug/closed_loop_timing_20261128_fix_validation/rounds.jsonl"
CAPTURE_DIR = ROOT / "data/debug/slm_transfer/ab_session_20261124/capture"
DEFAULT_OUT = (
    ROOT / "report/shape_trials/closed_loop_decision_replay_20261128/decision_replay.json"
)

CENTRE_XY = (1228.0, 1107.0)
SPAN = 4
HALF_WIDTH = 2.0
HALF_HEIGHT = 2.0

MARGIN_PRODUCTION = 0.0
N_VALUES = (1, 3, 5, 9)
K_VALUES = (0, 1, 2, 3)
D_VALUES = (0.02, 0.05, 0.10, 0.15)
STOP_STREAK = 5

Z_ALPHA = 1.959964
Z_BETA = 0.841621
ACCEPT_DECISIONS = frozenset({"auto", "accept"})


# --------------------------------------------------------------------------- #
# 纯算术：正态分布函数、判据、效应量
# --------------------------------------------------------------------------- #
def phi(x: float) -> float:
    """标准正态累积分布函数（用 ``math.erf`` 实现，不引入 scipy）。"""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def mde_for(sem: float) -> float:
    """双尾 alpha=0.05、功效 0.8 的最小可检测效应（两个独立等方差样本）。"""
    return (Z_ALPHA + Z_BETA) * math.sqrt(2.0) * float(sem)


def power_for(true_improvement: float, sem: float) -> float:
    """真实改善为 d 时判据（margin=0）检出它的功效。"""
    return phi(float(true_improvement) / (math.sqrt(2.0) * float(sem)) - Z_ALPHA)


def accepts(score: float, best: float, margin: float) -> bool:
    """生产规则：``measured_score`` 必须严格小于 ``best - margin`` 才接受。

    分数越低越好（``1 - correlation + relative_l2``）。生产代码
    ``promotion_decision`` 写的是 ``<=``，与本处的严格 ``<`` 只在分数恰好相等时
    有差别；本脚本按 ``margin = 0`` 的严格小于重放，并单独报告是否存在这类并列。
    """
    return bool(float(score) < float(best) - float(margin))


def replay(scores: Sequence[float], margin: float) -> dict[str, Any]:
    """按生产规则顺序重放：r00 为在位基线，其后逐轮比较、接受即更新在位。"""
    if not scores:
        raise ValueError("scores must not be empty")
    best = float(scores[0])
    sequence: list[str] = []
    best_after: list[float] = [best]
    for score in scores[1:]:
        promoted = accepts(score, best, margin)
        sequence.append("accept" if promoted else "reject")
        if promoted:
            best = float(score)
        best_after.append(best)
    return {
        "sequence": sequence,
        "n_accept": sequence.count("accept"),
        "final_best": best,
        "best_after_round": best_after,
    }


def pooled_sd(groups: Sequence[Sequence[float]]) -> tuple[float, int, float]:
    """组内合并标准差：``dof = Σ(n_i-1)``，返回 ``(sd, dof, ss)``。"""
    ss = 0.0
    dof = 0
    for group in groups:
        values = np.asarray(group, dtype=np.float64)
        if values.size < 2:
            continue
        ss += float(((values - values.mean()) ** 2).sum())
        dof += int(values.size) - 1
    if dof <= 0:
        raise ValueError("pooled sd needs at least one phase with n >= 2")
    return math.sqrt(ss / dof), dof, ss


def sem_for(sd: float, n: int) -> float:
    """单相位均值标准误：``sd / sqrt(N)``（N 为每相位帧数）。"""
    return float(sd) / math.sqrt(int(n))


# --------------------------------------------------------------------------- #
# 输入：判据轨迹与重复帧
# --------------------------------------------------------------------------- #
def git_head() -> str:
    """当前提交号；取不到时返回 ``unknown``（不让脚本因 git 缺失而失败）。"""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - 环境异常
        return "unknown"
    return done.stdout.strip() or "unknown"


def load_rounds(path: Path) -> list[dict[str, Any]]:
    """按行读 ``rounds.jsonl``，保持落盘顺序。"""
    rounds: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            rounds.append(json.loads(text))
    if not rounds:
        raise ValueError(f"no rounds in {path}")
    return rounds


def production_sequence(rounds: Sequence[dict[str, Any]]) -> list[str]:
    """把生产的 ``decision`` 归一成 ``accept``/``reject``（r00 的 baseline 除外）。"""
    sequence: list[str] = []
    for entry in rounds[1:]:
        decision = str(entry["decision"])
        sequence.append("accept" if decision in ACCEPT_DECISIONS else "reject")
    return sequence


def _score_file(path: Path, xy: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """一个相位：把 ``raw_frames``（或单帧 ``frame``）逐帧过同一把尺子。"""
    with np.load(path) as store:
        keys = list(store.files)
        if "raw_frames" in keys:
            frames = np.asarray(store["raw_frames"])
            if frames.ndim == 2:
                frames = frames[None, ...]
            key = "raw_frames"
        elif "frame" in keys:
            frames = np.asarray(store["frame"])[None, ...]
            key = "frame"
        else:
            raise KeyError(f"{path.name}: no raw_frames/frame, keys={keys}")
        scores = [
            float(
                score_from_metrics(
                    compare_to_target(
                        sample_on_grid(np.asarray(frame).astype(np.float64), xy),
                        target,
                    )
                )
            )
            for frame in frames
        ]
    values = np.asarray(scores, dtype=np.float64)
    return {
        "file": path.name,
        "key": key,
        "n_frames": int(values.size),
        "scores": [float(x) for x in values],
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
    }


def score_capture(capture_dir: Path, workers: int) -> dict[str, Any]:
    """给采集目录里每个相位的每一帧打分；0 字节与损坏文件跳过并记录。"""
    xy = analysis_grid(CENTRE_XY, SPAN)
    target = target_field(
        xy,
        centre_xy=CENTRE_XY,
        half_width=HALF_WIDTH,
        half_height=HALF_HEIGHT,
    )
    paths = sorted(capture_dir.glob("sample_*.npz"))
    skipped: list[dict[str, str]] = []
    usable: list[Path] = []
    for path in paths:
        size = path.stat().st_size
        if size == 0:
            skipped.append({"file": path.name, "reason": "0 bytes"})
        else:
            usable.append(path)

    def one(item: Path) -> tuple[dict[str, Any] | None, str]:
        """读不出来的文件记原因而不是让整次运行失败。"""
        try:
            return _score_file(item, xy, target), ""
        except Exception as exc:  # 截断/损坏的 npz 都归到这里
            return None, f"{type(exc).__name__}: {exc}"

    groups: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = list(skipped)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for path, (outcome, reason) in zip(usable, pool.map(one, usable), strict=True):
            if outcome is None:
                failures.append({"file": path.name, "reason": reason})
            else:
                groups.append(outcome)
    probe = {
        "files_on_disk": [p.name for p in paths],
        "scored_files": [g["file"] for g in groups],
        "frame_keys_used": sorted({g["key"] for g in groups}),
        "skipped": failures,
        "n_scored_files": len(groups),
        "n_scored_frames": int(sum(g["n_frames"] for g in groups)),
        "grid_shape": list(xy.shape),
        "target_sum": float(np.asarray(target).sum()),
    }
    return {"probe": probe, "groups": groups}


# --------------------------------------------------------------------------- #
# N0..N5
# --------------------------------------------------------------------------- #
def section_n0(groups: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """N0 噪声标定：组内合并 sd 与各 N 下的 SEM。"""
    sd, dof, _ss = pooled_sd([g["scores"] for g in groups])
    sem = {str(n): sem_for(sd, n) for n in N_VALUES}
    print("N0 噪声标定：每相位重复帧的组内合并标准差")
    print(f"{'file':<16}{'n':>3}{'mean':>10}{'sd':>10}")
    for group in groups:
        print(
            f"{group['file']:<16}{group['n_frames']:>3}"
            f"{group['mean']:>10.4f}{group['sd']:>10.4f}"
        )
    print(f"合并：sd = {sd:.4f}   dof = {dof}   phases = {len(groups)}")
    print(
        "SEM："
        + "   ".join(f"SEM_{n} = {sem[str(n)]:.4f}" for n in N_VALUES)
    )
    print(
        "注：噪声来自 2026-11-24 采集会话，判据轨迹来自 2026-11-28 闭环会话；"
        "两者不同会话，sd 只作噪声底的量级估计。"
    )
    print()
    return {
        "score_definition": "1 - correlation + relative_l2（越低越好）",
        "source": str(CAPTURE_DIR.relative_to(ROOT)).replace("\\", "/"),
        "n_phases": len(groups),
        "n_frames": int(sum(g["n_frames"] for g in groups)),
        "dof": dof,
        "pooled_sd": sd,
        "per_phase": [
            {
                "file": g["file"],
                "key": g["key"],
                "n_frames": g["n_frames"],
                "scores": g["scores"],
                "mean": g["mean"],
                "sd": g["sd"],
            }
            for g in groups
        ],
        "sem": sem,
        "note": (
            "噪声底取自 2026-11-24 采集会话的重复帧，判据轨迹取自 2026-11-28 "
            "闭环会话；不同会话，sd 仅作量级估计。"
        ),
    }


def section_n1(
    rounds: Sequence[dict[str, Any]], scores: Sequence[float]
) -> dict[str, Any]:
    """N1 判据复现：margin=0 严格小于，逐轮对齐生产 decision。"""
    production = production_sequence(rounds)
    outcome = replay(scores, MARGIN_PRODUCTION)
    replayed = outcome["sequence"]
    mismatches = [
        {
            "round_index": int(rounds[i + 1]["round_index"]),
            "phase_id": str(rounds[i + 1]["phase_id"]),
            "production": production[i],
            "replayed": replayed[i],
            "measured_score": float(scores[i + 1]),
            "best_before": float(outcome["best_after_round"][i]),
        }
        for i in range(len(production))
        if production[i] != replayed[i]
    ]
    ties = [
        int(rounds[i + 1]["round_index"])
        for i in range(len(production))
        if float(scores[i + 1]) == float(outcome["best_after_round"][i])
    ]
    print(f"N1 判据复现：margin = {MARGIN_PRODUCTION:.4f}，严格小于才接受")
    print(
        f"{'round':>5} {'phase':<6}{'measured':>10} {'prod':<9}"
        f"{'replay':<8}{'best_after':>11}{'match':>7}"
    )
    print(
        f"{int(rounds[0]['round_index']):>5} {str(rounds[0]['phase_id']):<6}"
        f"{float(scores[0]):>10.4f} {str(rounds[0]['decision']):<9}"
        f"{'-':<8}{outcome['best_after_round'][0]:>11.4f}{'-':>7}"
    )
    for i, verdict in enumerate(replayed):
        entry = rounds[i + 1]
        match = "yes" if verdict == production[i] else "NO"
        print(
            f"{int(entry['round_index']):>5} {str(entry['phase_id']):<6}"
            f"{float(scores[i + 1]):>10.4f} {str(entry['decision']):<9}"
            f"{verdict:<8}{outcome['best_after_round'][i + 1]:>11.4f}"
            f"{match:>7}"
        )
    print(
        f"结果：{'逐轮一致' if not mismatches else '存在差异'}；"
        f"接受 {outcome['n_accept']} 次，最终 best = {outcome['final_best']:.4f}；"
        f"并列分数轮次 = {ties if ties else '无'}"
    )
    print()
    return {
        "margin": MARGIN_PRODUCTION,
        "rule": "measured_score < best - margin（严格小于；分数越低越好）",
        "production_sequence": production,
        "replayed_sequence": replayed,
        "n_accept": outcome["n_accept"],
        "final_best": outcome["final_best"],
        "best_after_round": outcome["best_after_round"],
        "matches_production": not mismatches,
        "mismatches": mismatches,
        "ties_on_equality": ties,
        "note": (
            "生产 promotion_decision 用 <=，本脚本按规范用严格 <；margin=0 下两者"
            "仅当候选分数与在位分数恰好相等时才不同，ties_on_equality 记录该情形。"
        ),
    }


def section_n2(scores: Sequence[float], sem: dict[str, float], production: Sequence[str]) -> dict[str, Any]:
    """N2 判据重放网格：只改判据余量，不改任何已测分数。"""
    cells: list[dict[str, Any]] = []
    print("N2 判据重放网格：margin = k * SEM_N")
    print(
        "SEM_N 只改变判据余量，不改变已测到的 measured_score 数值；"
        "本节不生成、不模拟任何新测量。"
    )
    print(
        f"{'N':>2}{'k':>3}{'margin':>9}{'accepts':>9}{'final_best':>12}"
        f"{'diffs':>7}  sequence (A=accept R=reject, r01..r07)"
    )
    for n in (1, 3, 5):
        for k in K_VALUES:
            margin = k * sem[str(n)]
            outcome = replay(scores, margin)
            diffs = [
                i + 1
                for i, verdict in enumerate(outcome["sequence"])
                if verdict != production[i]
            ]
            cells.append(
                {
                    "N": n,
                    "k": k,
                    "margin": margin,
                    "sequence": outcome["sequence"],
                    "n_accept": outcome["n_accept"],
                    "final_best": outcome["final_best"],
                    "n_diff_vs_production": len(diffs),
                    "diff_round_indices": [int(i) for i in diffs],
                }
            )
            letters = " ".join("A" if v == "accept" else "R" for v in outcome["sequence"])
            print(
                f"{n:>2}{k:>3}{margin:>9.4f}{outcome['n_accept']:>9}"
                f"{outcome['final_best']:>12.4f}{len(diffs):>7}  {letters}"
            )
    print()
    return {"cells": cells, "measured_scores_unchanged": True}


def section_n3(
    scores: Sequence[float], sem: dict[str, float]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """N3 MDE 表、功效曲线，以及本次会话跨度与逐条相邻差的可分辨性。"""
    mde = {str(n): mde_for(sem[str(n)]) for n in N_VALUES}
    print("N3 最小可检测效应：双尾 alpha = 0.05，功效 = 0.8")
    print(f"{'N':>2}{'SEM':>10}{'MDE':>10}")
    for n in N_VALUES:
        print(f"{n:>2}{sem[str(n)]:>10.4f}{mde[str(n)]:>10.4f}")

    print("N3 功效曲线：power = Phi(d / (sqrt(2) * SEM_N) - 1.959964)")
    print(f"{'N':>2}" + "".join(f"{f'd={d:.2f}':>10}" for d in D_VALUES))
    for n in N_VALUES:
        row = "".join(f"{power_for(d, sem[str(n)]):>10.4f}" for d in D_VALUES)
        print(f"{n:>2}{row}")

    observed = [float(x) for x in scores[1:]]
    span = max(observed) - min(observed)
    diffs = [abs(observed[i + 1] - observed[i]) for i in range(len(observed) - 1)]
    mde_1 = mde["1"]
    mde_5 = mde["5"]
    over_1 = [i for i, value in enumerate(diffs) if value > mde_1]
    over_5 = [i for i, value in enumerate(diffs) if value > mde_5]
    print(
        f"r01..r07 实测跨度：max - min = {span:.4f} "
        f"(max = {max(observed):.4f}, min = {min(observed):.4f})"
    )
    print(f"{'pair':<12}{'|diff|':>9}{'>MDE(1)':>10}{'>MDE(5)':>10}")
    for i, value in enumerate(diffs):
        print(
            f"r{i + 1:02d}-r{i + 2:02d}    {value:>9.4f}"
            f"{('yes' if value > mde_1 else 'no'):>10}"
            f"{('yes' if value > mde_5 else 'no'):>10}"
        )
    print(
        f"超过 MDE(1) = {mde_1:.4f} 的相邻差：{len(over_1)} / {len(diffs)}；"
        f"超过 MDE(5) = {mde_5:.4f} 的相邻差：{len(over_5)} / {len(diffs)}"
    )
    print()

    mde_doc = {
        "alpha": 0.05,
        "tails": 2,
        "power_target": 0.8,
        "z_alpha": Z_ALPHA,
        "z_beta": Z_BETA,
        "formula": "MDE(N) = (1.959964 + 0.841621) * sqrt(2) * SEM_N",
        "table": [{"N": n, "sem": sem[str(n)], "mde": mde[str(n)]} for n in N_VALUES],
        "session_span": {
            "rounds": "r01..r07",
            "max": max(observed),
            "min": min(observed),
            "span": span,
        },
        "adjacent_abs_diff": diffs,
        "count_exceeding": {
            "mde_1": len(over_1),
            "mde_5": len(over_5),
            "n_pairs": len(diffs),
            "detail": [
                {
                    "pair": f"r{i + 1:02d}-r{i + 2:02d}",
                    "abs_diff": value,
                    "exceeds_mde_1": value > mde_1,
                    "exceeds_mde_5": value > mde_5,
                }
                for i, value in enumerate(diffs)
            ],
        },
    }
    power_doc = {
        "formula": "power = Phi(d / (sqrt(2) * SEM_N) - 1.959964)",
        "d_values": list(D_VALUES),
        "table": [
            {"N": n, "d": d, "power": power_for(d, sem[str(n)])}
            for n in N_VALUES
            for d in D_VALUES
        ],
    }
    return mde_doc, power_doc


def section_n4(sem: dict[str, float]) -> dict[str, Any]:
    """N4 停止规则的假触发率：连续 5 轮未被接受。"""
    p_five = 0.5**STOP_STREAK
    k = 2
    margin = k * sem["5"]
    conditional = phi(float(k)) ** STOP_STREAK
    print("N4 停止规则：连续 5 轮未被接受即停止")
    print(
        f"P(连续 5 轮拒绝 | 每轮接受/拒绝等概率、轮间独立) = 0.5**{STOP_STREAK} = "
        f"{p_five:.4f}"
    )
    print(
        "该数依赖「轮间独立」假设；实测相邻帧共享漂移，独立性不成立，"
        "因此只作量级参考。"
    )
    print(
        f"margin = 2 * SEM_5 = {margin:.4f}："
        f"P(5 轮全拒绝) = (1 - Phi(-2))**5 = Phi(2)**5 = {conditional:.4f}"
    )
    print(
        "上式仅在附加假设「每轮分数 ~ N(best, SEM_5^2) 且轮间独立」下成立；"
        "用本会话实测分布不宜，此处只给公式与假设。"
    )
    print()
    return {
        "streak": STOP_STREAK,
        "h0_accept_probability": 0.5,
        "p_five_consecutive_reject": p_five,
        "formula_h0": "P = 0.5 ** streak",
        "independence_assumption": (
            "依赖轮间独立与每轮接受/拒绝等概率；实测相邻帧共享漂移，独立性不成立，"
            "故该值只作量级参考。"
        ),
        "margin_2sem5": {
            "margin": margin,
            "k": k,
            "formula": "P(5 轮全拒绝) = (1 - Phi(-k)) ** streak = Phi(k) ** streak",
            "assumption": (
                "每轮分数 ~ N(best, SEM_5^2) 且轮间独立，正态、等方差；"
                "本条只是该假设下的算术结果，未用于推断本会话的概率。"
            ),
            "value_if_assumption_holds": conditional,
        },
    }


def section_n5(scores: Sequence[float], sem: dict[str, float]) -> dict[str, Any]:
    """N5 一致性检查：相邻轮差分的 sd 对噪声模型，只报数不判定。"""
    observed = [float(x) for x in scores[1:]]
    diffs = [abs(observed[i + 1] - observed[i]) for i in range(len(observed) - 1)]
    sd_diff = statistics.stdev(diffs) if len(diffs) > 1 else float("nan")
    prediction = math.sqrt(2.0) * sem["1"]
    print("N5 一致性检查：相邻轮差分的实测 sd 对 sqrt(2) * SEM_1")
    print(f"相邻轮 |diff| 的 sd  = {sd_diff:.4f}")
    print(f"sqrt(2) * SEM_1      = {prediction:.4f}")
    print(
        "注：相邻轮是不同相位，差值 = 真实差异 + 噪声，不可直接当噪声底；"
        "本节只报数，不做判定。"
    )
    print()
    return {
        "adjacent_abs_diff": diffs,
        "sd_of_adjacent_abs_diff": sd_diff,
        "noise_model_sqrt2_sem1": prediction,
        "note": (
            "相邻轮是不同相位，差值 = 真实差异 + 噪声，不可直接当噪声底；只报数。"
        ),
    }


# --------------------------------------------------------------------------- #
# 自检与入口
# --------------------------------------------------------------------------- #
def self_test() -> int:
    """纯不变量：不读任何会话文件，全部用字面量构造。"""
    checks: list[tuple[str, bool, float]] = []
    checks.append(("Phi(0) = 0.5", abs(phi(0.0) - 0.5) < 1e-12, phi(0.0)))
    checks.append(
        (
            "Phi(1.959964) = 0.975",
            abs(phi(1.959964) - 0.975) < 1e-5,
            phi(1.959964),
        )
    )
    literal_sem = (0.045819, 0.026453, 0.020491, 0.015273)
    literal_mde = [mde_for(s) for s in literal_sem]
    decreasing = all(
        literal_mde[i] > literal_mde[i + 1] for i in range(len(literal_mde) - 1)
    )
    checks.append(("MDE 随 N 单调下降", decreasing, literal_mde[-1]))
    checks.append(
        ("margin=0: 1.3458 < 1.4128 判接受", accepts(1.3458, 1.4128, 0.0), 1.3458)
    )
    checks.append(
        (
            "margin=0: 1.3518 < 1.3458 判拒绝",
            not accepts(1.3518, 1.3458, 0.0),
            1.3518,
        )
    )
    ok = True
    for name, passed, value in checks:
        ok = ok and passed
        print(f"self-test {'ok  ' if passed else 'FAIL'}  {name}  ({value:.6f})")
    print("self-test: 全部通过" if ok else "self-test: 存在失败项")
    return 0 if ok else 1


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """写 UTF-8 无 BOM 的 JSON，保证数值全部可序列化。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=8, help="读取 npz 的线程数")
    parser.add_argument("--quiet", action="store_true", help="只写 JSON，不打印表格")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="只跑不变量检查（Phi、MDE 单调性、margin=0 判据），不读会话数据",
    )
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    started = time.perf_counter()
    rounds = load_rounds(ROUNDS_PATH)
    measured = [float(entry["measured_score"]) for entry in rounds]
    production = production_sequence(rounds)
    capture = score_capture(CAPTURE_DIR, args.workers)
    probe = capture["probe"]
    groups = capture["groups"]

    print(f"rounds   {ROUNDS_PATH.relative_to(ROOT)}   {len(rounds)} 行")
    print(
        f"capture  {CAPTURE_DIR.relative_to(ROOT)}   "
        f"文件 {len(probe['files_on_disk'])}，打分 {probe['n_scored_files']}，"
        f"跳过 {len(probe['skipped'])}"
    )
    print(
        f"探测：raw_frames 键 = {probe['frame_keys_used']}，"
        f"帧数 = {probe['n_scored_frames']}，网格 = {probe['grid_shape']}，"
        f"目标覆盖点数 = {probe['target_sum']:.0f}"
    )
    if probe["skipped"]:
        print("跳过：" + "，".join(f"{s['file']}（{s['reason']}）" for s in probe["skipped"]))
    print()

    noise = section_n0(groups)
    n1 = section_n1(rounds, measured)
    if not n1["matches_production"]:
        for item in n1["mismatches"]:
            print(
                f"N1 差异：round {item['round_index']} ({item['phase_id']}) "
                f"生产 {item['production']} / 重放 {item['replayed']}"
            )
        print("N1 未复现，停止。")
        return 1

    n2 = section_n2(measured, noise["sem"], production)
    mde_doc, power_doc = section_n3(measured, noise["sem"])
    stop = section_n4(noise["sem"])
    diffs = section_n5(measured, noise["sem"])

    accepts_count = [cell["n_accept"] for cell in n2["cells"]]
    fewest = [c for c in n2["cells"] if c["n_accept"] == min(accepts_count)]
    most = [c for c in n2["cells"] if c["n_accept"] == max(accepts_count)]
    fewest_text = "、".join(f"(N={c['N']}, k={c['k']})" for c in fewest)
    most_text = "、".join(f"(N={c['N']}, k={c['k']})" for c in most)

    print("结论")
    print(
        f"N1 判据复现：{'逐轮一致' if n1['matches_production'] else '存在差异'}，"
        f"差异轮次 = {len(n1['mismatches'])}。"
    )
    print(
        f"N2 接受次数最少 {min(accepts_count)} 次（{fewest_text}），"
        f"最多 {max(accepts_count)} 次（{most_text}）。"
    )
    print(
        f"N3 MDE(1) = {mde_doc['table'][0]['mde']:.4f}，"
        f"MDE(5) = {mde_doc['table'][2]['mde']:.4f}。"
    )

    payload = {
        "schema": SCHEMA,
        "git_head": git_head(),
        "inputs": {
            "rounds": {
                "path": str(ROUNDS_PATH.relative_to(ROOT)).replace("\\", "/"),
                "lines": len(rounds),
                "phase_ids": [str(entry["phase_id"]) for entry in rounds],
                "decisions": [str(entry["decision"]) for entry in rounds],
                "measured_score": measured,
            },
            "capture": {
                "path": str(CAPTURE_DIR.relative_to(ROOT)).replace("\\", "/"),
                **probe,
            },
            "grid": {
                "centre_xy": list(CENTRE_XY),
                "span": SPAN,
                "half_width": HALF_WIDTH,
                "half_height": HALF_HEIGHT,
            },
        },
        "noise": noise,
        "replay_production": n1,
        "replay_grid": n2,
        "mde": mde_doc,
        "power": power_doc,
        "stop_rule": stop,
        "round_diffs": diffs,
    }
    write_json(args.out, payload)
    elapsed = time.perf_counter() - started
    print()
    print(f"JSON  {args.out.relative_to(ROOT)}")
    print(f"耗时 {elapsed:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
