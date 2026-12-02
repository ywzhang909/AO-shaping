"""2026-11-30 MIL transfer 闭环报告的数据汇总与出图（离线，不占用设备）。

报告正文是 ``report/shape_trials/mil_transfer_loop_20261130/mil_transfer_loop_20261130.md``。
这里只做两件事，保证报告里的数字与图都能重跑：

* 从 ``artifacts/`` 读回本轮全部定量证据（孪生 A/B 的 ``rounds.jsonl``、2026-11-28
  实验基线 ``rounds.jsonl``、refit 计时 JSON），把报告用到的逐轮值与稳态分段打到
  stdout，便于逐项核对；
* 画出报告唯一的图 ``figures/twin_ab_and_refit_20261130.png``（左：孪生 A/B 实测
  分数逐轮；右：refit 稳态分段墙钟，模式基缓存开/关对照）。

数字全部来自 artifacts，不在这里重算闭环：孪生与实验的采样各有自己的入口脚本
（``mil_transfer_twin_bench_20261130.py`` / ``mil_transfer_rounds_20261130.py``），
本脚本只做呈现，因此改动这里不会改到任何被测行为。
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

REPO = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO / "report" / "shape_trials" / "mil_transfer_loop_20261130"
DEFAULT_ARTIFACTS = REPORT_DIR / "artifacts"
DEFAULT_FIGURE = REPORT_DIR / "figures" / "twin_ab_and_refit_20261130.png"

TWIN_DEFAULT = "twin_ab_default_rounds.jsonl"
TWIN_WIDE = "twin_ab_wide_rounds.jsonl"
REAL_BASELINE = "real_baseline_rounds_20261128.jsonl"
REFIT_CACHE = "refit_timing_cache.json"
REFIT_NOCACHE = "refit_timing_nocache.json"


def load_rounds(path: Path) -> list[dict[str, Any]]:
    """读一条一行 JSON 的 ``rounds.jsonl``；空行忽略。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少产物：{path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"产物为空：{path}")
    return rows


def steady_refits(document: dict[str, Any]) -> list[dict[str, Any]]:
    """稳态 refit 行：丢掉 index 0。

    ``refit#0`` 含首次 CUDA 上下文与算子编译预热，两组之间差 10 s 量级，与缓存
    无关；只有 ``index >= 1`` 才是同一条件下可比的分段墙钟。
    """
    refits = document.get("refits") or []
    return [row for row in refits if int(row.get("index", 0)) >= 1]


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def print_tables(artifacts: Path) -> dict[str, Any]:
    """把报告正文引用的数字打到 stdout，返回图中要用的聚合值。"""
    twin_default = load_rounds(artifacts / TWIN_DEFAULT)
    twin_wide = load_rounds(artifacts / TWIN_WIDE)
    baseline = load_rounds(artifacts / REAL_BASELINE)

    logger.info("== 孪生 A/B 逐轮（measured_score 越低越好；12 bit / full_scale=4095）==")
    for name, rows in (("default 0.35/0.2", twin_default), ("wide 0.6/0.35", twin_wide)):
        logger.info("-- {}", name)
        for row in rows:
            measured = row.get("measured_score")
            predicted = row.get("predicted_score")
            logger.info(
                "r{:02d} {} measured={} predicted={} peak={:.0f} step_rms={} gate={} {}",
                int(row["round_index"]),
                str(row["decision"]),
                "None" if measured is None else f"{float(measured):.4f}",
                "None" if predicted is None else f"{float(predicted):.4f}",
                float(row["peak"]),
                "None" if row.get("phase_step_rms") is None else f"{float(row['phase_step_rms']):.4f}",
                bool(row.get("gate_ok")),
                ",".join(row.get("gate_reasons") or []),
            )

    logger.info("== 2026-11-28 实验基线逐阶段（ms）==")
    for row in baseline:
        logger.info(
            "r{:02d} {} measured={:.4f} apply={} capture={:.1f} ccd={:.1f} candidate={} fit={}",
            int(row["round_index"]),
            str(row["decision"]),
            float(row["measured_score"]),
            "None" if row.get("apply_phase_ms") is None else f"{float(row['apply_phase_ms']):.1f}",
            float(row["capture_ms"]),
            float(row["ccd_capture_ms"]),
            "None" if row.get("candidate_ms") is None else f"{float(row['candidate_ms']):.1f}",
            "None" if row.get("fit_ms") is None else f"{float(row['fit_ms']):.1f}",
        )
    medians = {
        key: _median([float(row[key]) for row in baseline if isinstance(row.get(key), (int, float))])
        for key in ("apply_phase_ms", "capture_ms", "ccd_capture_ms", "candidate_ms", "fit_ms")
    }
    logger.info("基线中位：{}", {k: round(v, 1) for k, v in medians.items()})

    cache_doc = json.loads((artifacts / REFIT_CACHE).read_text(encoding="utf-8"))
    nocache_doc = json.loads((artifacts / REFIT_NOCACHE).read_text(encoding="utf-8"))
    cache_steady = steady_refits(cache_doc)
    nocache_steady = steady_refits(nocache_doc)
    if not cache_steady or not nocache_steady:
        raise ValueError("refit 计时产物里没有稳态行（index>=1）")

    logger.info("== refit 稳态分段（mode_basis_cache 开/关，同一份 22 行会话）==")
    for name, rows in (("cache=off", nocache_steady), ("cache=on", cache_steady)):
        for row in rows:
            logger.info(
                "{} refit#{} total={:.3f}s build={:.3f}s loss={:.3f}s calls={} status={}",
                name,
                int(row["index"]),
                float(row["total_s"]),
                float(row["build_s"]),
                float(row["loss_s"]),
                int(row["loss_calls"]),
                str(row["status"]),
            )

    build_off = _median([float(row["build_s"]) for row in nocache_steady])
    build_on = _median([float(row["build_s"]) for row in cache_steady])
    loss_med = _median([float(row["loss_s"]) for row in cache_steady])
    total_off = _median([float(row["total_s"]) for row in nocache_steady])
    total_on = _median([float(row["total_s"]) for row in cache_steady])
    logger.info(
        "build 中位 {:.3f}s -> {:.3f}s（{:.2f}x）；loss {:.3f}s；total {:.3f}s -> {:.3f}s",
        build_off,
        build_on,
        build_off / build_on,
        loss_med,
        total_off,
        total_on,
    )

    return {
        "twin_default": twin_default,
        "twin_wide": twin_wide,
        "build_off": build_off,
        "build_on": build_on,
        "loss": loss_med,
        "total_off": total_off,
        "total_on": total_on,
    }


def plot(summary: dict[str, Any], path: Path) -> None:
    """画报告唯一的图：孪生 A/B 收敛 + refit 稳态分段。"""
    plt.rcParams["font.sans-serif"] = [
        font
        for font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
        if any(font == entry.name for entry in matplotlib.font_manager.fontManager.ttflist)
    ] or ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    axis = axes[0]
    for key, label, style in (
        ("twin_default", "默认 max_step_rad=0.35 / cap=0.2", "-o"),
        ("twin_wide", "max_step_rad=0.6 / cap=0.35", "-s"),
    ):
        rows = summary[key]
        axis.plot(
            [int(row["round_index"]) for row in rows],
            [np.nan if row.get("measured_score") is None else float(row["measured_score"]) for row in rows],
            style,
            label=label,
            markersize=4,
        )
        predicted = [
            (int(row["round_index"]), float(row["predicted_score"]))
            for row in rows
            if row.get("predicted_score") is not None
        ]
        if predicted:
            axis.plot(
                [point[0] for point in predicted],
                [point[1] for point in predicted],
                ":",
                alpha=0.5,
            )
    axis.set_xlabel("闭环轮次")
    axis.set_ylabel("实测分数（1−corr+relative_l2，越低越好）")
    axis.set_title("数字孪生 A/B：实测分数逐轮（虚线=模型预测）")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7.5)

    axis = axes[1]
    labels = ["build（缓存关）", "build（缓存开）", "loss 40 步"]
    values = [summary["build_off"], summary["build_on"], summary["loss"]]
    bars = axis.bar(labels, values, color=["#c44", "#2a7", "#37a"])
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.2f}s",
            ha="center",
            fontsize=9,
        )
    axis.set_ylabel("稳态单次 refit 分段墙钟（s）")
    axis.set_title("refit 稳态分段（22 行数据，CUDA）")
    axis.set_ylim(0, max(values) * 1.25)
    axis.grid(axis="y", alpha=0.3)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    logger.info("图已写出：{}（{} bytes）", path, path.stat().st_size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="2026-11-30 MIL transfer 闭环报告：汇总 artifacts 并重画报告图（离线）。"
    )
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS, help="产物目录")
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE, help="输出图路径")
    parser.add_argument("--no-plot", action="store_true", help="只打表，不出图")
    args = parser.parse_args(argv)

    try:
        summary = print_tables(args.artifacts)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("产物不完整，未出图：{}", exc)
        return 2
    if not args.no_plot:
        plot(summary, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
