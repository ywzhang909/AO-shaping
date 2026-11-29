"""离线汇总 2026-11-27 到目标时间实验的逐块记录并绘图。

只读取已落盘的 ``iterations/*.jsonl``、``timing.jsonl``、``plan.json`` 与
``phase/measured_*.npy``；不打开任何设备。默认把产物写入
``report/shape_trials/time_to_target_20261127/``。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
# 2026-11-27 的 7 个变体均在 origin_xy 失配下采集，已归档到 dump（嫌疑数据，
# 只移不删）。本脚本是离线只读分析器，默认指向归档位置以保持历史图件可复现；
# 重采数据请用 --root 显式指向新目录。
DEFAULT_ROOT = ROOT / "dump/data_debug/time_to_target_20261127"
DEFAULT_OUT = ROOT / "report/shape_trials/time_to_target_20261127"
THRESHOLDS = {
    "历史中位CV": 1.8796,
    "历史最佳CV": 0.529,
    "接收阈值CV": 0.10,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--thresholds", nargs=3, type=float,
                        default=list(THRESHOLDS.values()))
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((run_dir / "iterations").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def first_reach(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any] | None:
    for row in rows:
        cv = row.get("measured_cv")
        if cv is not None and float(cv) <= threshold:
            return row
    return None


def saturation_max(run_dir: Path) -> tuple[int | None, int | None]:
    files = sorted((run_dir / "phase").glob("measured_*.npy"))
    if not files:
        return None, None
    peak_values: list[int] = []
    saturated: list[int] = []
    for path in files:
        frame = np.load(path)
        peak_values.append(int(frame.max()))
        saturated.append(int((frame >= 4095).sum()))
    return max(peak_values), max(saturated)


def analyse_run(run_dir: Path, data_root: Path, thresholds: list[float]) -> dict[str, Any]:
    rows = load_rows(run_dir)
    timing_path = run_dir / "timing.jsonl"
    timings: list[dict[str, Any]] = []
    if timing_path.is_file():
        timings = [json.loads(line) for line in
                   timing_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    plan = load_json(run_dir / "plan.json")
    peak, sat = saturation_max(run_dir)
    record: dict[str, Any] = {
        "arm": str(run_dir.relative_to(data_root)).replace("\\", "/"),
        "mode": plan.get("mode"),
        "frames": plan.get("frames"),
        "settle_s": plan.get("settle_s"),
        "exposure_ms": plan.get("exposure_ms"),
        "check_every": plan.get("check_every"),
        "checkpoint": plan.get("checkpoint"),
        "phase_rms_cap": plan.get("phase_rms_cap"),
        "side": plan.get("side"),
        "blocks": len(rows),
        "min_measured_cv": min((float(r["measured_cv"]) for r in rows
                                if r.get("measured_cv") is not None), default=None),
        "final_model_cv": rows[-1].get("model_cv") if rows else None,
        "peak_dn": peak,
        "max_saturated_px": sat,
        "stop_reason": timings[0].get("stop_reason") if timings else None,
        "seconds": timings[0].get("seconds") if timings else None,
    }
    for name, threshold in zip(THRESHOLDS, thresholds):
        hit = first_reach(rows, threshold)
        record[f"reach_{name}_block"] = hit.get("iter") if hit else None
        record[f"reach_{name}_s"] = hit.get("seconds_from_shape_start") if hit else None
    record["_rows"] = rows
    return record


def write_summary(records: list[dict[str, Any]], out: Path, thresholds: list[float]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fields = [
        "arm", "mode", "frames", "settle_s", "exposure_ms", "check_every",
        "checkpoint", "phase_rms_cap", "side", "blocks", "min_measured_cv",
        "final_model_cv", "peak_dn", "max_saturated_px", "stop_reason", "seconds",
    ]
    for name in THRESHOLDS:
        fields.extend([f"reach_{name}_block", f"reach_{name}_s"])
    with (out / "timing_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    payload = [{k: v for k, v in r.items() if k != "_rows"} for r in records]
    (out / "timing_summary.json").write_text(
        json.dumps({"thresholds": dict(zip(THRESHOLDS, thresholds)), "runs": payload},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def plot_curves(records: list[dict[str, Any]], out: Path, thresholds: list[float]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, mode in zip(axes, ("model", "anchored")):
        for record in records:
            if record["mode"] != mode:
                continue
            x = [float(r["seconds_from_shape_start"]) for r in record["_rows"]]
            y = [float(r["measured_cv"]) for r in record["_rows"]
                 if r.get("measured_cv") is not None]
            ax.plot(x, y, marker="o", ms=3.2, lw=1.4, label=record["arm"])
        for name, threshold in zip(THRESHOLDS, thresholds):
            ax.axhline(threshold, ls="--", lw=0.9, alpha=0.7,
                       label=f"{name} {threshold:g}")
        ax.set_title(f"{'正向 model' if mode == 'model' else '逆向 anchored'}：实测核心 CV")
        ax.set_xlabel("自形状开始 / s")
        ax.set_ylabel("实测核心 CV（越低越好）")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig_cv_vs_time.png", dpi=170)
    plt.close(fig)


def plot_round1_cv(sweep_dir: Path, out: Path) -> None:
    """第 1 轮 lr 扫描：固定 61 px 方形掩膜内 CV 随迭代变化。"""
    if not (sweep_dir / "flat").is_dir():
        return
    flat_files = sorted((sweep_dir / "flat").glob("*.npz"))
    if not flat_files:
        return
    base = np.load(flat_files[0])["frame"]
    row, col = (int(v) for v in np.unravel_index(int(np.argmax(base)), base.shape))
    ys, xs = np.ogrid[:base.shape[0], :base.shape[1]]
    core = (np.abs(xs - col) <= 30) & (np.abs(ys - row) <= 30)
    labels = ("lr_0p02", "lr_0p05", "lr_0p08", "lr_0p12")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    flat_cv = [float(np.load(p)["frame"][core].std() /
                     np.load(p)["frame"][core].mean()) for p in flat_files]
    ax.axhline(1.8796, color="#999999", ls="--", lw=1.2, label="历史中位 CV 1.8796")
    ax.plot(range(len(flat_cv)), flat_cv, color="#777777", marker="s",
            ms=4, lw=1.2, label="平场参考")
    for label in labels:
        vals: list[float] = []
        iters: list[int] = []
        for path in sorted((sweep_dir / label).glob("*.npz")):
            frame = np.load(path)["frame"]
            vals.append(float(frame[core].std() / frame[core].mean()))
            iters.append(int(path.stem.split("_")[1]))
        ax.plot(iters, vals, marker="o", ms=3.2, lw=1.4, label=label.replace("lr_", "lr="))
    ax.set_xlabel("迭代")
    ax.set_ylabel("固定 61 px 方形掩膜内 CV")
    ax.set_title("第 1 轮：四个学习率的远场均匀度（越低越好）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_round1_cv.png", dpi=170)
    plt.close(fig)


def plot_bars(records: list[dict[str, Any]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.4))
    names = [r["arm"] for r in records]
    values = [r["reach_历史中位CV_s"] for r in records]
    colors = ["#2b6cb0" if r["mode"] == "model" else "#c05621" for r in records]
    plotted = [0.0 if v is None else float(v) for v in values]
    ax.bar(range(len(records)), plotted, color=colors)
    for i, value in enumerate(values):
        label = "未达到" if value is None else f"{value:.1f} s"
        ax.text(i, plotted[i] + 0.5, label, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(records)), names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("首次达到历史中位 CV≤1.8796 的秒数")
    ax.set_title("各变体到历史中位整形指标的时间（0 s 表示首块前已达到，见报告口径说明）")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig_time_to_target.png", dpi=170)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    runs = sorted({p.parent.parent for p in args.root.glob("**/iterations/*.jsonl")})
    records = [analyse_run(run, args.root, args.thresholds) for run in runs]
    if not records:
        print("未找到 iterations/*.jsonl；无需绘图")
        return 2
    write_summary(records, args.out, args.thresholds)
    plot_curves(records, args.out, args.thresholds)
    plot_bars(records, args.out)
    plot_round1_cv(args.root / "frames1", args.out)
    print(f"完成: {len(records)} 变体 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
