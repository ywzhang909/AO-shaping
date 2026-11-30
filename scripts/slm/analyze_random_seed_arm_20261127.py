"""离线分析随机相位起步验证变体并渲染远端 CCD 光斑 GIF（2026-11-27，只读）。

输入是 ``scripts/slm/shape_transition_timing_20261106.py --execute`` 落盘的单个变体目录
（``iterations/*.jsonl`` / ``timing.jsonl`` / ``plan.json`` / ``phase/measured_*.npy`` /
``device_log.json``）。本脚本不 import 任何设备驱动、不打开硬件，只读取已落盘文件。

输出（写到 ``--out``）::

    randseed_summary.csv / randseed_summary.json   到三级指标的时间与最小实测 CV
    fig_randseed_cv_vs_time.png                    随机起步变体 vs 零相位基线对照
    figures/ccd_randseed_<label>.gif                远端 CCD 光斑动态图（逐块标题）

用法::

    .venv\\Scripts\\python.exe scripts/slm/analyze_random_seed_arm_20261127.py \\
        --run r1=dump/data_debug/time_to_target_20261127/random_seed_r1 \\
        --baseline dump/data_debug/time_to_target_20261127/matrix/fwd-A1-Z1 \\
        --out report/shape_trials/time_to_target_20261127
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

from analyze_time_to_target_20261127 import (
    THRESHOLDS,
    analyse_run,
    load_rows,
)

DEFAULT_OUT = ROOT / "report/shape_trials/time_to_target_20261127"
# 2026-11-27 变体已因 origin_xy 失配归档到 dump；离线只读分析默认指向归档。
DEFAULT_BASELINE = ROOT / "dump/data_debug/time_to_target_20261127/matrix/fwd-A1-Z1"
GIF_WINDOW_PX = 320
GIF_FPS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True,
                        metavar="LABEL=DIR", help="变体标签=落盘目录，可重复")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help="零相位基线变体目录（用于 CV 对照图）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def parse_runs(items: list[str]) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"--run 需要 LABEL=DIR 形式: {item}")
        label, raw = item.split("=", 1)
        path = Path(raw)
        if not path.is_dir():
            raise ValueError(f"变体目录不存在: {path}")
        runs.append((label, path))
    return runs


def write_summary(runs: list[tuple[str, Path]], out: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for label, run_dir in runs:
        record = analyse_run(run_dir, run_dir.parent, list(THRESHOLDS.values()))
        record["label"] = label
        timing = run_dir / "timing.jsonl"
        first_timing = (json.loads(timing.read_text(encoding="utf-8").splitlines()[0])
                        if timing.is_file() else {})
        record["random_seed_rms"] = first_timing.get("seed_source")
        records.append(record)
    fields = [
        "label", "arm", "mode", "frames", "settle_s", "exposure_ms",
        "check_every", "checkpoint", "phase_rms_cap", "side", "blocks",
        "min_measured_cv", "final_model_cv", "peak_dn", "max_saturated_px",
        "stop_reason", "seconds", "random_seed_rms",
    ]
    for name in THRESHOLDS:
        fields.extend([f"reach_{name}_block", f"reach_{name}_s"])
    with (out / "randseed_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    payload = [{k: v for k, v in r.items() if k != "_rows"} for r in records]
    (out / "randseed_summary.json").write_text(
        json.dumps({"runs": payload}, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def plot_comparison(records: list[dict[str, Any]], baseline: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    if baseline.is_dir():
        rows = load_rows(baseline)
        times = [float(r["seconds_from_shape_start"]) for r in rows
                 if r.get("measured_cv") is not None]
        cvs = [float(r["measured_cv"]) for r in rows
               if r.get("measured_cv") is not None]
        ax.plot(times, cvs, "o-", ms=3, color="#a0aec0", lw=1.6,
                label=f"零相位基线（{baseline.name}）")
    for rec in records:
        rows = rec["_rows"]
        times = [float(r["seconds_from_shape_start"]) for r in rows
                 if r.get("measured_cv") is not None]
        cvs = [float(r["measured_cv"]) for r in rows
               if r.get("measured_cv") is not None]
        ax.plot(times, cvs, "o-", ms=3, lw=1.8, label=f"随机相位起步（{rec['label']}）")
    for name, threshold in THRESHOLDS.items():
        ax.axhline(threshold, ls="--", lw=1, color="#718096", alpha=0.7)
        ax.text(0.01, threshold, f" {name} {threshold}", transform=ax.get_yaxis_transform(),
                va="bottom", fontsize=8, color="#4a5568")
    ax.set_xlabel("变体内墙钟时间 (s)")
    ax.set_ylabel("实测核心 CV")
    ax.set_yscale("log")
    ax.set_title("随机相位起步 vs 零相位起步：实测核心 CV 收敛对照")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig_randseed_cv_vs_time.png", dpi=150)
    plt.close(fig)


def _frame_image(frame: np.ndarray, centre: tuple[int, int]) -> Image.Image:
    h, w = frame.shape
    half = GIF_WINDOW_PX // 2
    r0 = int(np.clip(centre[0] - half, 0, max(0, h - GIF_WINDOW_PX)))
    c0 = int(np.clip(centre[1] - half, 0, max(0, w - GIF_WINDOW_PX)))
    crop = frame[r0:r0 + GIF_WINDOW_PX, c0:c0 + GIF_WINDOW_PX].astype(np.float32)
    disp = np.log10(1.0 + np.clip(crop, 0, None))
    lo, hi = float(disp.min()), float(disp.max())
    scaled = np.zeros_like(disp, dtype=np.uint8)
    if hi > lo:
        scaled = ((disp - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(scaled, mode="L").convert("RGB")


def _frame_block(path: Path) -> int:
    """从 ``measured_<i>_<shape>_block<N>.npy`` 提取真实块号（避免字典序 1,10,11,2…）。"""
    suffix = path.stem.rsplit("block", 1)[-1]
    try:
        return int(suffix)
    except ValueError:
        return 0


def render_gif(label: str, run_dir: Path, out: Path) -> Path | None:
    frames = sorted((run_dir / "phase").glob("measured_*.npy"), key=_frame_block)
    if not frames:
        return None
    rows = load_rows(run_dir)
    first = np.load(frames[0])
    centre = tuple(int(v) for v in np.unravel_index(int(np.argmax(first)), first.shape))
    images: list[Image.Image] = []
    for path in frames:
        stem = path.stem
        suffix = stem.rsplit("block", 1)[-1]
        try:
            block = int(suffix)
        except ValueError:
            block = len(images)
        img = _frame_image(np.load(path), centre)
        row = next((r for r in rows if int(r["iter"]) // 10 == block), None)
        if row is None and rows:
            row = rows[min(block, len(rows) - 1)]
        cv = row.get("measured_cv") if row else None
        sec = row.get("seconds_from_shape_start") if row else None
        title = (f"{label} block {block:02d} | CV {cv if cv is not None else 'n/a'} "
                 f"| t {sec if sec is not None else 'n/a'}s")
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, GIF_WINDOW_PX, 16), fill=(12, 16, 24))
        draw.text((5, 3), title, fill=(240, 244, 250))
        images.append(img)
    gif_dir = out / "figures"
    gif_dir.mkdir(parents=True, exist_ok=True)
    gif_path = gif_dir / f"ccd_randseed_{label}.gif"
    images[0].save(gif_path, save_all=True, append_images=images[1:],
                   duration=int(1000 / GIF_FPS), loop=0, optimize=False)
    return gif_path


def main() -> None:
    args = parse_args()
    runs = parse_runs(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    records = write_summary(runs, args.out)
    plot_comparison(records, args.baseline, args.out)
    for label, run_dir in runs:
        path = render_gif(label, run_dir, args.out)
        print(f"GIF {label}: {path if path else '无实测帧'}")
    for rec in records:
        print(f"{rec['label']}: minCV={rec['min_measured_cv']}, "
              f"stop={rec['stop_reason']}, reach0.529={rec['reach_历史最佳CV_s']}")
    print(f"完成 -> {args.out}")


if __name__ == "__main__":
    main()
