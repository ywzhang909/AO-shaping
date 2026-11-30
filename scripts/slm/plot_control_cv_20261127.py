"""绘制 2026-11-27 历史成功配方与今日两控制变体的实测核心 CV 对照图（离线只读）。

读取已落盘的 ``iterations/*.jsonl``，不 import 设备驱动、不打开硬件。
输出：``report/shape_trials/time_to_target_20261127/fig_control_cv_vs_time.png``。

用法::

    .venv\\Scripts\\python.exe scripts/slm/plot_control_cv_20261127.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

from analyze_time_to_target_20261127 import THRESHOLDS, load_rows

OUT_ROOT = ROOT / "report/shape_trials/time_to_target_20261127"
HIST = ROOT / "data/debug/slm_transfer/shape_transition_20261107_randseed"
# 今日 3 个变体因 origin_xy 失配已归档到 dump；本脚本离线只读，指向归档位置。
TODAY = [
    ("历史配方/今日 400 px·0.08 ms",
     ROOT / "dump/data_debug/time_to_target_20261127/side400_exp008", "#3182ce"),
    ("历史配方/今日 400 px·0.5 ms",
     ROOT / "dump/data_debug/time_to_target_20261127/side400_exp05", "#dd6b20"),
    ("61 px·随机起步 R1",
     ROOT / "dump/data_debug/time_to_target_20261127/random_seed_r1", "#38a169"),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    if HIST.is_dir():
        rows = load_rows(HIST)
        ax.plot([r["seconds_from_shape_start"] for r in rows],
                [r["measured_cv"] for r in rows], "o-", ms=3, lw=2,
                color="#805ad5", label="历史 400 px·0.5 ms·8-bit（CV 0.529）")
    for label, directory, color in TODAY:
        rows = load_rows(directory)
        ax.plot([r["seconds_from_shape_start"] for r in rows],
                [r["measured_cv"] for r in rows], "o-", ms=3, lw=1.8,
                color=color, label=label)
    for name, threshold in THRESHOLDS.items():
        ax.axhline(threshold, ls="--", lw=1, color="#718096", alpha=0.7)
        ax.text(0.01, threshold, f" {name} {threshold}",
                transform=ax.get_yaxis_transform(), va="bottom",
                fontsize=8, color="#4a5568")
    ax.set_xlabel("变体内墙钟时间 (s)")
    ax.set_ylabel("实测核心 CV")
    ax.set_yscale("log")
    ax.set_title("历史成功配方在今日设备上的对照（400 px / 61 px，随机起步 RMS 1.5）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    target = OUT_ROOT / "fig_control_cv_vs_time.png"
    fig.savefig(target, dpi=150)
    plt.close(fig)
    print(target.relative_to(ROOT))


if __name__ == "__main__":
    main()
