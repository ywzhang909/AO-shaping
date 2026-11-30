"""从最新实测会话 journal.json 生成分阶段耗时图（纯离线）。

输出：../figures/fig13_stage_timing.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = Path("data/debug/slm_transfer/20261124_200949/journal.json")


def main() -> None:
    entries = json.loads(JOURNAL.read_text(encoding="utf-8"))
    rows = []
    for entry in entries:
        if "end" not in entry:
            continue
        duration = (entry["end"]["monotonic_ns"] - entry["monotonic_ns"]) / 1e9
        rows.append((entry["stage"], duration))
    labels = [
        {
            "capture": "采集 capture",
            "fit": "参数拟合 fit",
            "CCD_model_blocks": "模型模块",
            "CCD_anchored_blocks": "锚定模块",
            "nominal_initialization": "标称初始化",
            "raw_data_audit": "原始数据审计",
            "summary": "汇总",
        }.get(r[0], r[0])
        for r in rows
    ]
    values = [r[1] for r in rows]

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
    bars = ax.barh(labels[::-1], values[::-1], color=["#2A9D8F" if v == max(values) else "#1F3A5F" for v in values[::-1]])
    for bar, value in zip(bars, values[::-1]):
        ax.text(value + 1.2, bar.get_y() + bar.get_height() / 2, f"{value:.1f} s", va="center", fontsize=10)
    ax.set_xlabel("耗时 (s)，主机（host）调用口径")
    ax.set_title("2026-11-24 实测会话分阶段耗时：采集 84.3 s 占 40%")
    ax.set_xlim(0, max(values) * 1.18)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = ROOT / "figures" / "fig13_stage_timing.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
