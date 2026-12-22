#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 ``ablation_raw.json`` 画成报告用 PNG（纯 matplotlib，Agg 后端）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "data" / "debug" / "ablation_mosquito_tracker_20261221"
RAW = json.loads((OUT / "ablation_raw.json").read_text(encoding="utf-8"))
BASE = RAW["variants"]["baseline_all_on"]
STAGES = list(RAW["meta"]["stage_labels"].keys())

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 1) 逐阶段耗时构成
fig, ax = plt.subplots(figsize=(9, 4.2))
means = [BASE["timing_ms"]["stages"][s]["mean"] for s in STAGES]
p95s = [BASE["timing_ms"]["stages"][s]["p95"] for s in STAGES]
x = range(len(STAGES))
ax.bar([i - 0.2 for i in x], means, width=0.4, label="均值")
ax.bar([i + 0.2 for i in x], p95s, width=0.4, label="P95")
ax.set_xticks(list(x))
ax.set_xticklabels(STAGES, rotation=25, ha="right", fontsize=8)
ax.set_ylabel("每帧耗时 (ms)")
ax.set_title(f"全开基线逐阶段耗时（{BASE['timing_ms']['per_frame']['mean']:.1f} ms/帧，"
             "单机离线 CPU 口径）", fontsize=10)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "stage_timing.png", dpi=160)
plt.close(fig)

# 2) 各组开关的精度-耗时权衡
fig, ax = plt.subplots(figsize=(8.2, 5))
marks = {
    "A_背景策略": "o", "B_增强": "s", "C_门限组": "^",
    "D_检测后过滤": "D", "E_整帧门控": "v", "F_补检外来": "P",
    "G_关联": "X", "H_运动门控": "*", "I_性能口径": "h",
}
for key, row in RAW["variants"].items():
    if key == "baseline_all_on":
        continue
    acc = row["accuracy"]
    ax.scatter(
        row["timing_ms"]["per_frame"]["mean"], acc["f1"],
        marker=marks.get(row["group"], "o"), label=row["group"], alpha=0.8,
    )
ax.scatter(BASE["timing_ms"]["per_frame"]["mean"],
           BASE["accuracy"]["f1"],
           marker="*", s=260, color="black", label="全开基线")
ax.set_xlabel("每帧耗时 (ms)")
ax.set_ylabel("对权威观测的 F1（8 px 容差）")
ax.set_title("各开关：精度与耗时的权衡（越左上越好）", fontsize=10)
handles, labels = ax.get_legend_handles_labels()
uniq: dict[str, object] = {}
for h, l in zip(handles, labels):
    uniq.setdefault(l, h)
ax.legend(uniq.values(), uniq.keys(), fontsize=7, ncol=2)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "accuracy_vs_time.png", dpi=160)
plt.close(fig)

# 3) 阈值扫描
fig, ax = plt.subplots(figsize=(8, 4))
thr_keys = [k for k in RAW["variants"] if k.startswith("C_thr")]
thr_keys.sort(key=lambda k: float(k[len("C_thr"):]))
thr_vals = [float(k[len("C_thr"):]) for k in thr_keys]
f1 = [RAW["variants"][k]["accuracy"]["f1"] for k in thr_keys]
tg = [RAW["variants"][k]["accuracy"]["frames_with_target"] for k in thr_keys]
ax2 = ax.twinx()
ax.plot(thr_vals, f1, "o-", label="F1（8 px 容差）")
ax.set_xlabel("归一化门限 thr")
ax.set_ylabel("F1（8 px 容差）")
ax2.plot(thr_vals, tg, "s--", color="tab:orange", label="目标帧数")
ax2.set_ylabel("目标帧数（基线 253）")
ax.axvline(0.32, color="gray", ls=":", label="默认 0.32")
ax.set_title("归一化门限扫描（其余配置同基线）", fontsize=10)
ax.grid(alpha=0.3)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "threshold_sweep.png", dpi=160)
plt.close(fig)

print("png done:", sorted(p.name for p in OUT.glob("*.png")))
