# -*- coding: utf-8 -*-
"""Figure for the Phase B candidate report: both metric paths per candidate.

Two panels: (left) validation correlation median, (right) relative L2 median.
For each candidate two bars compare the refit path (PhysicalForwardFit) and the
deployed-forward path (FrozenDefocusForward).  Reproducible, offline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_LABELS = {
    "C0": "基线未修正",
    "C1": "相位极性取反",
    "C2": "中心补零布局",
    "C3": "极性+布局",
    "C4": "组合+PSFσ拟合",
    "C4g0.5": "组合 增益0.5",
    "C4g1.5": "组合 增益1.5",
    "C4r1.05": "组合 配准1.05",
    "C5": "组合 光瞳R262",
    "C5-R240": "光瞳R240",
    "C5-R250": "光瞳R250",
    "C5-R270": "光瞳R270",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    dec = json.loads(args.decisions.read_text(encoding="utf-8"))
    rows = [r for r in dec["rows"]]
    ids = [r["id"] for r in rows]
    labels = [_LABELS.get(i, i) for i in ids]

    refit_corr = [r["refit_path"]["correlation"] if r["refit_path"] else np.nan for r in rows]
    dfwd_corr = [r["deployed_forward"]["correlation_median"] if r["deployed_forward"] else np.nan for r in rows]
    refit_l2 = [r["refit_path"]["relative_l2"] if r["refit_path"] else np.nan for r in rows]
    dfwd_l2 = [r["deployed_forward"]["relative_l2_median"] if r["deployed_forward"] else np.nan for r in rows]

    x = np.arange(len(ids))
    w = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))

    ax1.bar(x - w / 2, refit_corr, w, label="训练路径 (PhysicalForwardFit)", color="#4C78A8")
    ax1.bar(x + w / 2, dfwd_corr, w, label="部署前向 (FrozenDefocusForward)", color="#F58518")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax1.set_ylabel("validation 相关中位")
    ax1.set_title("(a) 相关中位（越高越好）")
    ax1.set_ylim(0.955, 0.995)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w / 2, refit_l2, w, label="训练路径 (PhysicalForwardFit)", color="#4C78A8")
    ax2.bar(x + w / 2, dfwd_l2, w, label="部署前向 (FrozenDefocusForward)", color="#F58518")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax2.set_ylabel("validation 相对 L2 中位")
    ax2.set_title("(b) 相对 L2 中位（越低越好）")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Phase B 候选矩阵：两条指标口径的 validation 中位（7 条单模 +0.10）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
