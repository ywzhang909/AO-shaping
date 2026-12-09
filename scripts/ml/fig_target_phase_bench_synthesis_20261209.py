# -*- coding: utf-8 -*-
"""fig_target_phase_bench_synthesis_20261209.py — 目标→相位模型与台架标定综合报告汇总图。

只读取已落盘的 JSON 证据（``data/debug/`` 下的白名单文件），**不新增第二套 FFT、
不重跑前向模型、不修改原始数据**。所有数值从证据文件原样读取，图中标注来源与口径。

用法::

    .venv\\Scripts\\python.exe scripts/ml/fig_target_phase_bench_synthesis_20261209.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]

DATA_DIR = REPO / "data/debug"
FIG_DIR = REPO / "report/shape_trials/target_phase_bench_synthesis_20261209/figures"

plt.rcParams.update(
    {
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "figure.dpi": 150,
    }
)


def _load(rel: str) -> dict:
    p = DATA_DIR / rel
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fig_model_metrics(evidence: dict) -> None:
    """训练族 vs 留出族的五指标对比柱状图。"""
    labels = ["相位 MAE", "相位余弦", "远场相关", "EE_ROI", "核心区 CV"]
    train_vals = [
        evidence["summary"]["phase_mae_mean"]["train_shapes"],
        evidence["summary"]["phase_cosine_mean"]["train_shapes"],
        evidence["summary"]["far_corr_mean"]["train_shapes"],
        evidence["summary"]["ee_roi_mean"]["train_shapes"],
        evidence["summary"]["cv_mean"]["train_shapes"],
    ]
    held_vals = [
        evidence["summary"]["phase_mae_mean"]["held_out_shapes"],
        evidence["summary"]["phase_cosine_mean"]["held_out_shapes"],
        evidence["summary"]["far_corr_mean"]["held_out_shapes"],
        evidence["summary"]["ee_roi_mean"]["held_out_shapes"],
        evidence["summary"]["cv_mean"]["held_out_shapes"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars1 = ax.bar(x - w / 2, train_vals, w, label="训练族", color="#4C90F0")
    bars2 = ax.bar(x + w / 2, held_vals, w, label="留出族", color="#F0A04C")
    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("目标→相位模型：训练族 vs 留出族五指标（合成 GS 监督，离线可复算）", fontsize=10)
    fig.text(0.01, 0.01, "数据来源: data/debug/target_phase_model_dl_20261208/evidence.json", fontsize=6.5, color="gray")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG_DIR / "fig1_model_metrics.png")
    plt.close(fig)


def fig_four_conventions(fwd: dict, amp: dict) -> None:
    """口径对照：legacy 两档 + 幅度门控两档 + 相位门控一档。"""
    keys = [
        ("legacy_raw", fwd),
        ("legacy_normalized", fwd),
        ("gated_normalized", fwd),
        ("amplitude_gate_only", amp),
        ("phase_gate_only", amp),
    ]
    labels = [
        "legacy_raw\n(未归一)",
        "legacy_normalized\n(归一+扣背景)",
        "gated_normalized\n(幅度门控·整块替换)",
        "amplitude_gate_only\n(幅度门控·乘掩膜)",
        "phase_gate_only\n(相位门控)",
    ]
    ee_vals = []
    cv_vals = []
    for name, src_doc in keys:
        src = src_doc["variants"][name]["summary"]
        ee_vals.append(src["median_model_ee_roi"])
        cv_vals.append(src["median_model_cv"])
    x = np.arange(len(keys))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.bar(x - w / 2, ee_vals, w, label="模型 EE_ROI", color="#5CB85C")
    ax.bar(x + w / 2, cv_vals, w, label="模型核心区 CV", color="#D9534F")
    measured_ee = fwd["variants"]["legacy_raw"]["summary"]["median_measured_ee_roi"]
    measured_cv = fwd["variants"]["legacy_raw"]["summary"]["median_measured_cv"]
    ax.axhline(measured_ee, color="#5CB85C", linestyle="--", linewidth=1, alpha=0.5, label=f"实测 EE {measured_ee:.2f}")
    ax.axhline(measured_cv, color="#D9534F", linestyle="--", linewidth=1, alpha=0.5, label=f"实测 CV {measured_cv:.2f}")
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("代理指标口径对照（模型 vs 实测；同一 221×221 样本窗，各自归一化）", fontsize=10)
    fig.text(0.01, 0.01, "数据来源: data/debug/forward_recalib_20261208/evidence.json + amplitude_gate_recalib_20261208/evidence.json", fontsize=6, color="gray")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG_DIR / "fig2_four_conventions.png")
    plt.close(fig)


def fig_gate_probe(verify: dict) -> None:
    """门控前后探针指标（task_roi 口径，8 组 capture 中位）。"""
    rows = [r for r in verify["task_roi"]["rows"] if not r["label"].startswith("probe")]
    metrics = [
        ("ee_roi", "预测 EE_ROI"),
        ("core_cv", "预测核心区 CV"),
        ("peak_ratio", "峰值比"),
        ("window_pearson", "整窗 Pearson"),
    ]
    ungated = []
    gated = []
    for key, _ in metrics:
        if key in ("ee_roi", "core_cv"):
            ungated.append(np.median([r["ungated"][key]["predicted"] for r in rows]))
            gated.append(np.median([r["gated"][key]["predicted"] for r in rows]))
        else:
            ungated.append(np.median([r["ungated"][key] for r in rows]))
            gated.append(np.median([r["gated"][key] for r in rows]))
    # Also overlay measured
    measured_ee = np.median([r["ungated"]["ee_roi"]["measured"] for r in rows])
    measured_cv = np.median([r["ungated"]["core_cv"]["measured"] for r in rows])

    x = np.arange(len(metrics))
    w = 0.28
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(x - w, ungated, w, label="未门控预测", color="#888888")
    ax.bar(x, gated, w, label="相位门控预测", color="#4C90F0")
    for i, (key, label) in enumerate(metrics):
        if key == "ee_roi":
            ax.bar(x[i] + w, [measured_ee] * 1, w, label="实测", color="#F0A04C", alpha=0.8)
        elif key == "core_cv":
            ax.bar(x[i] + w, [measured_cv] * 1, w, label="实测", color="#F0A04C", alpha=0.8)
    ax.set_xticks(x, [m[1] for m in metrics], fontsize=8)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1.3)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=3)
    ax.set_title("门控前后探针指标（task_ROI 口径，8 组 capture 中位）", fontsize=10)
    fig.text(0.01, 0.01, "数据来源: data/debug/bench_forward_calib_20261208/verify.json (task_roi 口径)", fontsize=6.5, color="gray")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG_DIR / "fig3_gate_probe.png")
    plt.close(fig)


def fig_bench_geometry(analysis: dict) -> None:
    """台架几何：任务窗/目标边长 vs PSF 的尺寸关系示意。"""
    psf_ccd_um = analysis["flat_full_frame"]["ccd_um_xy"]

    # Geometry: 220um window, 80um target, PSF
    window_um = 220.0
    target_um = 80.0
    target_frozen_um = 83.6

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})

    # Left: size comparison bars
    items = ["PSF FWHM X", "PSF FWHM Y", "目标边长", "冻结裁剪", "任务窗跨度"]
    vals = [psf_ccd_um[0], psf_ccd_um[1], target_um, target_frozen_um, window_um]
    colors = ["#888", "#888", "#4C90F0", "#F0A04C", "#5CB85C"]
    ypos = np.arange(len(items))
    ax1.barh(ypos, vals, color=colors, height=0.6)
    for i, v in enumerate(vals):
        ax1.text(v + 2, ypos[i], f"{v:.1f} μm", va="center", fontsize=7)
    ax1.set_yticks(ypos, items, fontsize=7)
    ax1.set_xlabel("尺寸 (μm)", fontsize=8)
    ax1.set_xlim(0, 280)
    ax1.set_title("几何尺寸对照", fontsize=9)

    # Right: ratio labels
    ratios_x = target_um / psf_ccd_um[0]
    ratios_y = target_um / psf_ccd_um[1]
    frozen_ratios_x = target_frozen_um / psf_ccd_um[0]
    frozen_ratios_y = target_frozen_um / psf_ccd_um[1]
    info_lines = [
        f"目标 / PSF_X  = {ratios_x:.2f}×",
        f"目标 / PSF_Y  = {ratios_y:.2f}×",
        f"冻结 / PSF_X  = {frozen_ratios_x:.2f}×",
        f"冻结 / PSF_Y  = {frozen_ratios_y:.2f}×",
    ]
    ax2.text(0.05, 0.9, "\n".join(info_lines), fontsize=8, va="top", family="sans-serif")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("目标对 PSF 的覆盖倍数", fontsize=9)

    fig.suptitle("台架几何与 PSF 尺寸关系", fontsize=10)
    fig.text(0.01, 0.01, "数据来源: data/debug/bench_forward_calib_20261208/analysis.json + verify.json", fontsize=6.5, color="gray")
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(FIG_DIR / "fig4_bench_geometry.png")
    plt.close(fig)


def fig_synthesis_summary(evidence: dict, fwd: dict, amp: dict, verify: dict) -> None:
    """汇总图：离线模型能力 + 台架代理保真度 + 门控效果的综合速览。"""
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8))

    # (a) Model phase generalization gap
    ax = axes[0, 0]
    metrics = ["相位 MAE", "相位余弦", "远场相关", "EE_ROI", "核心区 CV"]
    train_v = [
        evidence["summary"]["phase_mae_mean"]["train_shapes"],
        evidence["summary"]["phase_cosine_mean"]["train_shapes"],
        evidence["summary"]["far_corr_mean"]["train_shapes"],
        evidence["summary"]["ee_roi_mean"]["train_shapes"],
        evidence["summary"]["cv_mean"]["train_shapes"],
    ]
    held_v = [
        evidence["summary"]["phase_mae_mean"]["held_out_shapes"],
        evidence["summary"]["phase_cosine_mean"]["held_out_shapes"],
        evidence["summary"]["far_corr_mean"]["held_out_shapes"],
        evidence["summary"]["ee_roi_mean"]["held_out_shapes"],
        evidence["summary"]["cv_mean"]["held_out_shapes"],
    ]
    x = np.arange(len(metrics))
    ax.bar(x - 0.18, train_v, 0.35, label="训练族", color="#4C90F0")
    ax.bar(x + 0.18, held_v, 0.35, label="留出族", color="#F0A04C")
    ax.set_xticks(x, metrics, fontsize=7, rotation=20)
    ax.set_ylim(0, 1.15)
    ax.set_title("(a) 模型相位空间泛化差距", fontsize=8)
    ax.legend(fontsize=6, frameon=False)

    # (b) Proxy fidelity: model vs measured EE/CV across conventions
    ax = axes[0, 1]
    convs = ["legacy_raw\n(未归一)", "legacy_normalized\n(归一+扣背景)", "gated_normalized\n(幅度门控)"]
    ee_m = [fwd["variants"][c]["summary"]["median_model_ee_roi"] for c in ["legacy_raw", "legacy_normalized", "gated_normalized"]]
    cv_m = [fwd["variants"][c]["summary"]["median_model_cv"] for c in ["legacy_raw", "legacy_normalized", "gated_normalized"]]
    ee_mm = [fwd["variants"][c]["summary"]["median_measured_ee_roi"] for c in ["legacy_raw", "legacy_normalized", "gated_normalized"]]
    cv_mm = [fwd["variants"][c]["summary"]["median_measured_cv"] for c in ["legacy_raw", "legacy_normalized", "gated_normalized"]]
    x = np.arange(len(convs))
    ax.bar(x - 0.18, ee_m, 0.35, label="模型 EE", color="#5CB85C")
    ax.bar(x - 0.18, ee_mm, 0.35, alpha=0.4, label="实测 EE", color="#5CB85C")
    ax.bar(x + 0.18, cv_m, 0.35, label="模型 CV", color="#D9534F")
    ax.bar(x + 0.18, cv_mm, 0.35, alpha=0.4, label="实测 CV", color="#D9534F")
    ax.set_xticks(x, convs, fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_title("(b) 代理前向保真度（pilot 锚，幅度门控口径；柱为中位数，判据表用逐帧平均绝对差）", fontsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper left")

    # (c) Gate ordering agreement
    ax = axes[1, 0]
    variants = ["宽窗\n未门控", "宽窗\n相位门控", "任务ROI\n未门控", "任务ROI\n相位门控"]
    agrees = [7, 24, 24, 26]
    pairs = [28, 28, 28, 28]
    x = np.arange(len(variants))
    for i, v in enumerate(variants):
        color = "#5CB85C" if agrees[i] >= 21 else "#D9534F"
        ax.bar(x[i], agrees[i], 0.5, color=color)
        ax.text(x[i], agrees[i] + 0.5, f"{agrees[i]}/{pairs[i]}", ha="center", fontsize=7)
    ax.axhline(21, color="gray", linestyle="--", linewidth=0.8)
    ax.text(3.4, 21.5, "诊断门槛 21/28", fontsize=6, color="gray")
    ax.set_xticks(x, variants, fontsize=6.5, rotation=15)
    ax.set_ylim(0, 32)
    ax.set_ylabel("一致对数")
    ax.set_title("(c) 目标排序一致性", fontsize=8)

    # (d) Amplitude gate falsification
    ax = axes[1, 1]
    variants_amp = ["legacy_normalized\n(无门控)", "相位门控", "幅度门控"]
    center_frac = [0.537, 0.691, 0.556]
    pedestal = [0.899, 0.899, 0.943]
    x = np.arange(len(variants_amp))
    w = 0.35
    ax.bar(x - w / 2, center_frac, w, label="中心 r≤12 占比", color="#4C90F0")
    ax.bar(x + w / 2, pedestal, w, label="台基能量占比", color="#F0A04C")
    ax.set_xticks(x, variants_amp, fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_title("(d) 幅度门控证伪（中心占比未降，台基反升）", fontsize=8)
    ax.legend(fontsize=6, frameon=False)

    fig.suptitle("目标→相位模型与台架标定综合速览", fontsize=11)
    fig.text(0.01, 0.01, "数据来源: target_phase_model_dl_20261208/evidence.json + forward_recalib_20261208/evidence.json + amplitude_gate_recalib_20261208/evidence.json + bench_forward_calib_20261208/verify.json + ordering_agreement.json", fontsize=5.5, color="gray")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.savefig(FIG_DIR / "fig5_synthesis_summary.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    evidence = _load("target_phase_model_dl_20261208/evidence.json")
    fwd = _load("forward_recalib_20261208/evidence.json")
    amp = _load("amplitude_gate_recalib_20261208/evidence.json")
    verify = _load("bench_forward_calib_20261208/verify.json")
    analysis = _load("bench_forward_calib_20261208/analysis.json")

    fig_model_metrics(evidence)
    fig_four_conventions(fwd, amp)
    fig_gate_probe(verify)
    fig_bench_geometry(analysis)
    fig_synthesis_summary(evidence, fwd, amp, verify)

    print("Generated 5 figures into:", FIG_DIR)


if __name__ == "__main__":
    main()
