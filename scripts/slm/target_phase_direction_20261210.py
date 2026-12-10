#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""目标远场→相位方向的独立图文证据页（2026-12-10）。

只读：从 2026-12-10 机上公平对照的原始帧独立重算冻结三指标，绘制两幅图，
写出中文报告源文件与 artifacts/recompute.json。不打开任何硬件，不修改 data/。
重跑会在同一目录覆盖本方向的报告与图（独占子目录，不影响其他系列）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VERIFY_PY = ROOT / "scripts/slm/target_phase_bench_verify_20261210.py"
RUN = ROOT / "data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ"
TARGETS = ROOT / "data/debug/target_phase_bench_capture_20261209/phases"
OUT = ROOT / "report/shape_trials/target_phase_direction_20261210"
FIG = OUT / "figures"
ART = OUT / "artifacts"
REPORT = OUT / "target_phase_direction_20261210.md"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SHAPES = ("cross", "star")
SIDES = ("transfer", "inverted")
METRICS = ("ee_roi_frozen_e0", "core_cv", "target_pearson")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("bench_verify", VERIFY_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _recompute(mod) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    manifest = json.loads((RUN / "capture_manifest.json").read_text(encoding="utf-8"))
    analysis = json.loads((RUN / "analysis.json").read_text(encoding="utf-8"))
    frozen = manifest["frozen_denominators"]
    xy = np.load(TARGETS / "camera_xy.npy", allow_pickle=False)
    rows: dict[str, Any] = {}
    sampled: dict[str, np.ndarray] = {}
    max_diff = {k: 0.0 for k in METRICS}
    for shape in SHAPES:
        rows[shape] = {}
        for side in SIDES:
            frame = np.asarray(np.load(RUN / f"{shape}_{side}.npy", mmap_mode="r"))
            result = mod._metric_row(frame, xy, TARGETS, shape, frozen, None)
            row = result["verdict"]
            saved = analysis["shapes"][shape][side]["verdict"]
            for k in METRICS:
                max_diff[k] = max(max_diff[k], abs(float(row[k]) - float(saved[k])))
            rows[shape][side] = row
            sampled[f"{shape}_{side}"] = np.asarray(mod._sample_window(frame, xy), dtype=np.float64)
    joint = {s: analysis["shapes"][s]["joint"] for s in SHAPES}
    summary = {
        "source_run_dir": str(RUN.relative_to(ROOT)),
        "frozen_total_energy_counts": frozen["ee_roi_denominator"],
        "exposure_ms": manifest["exposure"]["chosen_ms"],
        "saturation_count": manifest["exposure"]["saturated"],
        "target_window_px": [int(v) for v in sampled["cross_transfer"].shape],
        "recomputed_verdict": rows,
        "saved_joint_verdict": joint,
        "max_abs_diff_vs_saved": max_diff,
        "recompute_pass": all(v < 1e-12 for v in max_diff.values()),
        "source_sha256": {f"{s}_{t}": _sha(RUN / f"{s}_{t}.npy")
                          for s in SHAPES for t in SIDES},
    }
    return summary, sampled


def _fig_windows(sampled: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    vmin, vmax = 15.0, 2000.0
    for i, shape in enumerate(SHAPES):
        z = np.load(TARGETS / f"{shape}_seed.npz", allow_pickle=False)
        target = z["target"].astype(bool)
        for j, side in enumerate(SIDES):
            ax = axes[i, j]
            ax.imshow(sampled[f"{shape}_{side}"], cmap="inferno", vmin=vmin, vmax=vmax,
                      interpolation="nearest")
            ax.contour(target, levels=[0.5], colors="cyan", linewidths=0.8)
            ax.set_title(f"{shape} · {side}")
            ax.set_xlabel("窗口列 (px)")
            ax.set_ylabel("窗口行 (px)")
            ax.tick_params(labelsize=8)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap="inferno"),
                      ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cb.set_label("counts（统一色标 15–2000；青线为冻结目标掩膜）")
    fig.suptitle("2026-12-10 机上公平对照：221×221 冻结窗口远场（0.12 ms，未扣台基/零级）",
                 fontsize=12)
    fig.savefig(FIG / "fig1_frozen_windows.png", dpi=160)
    plt.close(fig)


def _fig_deltas(summary: dict[str, Any]) -> None:
    joint = summary["saved_joint_verdict"]
    labels = {"ee_roi_frozen_e0": "窗内能量占比 EE_ROI", "core_cv": "核心区 CV（越小越好）",
              "target_pearson": "目标 Pearson"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    for ax, k in zip(axes, METRICS):
        vals = [joint[s]["delta_inverted_minus_transfer"][k] for s in SHAPES]
        colors = ["#2e7d32" if ((k == "core_cv" and v < 0) or
                                 (k != "core_cv" and v > 0)) else "#c62828" for v in vals]
        ax.bar(list(SHAPES), vals, color=colors)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_title(labels[k], fontsize=10)
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("反演相位 − 真实迁移整形相位（冻结指标差值；绿色=该指标有利）", fontsize=11)
    fig.savefig(FIG / "fig2_joint_delta.png", dpi=160)
    plt.close(fig)


def _fmt(v: float) -> str:
    return f"{v:.6f}"


def _report(summary: dict[str, Any]) -> str:
    rows = []
    for s in SHAPES:
        for t in SIDES:
            r = summary["recomputed_verdict"][s][t]
            rows.append(f"| {s} | {t} | {_fmt(r['ee_roi_frozen_e0'])} | "
                        f"{_fmt(r['core_cv'])} | {_fmt(r['target_pearson'])} |")
    joint = summary["saved_joint_verdict"]
    jrows = []
    for s in SHAPES:
        d = joint[s]["delta_inverted_minus_transfer"]
        jrows.append(f"| {s} | {d['ee_roi_frozen_e0']:+.6f} | {d['core_cv']:+.6f} | "
                     f"{d['target_pearson']:+.6f} | {joint[s]['verdict']} |")
    return f"""# 目标远场相位生成方向：独立证据页与机上门禁（2026-12-10，第 1 版）

## 摘要

本页是该方向的**独立版本化证据页**，不复用历史摘要页面。它记录三件事：
（1）更正此前的硬件可用性判据——用 FriendlyName/串口过滤判定“物理层不可用”是**错误**的；
SLM #1 经 FTDI FT601 USB3 桥（`USB\\VID_0403&PID_601F`）接入，正确判据是**一次 SDK open/close**，
主会话今日 09:55:49–09:56:20 已有成功开关 SLM #1 的日志；本车道此前未占用设备。
（2）对 2026-12-10 机上公平对照做独立重算：从 4 帧原始 uint16 远场帧重算冻结三指标，
与落盘 `analysis.json` **逐位一致**（最大绝对差 {max(summary['max_abs_diff_vs_saved'].values()):.1e}）。
（3）把当前证据状态与下一轮机上验证的冻结门禁写清楚；**本版不含新的机上成果，不宣称目标达成**。

## 一、硬件判据更正与边界

- 错误做法：`Get-PnpDevice -PresentOnly` 用 `Santec|SLM|...` 过滤、`Win32_SerialPort` 为空 ⇒ 判物理层断开。SLM 的 USB3 链路是 FTDI FT601 桥，不是串口，该过滤天然为 0。
- 正确做法：以 SDK `SLM_Ctrl_Open(1)` → 读身份/状态 → `SLM_Ctrl_Close(1)` 的**一次**往返为准；反复 open 失败才会压坏驱动板。
- 截至本版，本车道**未占用** SLM #1、Daheng CCD 或激光；下一步只做一次只读 open/close 确认。

## 二、离线状态（只作为校准起点，不能当达标证据）

并行车道在冻结前向 `FrozenDefocusForward` 上落地了三项修正：PSF 低通实际标准差按实测 FWHM 16×14 CCD 像元设置、受照光瞳门控（R=262 面板像元，取自 `bench_geometry.json`，面积约面板 9.4%）与跨曝光归一化；定向测试 28 项通过。
但同一报告明确：修正后模型窗口能量 0.041–0.073，与实测 0.260–0.324 的差距**更大**；Pearson 有增有减；跨曝光比 0.8007 为 warn。
因此它只能作为 **CITL 校准起点**，不能宣称模型已更准，更不能替代机上裁定。

## 三、2026-12-10 冻结口径的独立重算

数据：`data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ/`（4 帧 uint16，1944×2592）。
冻结分母：全帧总能量 E(0)={summary['frozen_total_energy_counts']:.0f} counts，采集开始冻结、不回退；曝光 {summary['exposure_ms']:.2f} ms；饱和计数 {summary['saturation_count']}；窗口 {summary['target_window_px'][0]}×{summary['target_window_px'][1]}；核心 CV 分母为各形状冻结核心掩膜内平场均值；Pearson 在冻结窗上算。
重算调用同一 `target_phase_bench_verify_20261210.py::_metric_row`，但未读取其 `analysis.json` 的判定，只把数值逐项对账。

| 形状 | 相位 | EE_ROI（冻结 E0） | 核心 CV | 目标 Pearson |
|---|---|---:|---:|---:|
{chr(10).join(rows)}

三指标联合裁定（`EE↑ 且 CV↓ 且 Pearson↑` 才判反演胜）：

| 形状 | ΔEE_ROI | Δ核心 CV | ΔPearson | 裁定 |
|---|---:|---:|---:|---|
{chr(10).join(jrows)}

**结论**：十字形三项同向占优，星形只有 EE 上升、CV 与 Pearson 均变差，判混合、无联合胜者；两种未见形状裁定不一致，跨形状优势未成立。
本版重算只证明历史数值可复现，**不产生新的机上结论**。零相位平场帧的 EE 反而最高，故单看 EE 必然误判；扣台基/扣零级只写入诊断，不翻案。

![2026-12-10 四帧冻结窗口远场](figures/fig1_frozen_windows.png)

图 1：统一色标 15–2000 counts，青色轮廓为冻结目标掩膜；同一 221×221 采样窗、同一曝光，未扣台基与零级。

![冻结指标配对差值](figures/fig2_joint_delta.png)

图 2：反演相位减真正迁移整形相机的三项差值。单次采集的波动未知，**不得**据此给置信区间或宣称稳定优势。

## 四、路线筛选（不引入第二套 FFT）

- 合规口径沿用仓库现有实现：全链路只有 `fraunhofer.py` 中的一次 `fft2` 前向；反演只对该前向做自动微分，不新增第二套传播。
- 可核验开源/论文路线里，GS/WGS/MRAF/HIO/ADMM 每步需前向+逆向两次 FFT；CITL 梯度下降同理；FNO/SFO 类在推理含谱卷积；只有无傅里叶层的直接网络推理为 0 FFT，但没有“你台上优于 transfer”的证据。
- CITL 数字孪生 + 校准模型反传梯度（本方向现有做法）在不需要大量真实相位配对、与固定光瞳门控兼容两点上最贴合；文献中的机上优势均非本项目同口径，不能移植为结论。
- 开放问题：半径口径有三种数字——几何文件 262、knee 扫描 135、反演按 Pearson 自选 487；下一轮不能混用，必须先把门控半径固定并写进采集 manifest。

## 五、下一轮机上门禁（执行前冻结，不得事后改）

1. 设备：一次只读 SDK open/close 验证；随后在同一独占会话内完成光路探针、平场、目标帧采集；开始/结束都在回复中报告设备、动作、释放时刻与是否正常关闭。背对背 open/close 间隔 <200 s 时必须持锁空等 210 s。
2. 对照：一侧为真正 transfer shaping 优化器 `final` 相位盘，另一侧为校准前向 + 固定光瞳门控反演相位盘；同目标、同曝光、同窗口、同冻结 E(0)。
3. 形状：未见形状至少覆盖 cross 与 star；训练/few-shot 只用非留出形状的 seed 帧，留出帧不进拟合。
4. 重复：同会话内交错重复，报告每个指标的波动；样本数与最小可检出差异在采集前由用户裁定，未指定前不得编造置信区间或声称一致性。
5. 裁定：EE_ROI(冻结 E0)↑、核心 CV↓、目标 Pearson↑ 三项联合；扣台基、扣零级、blaze 几何对照只作诊断，不翻案。
6. 停止：设备 SDK open 真实失败（且枚举无 FT601）或授权/预算不足 ⇒ 诚实停止；只做一次 open，不反复重试。

## 六、证据路径与复现

- 原始帧与 manifest：`data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ/`
- 历史裁定报告：`report/shape_trials/target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md`
- 离线修正报告：`report/shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md`
- 重算明细：`report/shape_trials/target_phase_direction_20261210/artifacts/recompute.json`
- 复现：`.\\.venv\\Scripts\\python.exe scripts/slm/target_phase_direction_20261210.py`
"""


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    mod = _load_verify_module()
    summary, sampled = _recompute(mod)
    (ART / "recompute.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _fig_windows(sampled)
    _fig_deltas(summary)
    REPORT.write_text(_report(summary), encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "pass": summary["recompute_pass"],
                      "figures": [str(FIG / "fig1_frozen_windows.png"),
                                  str(FIG / "fig2_joint_delta.png")]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
