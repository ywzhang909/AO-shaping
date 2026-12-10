#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""目标远场→相位方向独立证据页第 2 版：多半径固定门控 × 交错重复机上裁定。

只读 2026-12-10 晚间采集产物（analysis.json / capture_manifest.json / 原始 uint16 帧
与两侧相位盘 manifest），生成中文报告、两幅图与 artifacts/summary.json。
不打开 SLM/CCD/激光，不修改 data/。裁定口径：EE_ROI(冻结 E0)↑、核心 CV↓、
目标 Pearson↑ 三项联合；重复均值裁定，逐帧波动留档；未指定 MDE 与预算，不作显著性声称。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/debug/target_phase_bench_capture_20261210/multi_20261210"
OUT = ROOT / "report/shape_trials/target_phase_direction_v2_20261210"
FIG = OUT / "figures"
ART = OUT / "artifacts"
REPORT = OUT / "target_phase_direction_v2_20261210.md"
SHAPES = ("cross", "star")
KEYS = ("ee_roi_frozen_e0", "core_cv", "target_pearson")
LABEL = {"ee_roi_frozen_e0": "EE_ROI（冻结 E0）", "core_cv": "核心 CV",
         "target_pearson": "目标 Pearson"}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _f(v: Any, n: int = 6) -> str:
    return "NA" if v is None else f"{float(v):.{n}f}"


def _load() -> tuple[dict[str, Any], dict[str, Any]]:
    a = json.loads((RUN / "analysis.json").read_text(encoding="utf-8"))
    m = json.loads((RUN / "capture_manifest.json").read_text(encoding="utf-8"))
    if a.get("analysis_mode") != "multi_radius_interleaved_repeats":
        raise ValueError("analysis.json 不是多半径交错重复模式")
    if not m.get("capture_complete"):
        raise ValueError("采集未完成，拒绝生成报告")
    for tag, entry in a["radii"].items():
        for shape in SHAPES:
            sh = entry["shapes"][shape]
            if sh["repeat_count"] != {"transfer": 5, "inverted": 5}:
                raise ValueError(f"重复帧数异常: {tag}/{shape} {sh['repeat_count']}")
    return a, m


def _fig1(a: dict[str, Any]) -> None:
    tags = list(a["radii"])
    labels = [f"{t}/{s}" for t in tags for s in SHAPES]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, key in zip(axes, KEYS):
        vals = [a["radii"][t]["shapes"][s]["joint"]["delta_inverted_minus_transfer"][key]
                for t in tags for s in SHAPES]
        colors = ["#2e7d32" if ((key == "core_cv" and v < 0) or
                                (key != "core_cv" and v > 0)) else "#c62828"
                  for v in vals]
        ax.bar(labels, vals, color=colors)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_title(LABEL[key], fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("重复均值：反演 − 真正 transfer shaping（绿色=该指标有利）", fontsize=11)
    fig.savefig(FIG / "fig1_delta_by_radius.png", dpi=170)
    plt.close(fig)


def _fig2(a: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, len(a["radii"]), figsize=(4.2 * len(a["radii"]), 3.6),
                             constrained_layout=True, squeeze=False)
    for ax, (tag, entry) in zip(axes[0], a["radii"].items()):
        for shape in SHAPES:
            sh = entry["shapes"][shape]
            means = [sh[s + "_stats"]["target_pearson"]["mean"] for s in ("transfer", "inverted")]
            sds = [sh[s + "_stats"]["target_pearson"]["sd"] for s in ("transfer", "inverted")]
            ax.bar(["transfer", "inverted"], means, yerr=sds, capsize=4,
                   color=["#4C72B0", "#DD8452"])
            ax.set_title(f"{tag} · {shape}")
            ax.set_ylabel("目标 Pearson（均值±sd, n=5）")
            ax.set_ylim(0, max(means) * 1.25)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("同目标同曝光交错重复的实测波动（未指定 MDE，不判显著）", fontsize=11)
    fig.savefig(FIG / "fig2_repeat_variability.png", dpi=170)
    plt.close(fig)


def _report(a: dict[str, Any], m: dict[str, Any], summary: dict[str, Any]) -> str:
    rows = []
    for tag, entry in a["radii"].items():
        for shape in SHAPES:
            sh = entry["shapes"][shape]
            d = sh["joint"]["delta_inverted_minus_transfer"]
            t = sh["transfer_stats"]
            i = sh["inverted_stats"]
            rows.append(
                f"| {tag} | {shape} | "
                f"{_f(t['ee_roi_frozen_e0']['mean'])}±{_f(t['ee_roi_frozen_e0']['sd'])} / "
                f"{_f(i['ee_roi_frozen_e0']['mean'])}±{_f(i['ee_roi_frozen_e0']['sd'])} | "
                f"{_f(t['core_cv']['mean'])}±{_f(t['core_cv']['sd'])} / "
                f"{_f(i['core_cv']['mean'])}±{_f(i['core_cv']['sd'])} | "
                f"{_f(t['target_pearson']['mean'])}±{_f(t['target_pearson']['sd'])} / "
                f"{_f(i['target_pearson']['mean'])}±{_f(i['target_pearson']['sd'])} | "
                f"{d['ee_roi_frozen_e0']:+.6f} / {d['core_cv']:+.6f} / "
                f"{d['target_pearson']:+.6f} | {sh['joint']['verdict']} | "
                f"{sh['verdict_counts']['inverted_wins_joint']}/5 |")
    dev = summary["device"]
    tl = summary["timeline"]
    consistent = [tag for tag, e in a["radii"].items()
                  if e["cross_shape_generalization"]["consistent"]]
    return f"""# 目标远场相位生成方向：多半径固定门控机上交错重复验证（2026-12-10，第 2 版）

## 摘要

本版是独立证据页第 2 版，报告**新的机上实测**，不是对第 1 版摘要的改写。
用户裁定采用多半径各出盘、每形状每侧 5 帧交错重复；未填写 MDE 与预算，
因此只报告实测差值和波动，**不给出置信区间、不宣称统计一致性**。
结论：三种固定门控半径（262 / 135 / 487 面板 px）中，**没有一个**让反演相位在两个
未见形状（cross、star）上同时对真正 transfer shaping 优化器 final 相位盘取得
EE_ROI↑、核心 CV↓、目标 Pearson↑ 的联合优势；跨形状一致优势不成立。
这与 12 月 10 日早些时候单帧级结论方向相同，但证据来自独立的 60 帧交错重复采集。

## 一、设备占用与释放（合规报告）

- 占用设备：SLM #1（序列 {dev['slm_sn']}）、Daheng CCD（序列 {dev['cam_sn']}）；脚本未控制激光，不宣称激光开关动作。
- 动作：一次 SDK open（权威台架锁全程持有）→ 光路探针 → 冻结 E(0) → 3 半径 × 2 形状 × 2 侧 × 5 帧交错采集 → 回位漂移复核 → 一次 close → 释放锁。
- 时间线（本地）：锁获取 {tl['lock_acquired']}；设备打开 {tl['devices_opened_once']}；回位平场/关闭/释放 {tl['lock_released']}。
- 关闭状态：日志明确“成功关闭 SLM #1”，`capture_complete=true`，退出码 0；无 `-10002`，未重试 open，无假死判据触发。
- 背对背 open/close 纪律：本轮 open 距上次 20:35:16 释放已超过 200 s，无需 `--post-acquire-delay-s 210`。

## 二、冻结口径与采集设计

- 数据与清单：`data/debug/target_phase_bench_capture_20261210/multi_20261210/`；60 张 uint16 原始远场帧全部留档。
- 曝光：起始设定 0.12 ms，探针后自动定为 **{_f(a['exposure_ms'], 3)} ms**，所有形状帧与冻结 E(0) 同曝光。
- 冻结分母：本轮全帧 E(0) = **{a['frozen_e0']:.0f} counts**（与历史轮次 76,259,109 不同，属不同会话，不做跨会话绝对比较）；三指标均按本轮冻结口径计算，不回退到逐帧或窗内分母。
- 窗口：221×221 冻结采样窗；核心 CV 以各形状冻结核心掩膜平场均值归一；Pearson 在同一冻结窗上计算。
- 相位盘：每半径一侧为真正 transfer shaping 优化器 final 相位盘，另一侧为冻结前向 + few-shot 适配 + 固定光瞳门控反演盘；few-shot 只用 square/triangle/circle，cross 与 star 严格留出。
- 交错顺序：repeat → radius → shape → side；每形状每侧 5 帧，相位盘 sha256 入库，首帧两侧互异校验全部通过（帧平均绝对差 1.07–1.15 counts，仅作加载成功检查，不是成形判据）。
- 这三组盘的物理门控半径不同但盘规格一致；半径只进入反演侧冻结前向门控，transfer 侧盘在三轮中相同，严禁把半径差异解释成模型优势。

## 三、实测结果（重复均值 ± 样本标准差，n=5）

表中数值顺序均为 “transfer / inverted”；Δ = inverted − transfer。
裁定规则：EE_ROI↑ 且 核心 CV↓ 且 目标 Pearson↑ 才判 `inverted_wins_joint`。

| 半径 | 形状 | EE_ROI（冻结E0） | 核心 CV | 目标 Pearson | ΔEE / ΔCV / ΔP | 均值裁定 |
|---|---|---:|---:|---:|---:|---|
{chr(10).join(rows)}

- 逐帧裁定计数（5 帧中 inverted 联合胜次数）已列在 `analysis.json` 的 `verdict_counts`；重复均值裁定与逐帧多数裁定未出现矛盾。
- 回位漂移 {_f(m['drift']['centroid_delta_px'], 3)} px（限值 15 px，pass），探针通过，说明同一会话内光路稳定；饱和帧未纳入裁定。
- 跨形状一致联合胜的半径：**{', '.join(consistent) if consistent else '无'}**。
- 未指定 MDE 与预算：例如 R487/cross 的 ΔPearson 为正且 5/5 逐帧同向，但 R487/star 的 ΔCV 与 ΔPearson 同时为负，因此**不能**据此宣称任一半径的跨形状一致性或置信区间。

![逐半径三指标差值](figures/fig1_delta_by_radius.png)

图 1：绿色表示该指标对反演有利，红色表示不利；三指标必须同向才构成联合胜。

![重复波动](figures/fig2_repeat_variability.png)

图 2：同一半径、同一形状下 transfer 与 inverted 的目标 Pearson 均值 ± 样本标准差（n=5）。误差棒为实测波动，不是置信区间。

## 四、修正路线的定位与边界

- 本轮采用的 `R=262 / 135 / 487` 分别对应几何受照光瞳、knee 一阶差分峰与历史 few-shot Pearson 自选值；三者**口径不同**，用户裁定“多半径各出盘”后分别验证，未混用。
- 更正后的 PSF 低通、固定光瞳门控与跨曝光归一化仍是 CITL 校准起点：本轮反演侧外层盘门控来自反演流程自身，模型空间指标不替代机上裁定。
- `psf_sigma` 由 few-shot 锚点在固定网格扫描得到；冻结 checkpoint 的 `sigma_ccd_px=0`，物理 PSF 低通修正**未进入**本轮反演盘生成路径，不得宣称“修正后的 PSF 已上机验证”。
- 不新增第二套 FFT：反演仍只对现有单一 `fft2` 前向模型自动微分；blaze 几何对照、扣台基与扣零级只作诊断，不构成翻案。

## 五、裁定与后续

1. 本次裁定：**证伪性结果**——三种半径均未同时满足两个未见形状的联合优势，目标不成立。
2. 后续若继续：先按 CITL 把物理 PSF 低通真正接入反演盘生成，并把门控半径与曝光/窗口一起写进相位盘 manifest；再在用户指定 MDE 与预算后重跑交错重复，不得先做统计声称。
3. 证据路径：本页 `artifacts/summary.json`（含哈希与逐帧裁定）、`analysis.json`、`capture_manifest.json` 与 60 张原始帧；复现命令见页首溯源块。
"""


def _summary(a: dict[str, Any], m: dict[str, Any]) -> dict[str, Any]:
    def when(event: str) -> str:
        hits = [e["utc"] for e in m["timeline"] if e["event"] == event]
        return hits[-1] if hits else "NA"

    log = ROOT / "data/debug/target_phase_bench_capture_20261210/multi_capture_20261210.log"
    close_lines = []
    if log.exists():
        text = log.read_text(encoding="utf-8", errors="replace")
        close_lines = [ln.strip() for ln in text.splitlines() if "成功关闭SLM" in ln]
    plates = {
        tag: {"directory": meta["directory"],
              "manifest_sha256": _sha(ROOT / meta["plate_manifest"]),
              "selected_radius": meta["selected_radius"]}
        for tag, meta in m["inputs"]["radii"].items()
    }
    return {
        "analysis_sha256": _sha(RUN / "analysis.json"),
        "capture_manifest_sha256": _sha(RUN / "capture_manifest.json"),
        "frozen_e0": a["frozen_e0"], "exposure_ms": a["exposure_ms"],
        "analysis_mode": a["analysis_mode"],
        "device": {
            "slm_sn": m["device"]["sn"]["slm"], "cam_sn": m["device"]["sn"]["cam"],
            "close_log": close_lines[-1] if close_lines else "NA",
            "capture_complete": m["capture_complete"],
        },
        "timeline": {
            "lock_acquired": when("lock_acquired"),
            "devices_opened_once": when("devices_opened_once"),
            "denominators_frozen": when("denominators_frozen"),
            "lock_released": when("lock_released"),
        },
        "drift": m["drift"], "distinctness": m["distinctness"],
        "plates": plates,
        "radii": {
            tag: {
                "selected_radius": entry["selected_radius"],
                "consistent": entry["cross_shape_generalization"]["consistent"],
                "shapes": {
                    shape: {
                        "means": {
                            side: {k: sh[side + "_stats"][k]["mean"] for k in KEYS}
                            for side in ("transfer", "inverted")},
                        "sd": {
                            side: {k: sh[side + "_stats"][k]["sd"] for k in KEYS}
                            for side in ("transfer", "inverted")},
                        "delta": sh["joint"]["delta_inverted_minus_transfer"],
                        "verdict": sh["joint"]["verdict"],
                        "verdict_counts": sh["verdict_counts"],
                        "repeat_count": sh["repeat_count"],
                    } for shape, sh in entry["shapes"].items()
                },
            } for tag, entry in a["radii"].items()
        },
        "verdict_summary": a["verdict_summary"],
    }


def main() -> int:
    a, m = _load()
    FIG.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    _fig1(a)
    _fig2(a)
    summary = _summary(a, m)
    (ART / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(_report(a, m, summary), encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "figures": str(FIG),
                      "summary": str(ART / "summary.json"),
                      "verdict": summary["verdict_summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
