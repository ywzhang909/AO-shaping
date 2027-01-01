---
name: ao-offline-replay-gates
version: 0.1.0
description: "Offline re-judgement of AO shaping captures against FROZEN criteria without re-tuning thresholds: sigma_floor effect gate, beta / direction-cosine bootstrap CIs, three-part acceptance (image / difference / energy), and the rule that a low-SNR point value is not a conclusion. Use when re-scoring an ABBA or run batch offline, when a CI run crosses a gate boundary, or before attributing a regression to hardware. Distills ../../../report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md (frozen 2026-12-03)."
---

# 闭环离线回放与冻结门禁判读

**目的**：离线重判一批数据时，**只读冻结判据、不回头调阈值**，并把「不可判定」当一等结果。

**口径源（冻结，不改）**：[`../../../report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md`](../../../report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md)（2026-12-31 已随流水账迁移归档到 `report/beam-shaping/logs/archive/`）
＋ [`unified_measurement_standard.md`](../../../docs/beam_shaping/unified_measurement_standard.md) §3/§4。
判据修订须**新建 `_v2` 文档重新预登记**，不在原文件上改。

## 0. 硬性纪律
- 计算**不占 SLM/CCD、不改原始数据**（`sample_*.npz`/`flat_*.npz`/`manifest.json`）。
- 效应门 `T_effect = k·σ_floor`（k=3）；效应「存在」是**严格大于**（`>`，非 `≥`）。
- 数据不足只报描述区间，不做显著性断言；禁止盲乘 √2「补」缺少的块。
- `rounds==0` / `-10002` / `-1000` 记「未运行/中止」，不计成功、不计收益。

## 1. 噪声底与效应门
- 平相位重复 `R=6`/批、`F=2` 帧；批次内 `cv_B = std(peak)/mean(peak)`（ddof=1）。
- `σ_floor = sqrt(mean_B(cv_B^2))`，对 4 个平相位目录取均方根；与 `peak_std_over_mean` 同量纲。
- 块稳定 `s_b = std(P_{b,·})/mean(P_{b,·})`；`s_b > T_effect` → 不稳定（有效应）。

## 2. β / 方向 cosine 置信区间（bootstrap）
- 重采样单元＝块内 4 个探针，按帧重复有放回抽样；`B_boot=2000`，**种子固定 20261203**。
- 95% CI 取 2.5%/97.5% 百分位。`β = <实测,预测>/<预测,预测>`；`cos = <实测,预测>/(||实测||·||预测||)`。
- 放行：β 的 CI 与 `[0.75,1.25]` 有交集，且 cos 的 CI 与 `[0.80,1.00]` 有交集，且帧稳定性为「稳定」。

## 3. 验收三段式（缺一不算通过）
| 段 | 回答 | 关键门 |
|---|---|---|
| A 图像 | 像不像 | Pearson corr、relative_l2、masked_cv、masked_energy_fraction |
| B 差分 | 能不能做梯度 | `diff_cosine≥0.8`、`β∈[0.75,1.25]`、`diff_snr≥6`、两块一致性 |
| C 能量 | 有没有骗过判据 | 命名分母净能量、无饱和、参考漂移在容限内 |

**B 未过的方向不得用于大步梯度更新**；C 未过时 A/B 的改善不得写成效率提升（变暗能改善 CV）。

## 4. 可照做命令
```bash
# 旧门槛对照：peak_std_over_mean > 0.03（与新判据并列记录，不互相替代）
python scripts/slm/abba_frame_stability_20261203.py       # 口径来源
```

## 5. 何时不要用
重拟合需 train 行但 `manifest` 只有 `test`/`calibration`（本判据禁用 test 行训练）→ 判「数据不足」，不要硬拟合下结论。
