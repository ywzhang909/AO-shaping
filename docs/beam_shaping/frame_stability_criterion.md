# 帧稳定性与效应判据（冻结版 · 方法学）

> **体裁**：本文是**可长期引用的方法学**（论文标准：问题—定义—判据—方法—可复现—局限—参考）。
> 其**预登记证据原件**是
> [`../../report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md`](../../report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md)
> （冻结于 2026-12-03，法律态、不可回改；已随 2026-12-31 流水账迁移归档到 `report/beam-shaping/logs/archive/`）；两者体裁不同、互链不互抄。
> 某日实测值在 [`report/`](../../report/)，过程记录在 [`../logs/`](../logs/)。
> 配套可照做流程见 [`libs/skills/ao-offline-replay-gates/SKILL.md`](../../libs/skills/ao-offline-replay-gates/SKILL.md)。

## 1. 问题与范围
在自适应整形的 ABBA/平相位采集中，如何在**不事后放宽门禁**的前提下，客观判定
（i）一帧/一块是否稳定，（ii）观测到的效应是否真实存在。本方法仅用于**离线判读**，
不占用 SLM/CCD、不修改原始数据。

## 2. 定义
- **噪声底 σ_floor**：以平相位重复为基准的相对波动。每批 `R=6` 次、每次 `F=2` 帧，
  批次内 `cv_B = std(peak_{B,1..R}, ddof=1)/mean(...)`，会话噪声底
  `σ_floor = sqrt(mean_B(cv_B^2))`（对全部平相位目录取均方根）。无量纲，与 `peak_std_over_mean` 同量纲。
- **效应门限**：常数 `k=3`，`T_effect = k·σ_floor`。效应「存在」当且仅当观测效应量**严格大于** `T_effect`。
- **块稳定统计量**：每块（4 探针 × 5 帧，`crop=128`）`s_b = std(P_{b,·}, ddof=1)/mean(P_{b,·})`；
  `s_b > T_effect` 记「不稳定（有效应）」。

## 3. 判据（冻结，不可回改；修订须另立 `_v2` 重新预登记）
| 量 | 判据 | 目标带 |
|---|---|---|
| β | bootstrap CI 与 `[0.75,1.25]` 有交集 | β=`<实测差分,预测差分>/<预测差分,预测差分>` |
| cosine | bootstrap CI 与 `[0.80,1.00]` 有交集 | cos=`<实测,预测>/(‖实测‖·‖预测‖)` |
| 块放行 | 帧稳定性「稳定」且 β、cosine 均放行 | — |

- **bootstrap**：重采样单元＝块内 4 探针，按帧重复有放回抽样；`B_boot=2000`，种子固定 `20261203`；
  95% CI 取 2.5%/97.5% 百分位。
- **重拟合效应**：`(|β_before−1|−|β_after−1|)>T_effect` 且 CI 不重叠；`Δcos>T_effect` 且 CI 不重叠。
- **噪声分辨门（三条独立、不可换算）**：`relative_l2` 变化 0.20、`correlation` 0.5、相对强度 2×10⁻³。

## 4. 方法与可复现命令
```bash
# 旧门槛对照（与新判据并列记录，不互相替代）：peak_std_over_mean > 0.03
python scripts/slm/abba_frame_stability_20261203.py
```
旧门槛 0.03 出自 `abba_frame_stability_20261203.py` 默认值，保留为历史对照。

## 5. 局限（预登记声明）
1. 平相位噪声底的采样结构（6×2）与块稳定统计量（4×5）不同，量纲同但结构异，结论须注明。
2. 若 `T_effect` 超出可用重复次数所能支撑的精度 → 判「数据不足，不能下结论」。
3. 数据集若只有 `test`/`calibration` split、无 `train`，则在不使用 test 行的前提下**无法重拟合**；
   本方法不允许用 test 行训练。
4. 跨会话曲线不得拼接；噪声只在同会话内估计与借用。

## 6. 参考
- 预登记原件：`../../report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md`
- 统一口径：`../../report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md` §3–§4
- 可照做 skill：`libs/skills/ao-offline-replay-gates/SKILL.md`
- 数据源：`report/shape_trials/direction_amplitude_abba_20261201/`、`flat_stability_20261203*`
