---
name: claim-statistics-discipline
version: 0.1.0
description: "What you may conclude from AO-shaping measurements and ML experiments: pair effects on the axis you actually varied (seed vs fold), report effect sizes not just p-values, rank on R2 and physical ROI terms never PSNR/SSIM/MSE, reject illumination drift before crediting an optimizer, preserve negative results, and 'refuse to crown' when nothing clears the gate. Use before writing any comparison/ablation/conclusion into a report, before promoting a metric or model, or when a single-run result is about to become a claim. Distills repeated retractions/overturns recorded in scripts/README.md and report/shape_trials/**."
---

# 结论与统计口径纪律（反复踩坑沉淀）

**目的**：防止把噪声、错轴配对、退化指标或漂移误读成结论。以下每条都对应本仓**真实发生过的
撤回/翻案**（非假想），引用前据此自检。

**证据源（不改）**：`scripts/README.md`（多段 `⚠️`/`🔴` 记录）、
`report/shape_trials/no_gs_ccd_moved/`、`report/loss_defects/PROCESS.md`、
`report/shape_trials/forward_model_review_20261201/`。

## 0. 配对要配在你真正变化的那一轴（翻案实例）
- **现象**：18 折 `input_terms` 检验报 `p=0.0144`（裁输入 136→78）。把 fold 固定、只换 seed 重测，
  **符号翻号**（差 −0.0031±0.0038，比 fold 估计小约 30×）→ 那是**初始化伪影**，不是效应。
- **规则**：**变 fold 就在 fold 上配对，变 seed 就在 seed 上配对**。N 个 fold 共用一次权重初始化时，
  它们只是「同一对 init 测 N 次」，sign-flip 检验会把它们当 N 个独立样本 → **反保守的 p**。
- **下限**：`min_attainable_pvalue(n)=2/2**n`。4 折无论效应多大都到不了 p<0.05 → 那里只报**效应量**，不报判定。

## 1. 指标别选错（退化教训）
- **选 R² 与物理 ROI 项（pib/ee/cv/rmse_out）排序，永不选 MSE/PSNR/SSIM**。
  实测：`normalization="sum"` 报 PSNR 72 dB / SSIM 0.9996，而 R² **比常数预测器还差**。
- **Strehl 要与 CV、EE 同看，不能单看**：GS 把峰值换成均匀度时 Strehl 1.00→0.13、相对 M² 1.00→1.44
  而 CV 下降——这是平顶变换的签名，不是像差，也不是「GS 失败」。

## 2. 先排漂移再谈收益（硬件闭环）
- 固定曝光下同一平相位 `frame_peak` 一分钟内可读 180→121，照明能自己掉约 1/3；
  **残余主要是漂移不是目标函数**。未排漂移时某变体可能只因「激光更亮时被测」而赢。
- 做法：以中位峰值为基、偏差 > `max_rel_dev=0.25` 的重复判为漂移剔除；无可用峰值的帧
  **保留并标 `drift_unknown`**，不静默丢弃。
- **best ≠ sustained**：护栏触发轮的 sustained 中位 −11.3% vs 无护栏 +0.4% → 先看护栏计数再动 `delta`。

## 3. 宁可不选，也不硬封最优（负结果不得拔高）
- 扫描无人过门就返回「尚未收敛」，**不挑最不差的封王**（`explore_delta` 实测 `frac_decreasing≈0.5`
  跨 delta 1000× 不变 → delta 不是瓶颈，诚实结论是「先做 ABBA 采样」而非硬选一个 delta）。
- **负结果保留**：Zernike 标定使分数 0.849→0.810 ⇒ 默认关，但消融仍写进 `data.json`。
- **仿真赢 ≠ 硬件目标**：GS 在仿真里胜平相位是物理预测模型精确所致；硬件上 GS 多次**输给平相位**
  （`report/shape_trials/README.md`「候选未能战胜平相」、90/90 反向）。绿字只陈述仿真，不是硬件目标。

## 4. 评估器自身要先被证伪（一次毁掉整组数）
- inverse-shaping 评估器把 64×64 瞳嵌进 1920×1200 面板后用 `[:64,:64]` 裁**左上角**，
  而零级在阵中心 → 所有 ROI 指标测的是离瓣，`1e-5` vs 峰 `100`；**该几何缺陷作废了那组全部定量结论**，
  重测后多条翻案。
- **教训**：报任何对比结论前，先用一张 pred-vs-true 图肉眼验评估器窗口对齐网格；
  「数自洽但图空白」就是评估器错位，不是模型对。

## 5. 自检清单（写结论前过一遍）
1. 配对轴 = 变化轴？p 的 n 是独立样本数还是重复测量数？
2. 排序用 R²/物理项，不是 MSE/PSNR/SSIM？Strehl 配 CV/EE？
3. 漂移已按 rel_dev 剔除、best 与 sustained 分开报？
4. 负结果/护栏计数如实写出，没有「调到达标」？
5. 仿真数字没有被当成硬件目标？
6. 评估器几何已被一张图证伪过？

## 6. 何时不要用
纯工程脚本正确性（有无报错）、与度量无关的文档整理——这些不涉及结论强度判定。
