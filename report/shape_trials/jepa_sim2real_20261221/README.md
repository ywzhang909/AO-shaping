# JEPA 离线臂的 sim2real 迁移诊断（2026-12-21）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/ml/jepa/probe_sim2bench.py`](../../../scripts/ml/jepa/probe_sim2bench.py)
> **数据/关联脚本**: [`scripts/ml/jepa/multishape_sim2bench.py`](../../../scripts/ml/jepa/multishape_sim2bench.py)
> **数据/关联脚本**: [`scripts/ml/jepa/dm_sim2bench.py`](../../../scripts/ml/jepa/dm_sim2bench.py)
> **运行环境**: 离线；只读JEPA冻结权重与已存档实测帧/冻结行，未占用SLM/CCD/激光/DM，未采新数据
> **说明**: JEPA sim2real 迁移诊断：新增 bench 前向适配层，在默认全关时与冻结前向逐字节一致；用哈希校验通过的 A5/A6 权重在 13 帧面板实验的实测帧上做表征与一步潜转移探针，并用现存 8 个多形状实测帧独立复算 EE/CV 与曝光归一化光量。所有新口径仅作诊断，与冻结判据并列标注，不翻案。pilot_multishape 原始 run 的 config 与 model_phase 已丢失，模型侧 R262/R235 三路对比不可重算；探针只有 4 个样本、两个随机相位在 A6 8 维动作空间残差 96%/99.99%，排序一致性与动作条件效应均列为 Remaining，不得当作实机结论。
<!-- provenance:end -->

> 本文是 JEPA 离线任务 A / 任务 B 论文（H0 负结果）之后的迁移诊断，回答三个问题：冻结权重在**真实帧**上是否仍保留排序与一步预测能力、bench 修正前向是否缩小仿真与实测的差距、光瞳门控与总光量限制是否仍然成立。
> 全部为离线计算，只读冻结权重与已存档实测帧 / 冻结原始行，不占用 SLM / CCD / 激光 / DM，不采新数据。
> 所有新口径仅作**诊断**，与冻结判据**并列标注**，不构成翻案。

---

## 摘要

本轮新增一层 bench-corrected 前向适配层，把任务 A / 任务 B 的冻结前向接到 `ml.phase_retrieval.bench_physics` 实测的四项差异（受照光瞳门控、灰阶编码、探测器 / PSF、离焦）上，并证明**默认全关时与冻结前向逐字节一致**。在此之上做了三组离线诊断：

1. **表征与一步潜转移探针**：用哈希校验通过的 A5 / A6 冻结权重，在 13 帧面板实验的实测帧上比较 A5 系数探针与 A6 潜变量的相对排序，并检查 A6 用 bench 修正前后的一步潜转移误差。
2. **多形状实测复算**：用仍是实测帧的 8 个 `pilot_multishape` 复刻帧，独立复算逐帧 EE / CV、目标相关与曝光归一化光量。
3. **DM 无波前闭环**：在固定实测 Zernike 像差下，分别用冻结物理与 bench 门控（R=262 / R=235）重放 SPGD、B3、B4 三臂 24 步闭环，复算起始与结束客观值。

结论是**诚实的负向诊断**：bench 修正能把仿真起始光量拉低一个量级，使仿真离实测更近，但它**没有**让冻结 JEPA 臂在真实帧上获得可分辨的排序或动作条件能力；光瞳外零级能量与总光量限制在真实帧与 bench 闭环里都仍然存在。由于 `pilot_multishape` 原始 run 的模型相位（`model_phase`）与逐帧目标几何已丢失，模型侧的三路对比（frozen vs R262 vs R235）**无法重算**，列为 Remaining。

---

## 1. 引言与目标

冻结的 JEPA 离线实验给出 H0 负结果：JEPA 的弱信号来自物理先验与形状诊断，不足以在 24 次黑箱预算下作为控制器。本轮的迁移诊断要回答：

- **B（表征）**：冻结权重在真实帧上是否保持排序 / 预测能力？bench 修正是否缩小仿真与实测的差距？
- **A（前向）**：能否提供一个零侵入的 bench 前向适配层，在默认全关时与冻结前向完全一致？
- **C（闭环前置）**：在 Zernike 现实像差与 bench 前向下，冻结控制臂与消融的闭环行为如何？哪些判定必须依赖真实 DM 帧？

---

## 2. 方法

### 2.1 bench 前向适配层（交付 A）

`src/ml/jepa/bench/bench_forward.py` 提供 `BenchForward` / `BenchForwardConfig`，把抖动归因得到的光瞳门控（半径）、灰阶编码（`2*pi` 对应码值）、探测器 / PSF、离焦传播等计算项整合到冻结前向，并提供两种配方：

- **Fourier 路径**（任务 A，2f SLM）：`forecast_fourier` 在默认全关时**逐步复刻** `diff_forward.reference_far_field_float64`——光瞳盒与 `order=1 grid_mode` 缩放、`complex128` 补零 FFT、参考实现自带的 scipy 抗混叠滤波与 `grid_mode` 裁剪。
- **pupil-disk 路径**（任务 B，DM）：`forecast_pupil` 的默认全关与 `TaskBEnv._frame(noise=False)` 精确一致。

门控半径按 `(R/960)*(box/2)` 换算为盒内像素，再乘 `grid` 换算成网格像素；直接把面板半径用于小尺寸 box 会使 mask 恒为 1。离焦项用 `PropagationModel.effective_dz_mm()`（毫米）驱动二次相位，单位回归已由测试锁定。

**光瞳面积定义唯一**：`pupil_area_fraction(R) = pi*R^2/(1920*1200)`，常量集中在该模块一处。R=262 → **0.0936**（光瞳外 0.9064），R=235 → **0.0753**（光瞳外 0.9247）。此口径与冻结来源（issue #270 实测面板 1920×1200、光瞳 R=262 @ (1050,712.5)）一致；圆—方近似 `(R/960)^2` 不是任何冻结来源的口径（在 R=262 时偏小约 20%），已从全部产物移除。

### 2.2 表征 / 潜转移探针（交付 B）

`scripts/ml/jepa/probe_sim2bench.py`：

- 用 `A5_jepa_probe_seed0` 与 `A6_jepa_world_model_seed0` 权重（`sha256` 对照 `manifest_seed0.json` 校验）在实测面板帧上做前向。
- 实测帧来自 `bench_recover_20261220T130800Z`，四个探针 `half / zern / rand_lp / rand_hp`。每类取 3 帧，逐像素中值黑帧扣除热像素后再做暗场校正。
- 面板码按 `code * 2*pi/1023` 解码，按光瞳中心裁剪并重采样到 64 grid。
- A5 系数探针输出按训练时的每模范围裁剪；A6 只截断到其 8 维动作空间（不可把 64 维任务 B 动作硬塞进 A6）。
- 排序用四个探针两两成对的相对距离（Spearman）与 bench 修正前后并列比对。

### 2.3 多形状实测复算（交付 B 的下限版）

`scripts/ml/jepa/multishape_sim2bench.py`：源 `pilot_multishape_20261128_4shapes` 的 `config.json` 与 `capture_*.npz`（含 `model_phase`）在磁盘 / git / LFS 均不存在；`replay/` 下 `phase_*_0.2ms.npy` 是**采集帧而非相位**。因此本脚本只读现存 8 个实测帧 + 平场 + 暗帧，按任务几何（100 CCD px 窗、80 µm 目标、1023 灰阶）复算 EE / CV、目标相关与曝光归一化光量，**不写任何模型前向数值**。

### 2.4 DM 无波前闭环（交付 C）

`scripts/ml/jepa/dm_sim2bench.py`：以 `TaskBEnv` 子类 `BenchRenderEnv` 把 `_frame` 换成 `BenchForward.forecast_pupil`，像差钉死为实测 `zern` 面板（灰阶按 `code*2*pi/1023` 还原，RMS 2.611 rad）。DM 接口、`reset/step`、`objective` 契约不动；B3 / B4 直接 `load_arm` 注入 seed0 权重，不改其 `solve`。三臂各 24 步 × 3 个 test 场景，物理分 frozen / bench262 / bench235 三档。整个运行是离线仿真，**不接真实 DM**。

---

## 3. 实验设置

| 项 | 值 |
|---|---|
| 设备 | 无；纯 CPU 仿真（`torch.set_num_threads(1)`） |
| 权重 | `A5_jepa_probe_seed0` / `A6_jepa_world_model_seed0` / `B3_acjepa_seed0` / `B4_ablation_seed0`，`manifest_seed0.json` 哈希校验 |
| 实测帧 | `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z`（13 帧） |
| 多形状帧 | `data/debug/bench_forward_calib_20261208/replay/`（8 帧 + 平场 + 暗帧） |
| DM 像差 | `panels/zern.npy`，RMS 2.611 rad，固定 |
| 光瞳几何 | R=262 @ (1050, 712.5)，面板 1920×1200，`pupil_area_fraction=pi*R^2/(1920*1200)` |
| DM 闭环 | 3 个 test 场景 × 3 臂 × 3 档物理 × 24 步，预算固定 |
| 环境 | `.venv` Python，`PYTHONPATH=src`，`AO_SKIP_CUBLAS_PRELOAD=1` |

---

## 4. 结果

所有数值由各产物 JSON 独立复算，产物在 `data/debug/jepa/sim2real_20261221/`（`gitignore` 内，不入库）；报告只引用可复算数字。

### 4.1 前向适配层一致性（交付 A）

`tests/ao_shaping/ml/jepa/test_bench_forward.py` 20 项测试全部通过（`EXIT 0`），覆盖：Fourier 路径与 `reference_far_field_float64` 在 64 / 128 / 256 grid 上 `array_equal`；pupil 路径与 `TaskBEnv._frame(noise=False)` 精确一致；门控、灰阶编码、离焦（毫米口径）、相机模糊方向性、deficit report，以及**面积定义** `1 - MEASURED_OUTSIDE_PUPIL_AREA_FRACTION == pi*262^2/(1920*1200)`。

### 4.2 表征 / 潜转移探针（交付 B）

四个探针对 A5 / A6 的 Spearman 相关（n=4，见 §5 局限）：

| 基线扣除 | 对比 | A5 | A6 |
|---|---|---|---|
| 暗帧 −8 截断 | frozen | 0.257 | −0.029 |
| 暗帧 −8 截断 | bench262 | −0.600 | −0.429 |
| 暗帧 −8 截断 | bench235 | −0.657 | −0.657 |
| 暗帧不扣（仅暗场） | frozen | −0.086 | 0.143 |
| 暗帧不扣（仅暗场） | bench262 | 0.143 | 0.771 |
| 暗帧不扣（仅暗场） | bench235 | 0.600 | 0.886 |

- 排序相关性对基线扣除口径**方向敏感**：−8 截断时 bench 修正使相关性变差，不扣时反而更好。这本身说明 4 个探针不足以定义稳定排序，见 §5。
- A6 一步潜转移（实测帧，暗帧 −8 截断）：动作条件误差 3.6e-5~1.2e-4、零动作 3.6e-5~1.2e-4、动作错位 3.6e-5~1.2e-4、保持恒等 4.3e-5~1.1e-4。**动作条件没有把潜转移误差压到零动作以下**，A6 的一步预测在真实帧上不体现动作敏感性。
- `rand_lp` / `rand_hp` 在 A6 的 8 维 Zernike 动作空间中的相对投影残差为 **96.0% / 99.99%**，属分布外，探针的相关性数值不可当作排序能力结论。

### 4.3 多形状实测复算（交付 B 下限版）

逐帧 measured（100 CCD px 窗；整形 / 平场为同曝光归一化）：

| 形状 | target_pearson | EE_ROI | CV | 整形/平场 |
|---|---|---|---|---|
| square_seed | 0.500 | 0.916 | 1.352 | 0.187 |
| square_final | 0.497 | 0.922 | 1.358 | 0.188 |
| triangle_seed | 0.763 | 0.802 | 0.451 | 0.193 |
| triangle_final | 0.759 | 0.805 | 0.453 | 0.191 |
| circle_seed | 0.604 | 0.887 | 1.026 | 0.189 |
| circle_final | 0.612 | 0.891 | 1.008 | 0.192 |
| star_seed | 0.741 | 0.721 | 0.408 | 0.191 |
| star_final | 0.737 | 0.724 | 0.410 | 0.190 |

- 重建窗的 measured `target_pearson` 与旧 `ordering_agreement.json` 的 measured 值最大差 0.025、平均 0.016，说明窗定位可信。
- 曝光归一化：平场 0.05 ms 总量 865,297 次，×4 归一到 0.2 ms（`flat_0.2ms` 已饱和不可用）；整形 / 平场同曝光均值 **0.190**。该值基于 `replay/` 的 972×1296 中心裁切，与历史全帧 2592×1944 的 0.386 / 0.31 口径不可直接比较，仅在同裁剪内自洽。
- 圆形 / 方形形状的 EE 较高但 CV 很大（1.0~1.36），三角 / 星形 EE 较低但 CV 小（0.41~0.45）：实测帧仍是目标形状与 PSF 相当的弥散分布，而非干净整形。

### 4.4 DM 无波前闭环（交付 C）

同场景三档物理下的平均客观值（3 场景，24 步）：

| 物理/臂 | 起始 obj | 结束 obj | Δobj | 胜率 |
|---|---|---|---|---|
| frozen / B1_spgd | 0.026426 | 0.027252 | **+0.000825** | 1.00 |
| frozen / B3_acjepa | 0.026426 | 0.024728 | **−0.001698** | 0.00 |
| frozen / B4 | 0.026426 | 0.025821 | −0.000605 | 0.00 |
| bench262 / B1_spgd | 0.003393 | 0.003401 | +0.000008 | 1.00 |
| bench262 / B3_acjepa | 0.003393 | 0.003371 | −0.000022 | 0.00 |
| bench262 / B4 | 0.003393 | 0.003385 | −0.000008 | 0.00 |
| bench235 / B1_spgd | 0.002726 | 0.002729 | +0.000003 | 1.00 |
| bench235 / B3_acjepa | 0.002726 | 0.002716 | −0.000010 | 0.00 |
| bench235 / B4 | 0.002726 | 0.002722 | −0.000003 | 0.00 |

**口径声明**：表中 objective 为 `peak_concentration`（越大越好），Δobj 为其闭环前后差。**本表 objective / Δobj 仅作闭环诊断**，与冻结任务 B 的判据（Strehl / ΔStrehl，中位数）**不是同一个量，不可直接比较**；本节任何方向性观察都不构成对冻结 B1 / B3 / B4 判据的翻案或新证据。

**冻结行 sanity check**：frozen 三臂的起始 objective 与冻结原始行 `frozen_clean_rows` 逐位一致——三个场景 `disc_dynamic_000` = 0.0264005、`disc_dynamic_001` = 0.02642463、`disc_dynamic_002` = 0.02645383，均值 0.02642632，即表中 frozen 起始值 0.026426。说明闭环 `reset` 复用了冻结原始帧，没有引入偏移（数据见 `data/debug/jepa/sim2real_20261221/dm.json` 的 `frozen_clean_rows` 及各臂 `scenarios[].start_objective`）。这是一个好的健全性检查；bench262 / bench235 的起始值因门控而改变，与冻结原始行不同属预期。

- **门控的作用**：起始 objective 从 frozen 的 0.0264 降到 bench262 的 0.00339、bench235 的 0.00273——受照光瞳外光在 bench 物理下**不进入整形环**，光斑起始对比度整体下降约一个量级。这与“光瞳外零级占主导”的既有判断一致。
- **只有 SPGD 在三种物理下小幅为正**（+0.000825 / +0.000008 / +0.000003），B3 / B4 在三档下都是小幅负改善或无改善。bench 门控后绝对增益被压到噪声量级（1e-5 量级）。
- **frozen 物理下的方向性观察**：SPGD 小幅为正（+0.000825），B3 / B4 为负（−0.001698 / −0.000605），方向上与冻结任务 B 的 B1 优于 B3 / B4 一致——但**只限方向一致**：此处量纲是 `peak_concentration`，冻结判据是 Strehl / ΔStrehl 中位数，不可直接比较，也**不构成对冻结判据的翻案或新证据**。该 frozen 物理正是被 bench 修正否决的理想前向，只能在诊断口径并列。

---

## 5. 讨论与局限

- **n=4 的排序没有统计意义**：探针只有 half / zern / rand_lp / rand_hp 四个样本，Spearman 对单点翻转高度敏感；且两个随机相位在 A6 动作空间残差 96% / 99.99%，属分布外。**B 的“原始权重是否保持排序能力”无法在本批数据上定论**，列为 Remaining。
- **动作条件效应未显现**：A6 在真实帧上一动作步的潜转移误差与零动作、动作错位同量级，未体现动作敏感性。这与漂移归因结论一致，但同样受限于样本与分布外探针。
- **模型侧三路对比缺失**：`pilot_multishape` 原始 run 的 `config.json`（逐帧目标几何）与 `capture_*.npz`（含 `model_phase`）在磁盘 / git / LFS 全部丢失，`replay/` 的 `phase_*.npy` 是帧不是相位。因此**无法**用修正后的 bench 前向重跑 frozen vs R262 vs R235 的模型侧 `target_pearson` / EE 排序，也无法复算 28 对排序一致性。本报告的多形状结果是**仅实测帧**的下限版，旧 `verify/evidence/ordering` 数值都是**旧离焦口径**，只作参考。
- **闭环不等于实机**：DM 闭环是离线仿真 + 实测像差，DM 仿真器使用占位行程 `stroke_um=1.5`（警告：`NLight DM stroke is undocumented in this repo; using placeholder stroke_um=1.5 um. Treat absolute phase as uncalibrated.`），所以绝对相位与实机表现不可据此确认。
- **光瞳与总光量限制仍在**：实测帧光量约为平场 0.19（同裁切口径），bench 门控把起始客观值压到 0.003 量级，两者一致指向光瞳外能量占比高、整形可搬运光有限这一结构性限制——这不是算法能补的。

---

## 6. 结论

1. bench 前向适配层可零侵入复用：默认全关与冻结前向逐字节一致，20 项定向测试通过。
2. 冻结 JEPA 权重在真实帧上**没有表现可分辨的排序或动作条件能力**；bench 修正只在算术上把仿真拉近实测，没有改变这一负结论。
3. 光瞳外零级能量与总光量限制在 real 帧与 bench 闭环里都仍然存在；违反此限制的“改进”不可信。
4. 模型侧三路对比与真实 DM 动作—前后帧判定**无法离线完成**，见 Remaining。

---

## 7. 剩余事项（Remaining，不得虚报完成）

- **排序能力定论**：需要在多于 4 个、且在 A6 / A5 动作分布内的探针上重做表征与一步转移，才能回答冻结权重是否保持排序。
- **模型侧三路对比**：需恢复 `pilot_multishape` 原始 run（`config.json` + 含 `model_phase` 的 `capture_*.npz`），才能用修正后的 bench 前向复算 frozen vs R262 vs R235 与 28 对排序一致性。
- **真实 DM 判定**：闭环的 `Δobj` 在离线仿真里由占位 DM 行程决定；真实 DM 的绝对相位与达到的客观值必须上机测量，下列判定依赖真实前后帧：
  1. 真实 DM 动作是否产生 bench 前向预测的相位变化（预测能力）；
  2. 真实闭环在 24 步预算下是否达到仿真 `Δobj` 量级；
  3. 真实光瞳外能量占比是否与 R=262 门控一致。
- **上机前置 checklist**：确认 DM / CCD / SLM 在线与光轴；固定曝光与平场归一化口径；用实测 zern 面板作像差种子；每个动作步记录前后帧与总光量；扣减口径与冻结口径并列记录，不得用扣减口径推翻冻结判据。

---

## 8. 复现

```bash
# 环境
export PYTHONPATH=src
export AO_SKIP_CUBLAS_PRELOAD=1
# 前向适配层定向测试（期望 20 passed, EXIT 0）
.venv/Scripts/python.exe -m pytest -q tests/ao_shaping/ml/jepa/test_bench_forward.py

# 表征 / 潜转移探针
.venv/Scripts/python.exe scripts/ml/jepa/probe_sim2bench.py

# 多形状实测复算（下限版，仅实测帧）
.venv/Scripts/python.exe scripts/ml/jepa/multishape_sim2bench.py

# DM 无波前闭环（离线仿真 + 实测像差）
.venv/Scripts/python.exe scripts/ml/jepa/dm_sim2bench.py --steps 24 --limit 3 \
    --out data/debug/jepa/sim2real_20261221/dm.json
```

产物：`data/debug/jepa/sim2real_20261221/{probe,shapes,dm}.json`。

---

## 9. 环境与证据

- Python：`.venv`；torch CPU；单线程。
- 冻结权重：`report/shape_trials/jepa_offline_supplement_20261219/weights/`（`sha256` 对照 `manifest_seed0.json`）。
- 实测帧：`data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z/`。
- 多形状帧：`data/debug/bench_forward_calib_20261208/replay/`。
- DM 闭环 `bench_forward_sha256` 记录于 `dm.json`，用于锁定所用适配层版本。
- 冻结判据、划分、既有产物均未修改；新口径全部与冻结口径并列，不翻案。
