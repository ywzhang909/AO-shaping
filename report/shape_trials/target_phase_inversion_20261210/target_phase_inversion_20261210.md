# 目标远场到 SLM 相位：冻结前向上的可微反演（离线验证）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/target_phase_inversion_20261210.py`](../../../scripts/slm/target_phase_inversion_20261210.py)
> **复现命令**: `python scripts/slm/target_phase_inversion_20261210.py --holdout cross --device cuda --fit-steps 0 --invert-steps 220`
> **数据/关联脚本**: [`scripts/slm/target_phase_inversion_20261210_figures.py`](../../../scripts/slm/target_phase_inversion_20261210_figures.py)
> **数据/关联脚本**: [`scripts/slm/target_phase_inversion_20261210_bench_plates.py`](../../../scripts/slm/target_phase_inversion_20261210_bench_plates.py)
> **运行环境**: 离线（纯 numpy/torch 读采集产物，不占用 SLM/CCD/激光）
> **说明**: 目标远场 → SLM 相位的离线反演闭环（三层：冻结前向 + few-shot 在线适配 + 可微反演）。全部指标为**离线模型结论**、未扣减冻结判据，**非机上结论**。few-shot 用方/三角/圆 seed 帧拟合强度侧 nuisance（exposure_gain/pedestal/zero_level 联合线性最小二乘 + psf_sigma 小网格 Pearson 扫描），留出未见形状 cross 检验。有效光瞳半径按 few-shot 远场 Pearson 选定 R=487（物理口径 R=262）；R=420–487 平台内不敏感，降到物理半径 262 时明显退化。反演相对种子相位与迁移 shaping 算法同前向预测均三项冻结指标同向改善（EE_ROI 0.284/CV 0.089/Pearson 0.886）。采集批次 *_transfer 帧实为 32 周期 blaze 几何对照，**不是** transfer shaping 输出，仅作几何对照；真正 transfer shaping 基线改为迁移优化器 final 相位经同一适配前向预测。交付 1200×1920 float64 弧度相位盘与物理 2π=993 灰度侧车（与驱动编码标度 1023 区分）。机上对照盘（§7）另交付两侧同规格相位盘：真正 transfer shaping 为迁移优化器 60 模型步输出，反演侧沿用冻结前向 + few-shot 适配 + 可微反演，形状为 cross 与 star（均严格未参与拟合）；本节全部为离线模型结论。机上公平对照已完成并给出证伪性结果：十字形反演三项联合胜、星形混合无联合胜者，两者裁定不一致、跨形状泛化未成立；实测裁定见 report/shape_trials/target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md，离线数值不混入实测陈述。
<!-- provenance:end -->

> 生成日期：2026-12-10。本报告只做离线建模与验证，不占用物理设备，不修改采集或建模代码。
> 阅读约定：文中不出现项目内部代号与内部文件名；脚本路径仅见「复现与自检」节。

## 摘要

以「（当前 CCD 远场光斑，当前 SLM 相位，目标远场强度）→ 应加载相位」为目标，本报告给出**冻结前向 + few-shot 在线适配 + 目标→相位可微反演**的完整离线闭环，并在未见形状上验证。核心结论如下。

1. **三层结构成立**：物理前向为既有冻结前向（其上叠加光瞳门控、曝光/台基/零级/PSF 强度侧层，不引入第二套 FFT）；few-shot 用三个已知形状的（相位, 实测远场）锚点联合线性最小二乘拟合强度侧 nuisance + PSF 小网格 Pearson 扫描；反演用同一可微前向的梯度对目标反推相位盘。

2. **留出形状前向保真度**：从未参与拟合的未见形状 seed 帧上，未适配（无门控、无强度侧层）前向对实测帧 Pearson=0.323、总量比=0.411；适配后（选定门控半径 + 拟合强度侧层）Pearson=0.381、总量比=0.979。总量标定从偏离 59% 收敛到偏离 2%，但形状一致性的绝对水平仍受模型—光路残差限制（Pearson 0.38），这是离线模型的本质上限，不是反演算法问题。

3. **反演相对种子相位的增益（未见形状，模型空间，冻结未扣减判据）**：EE_ROI 0.252→0.284、核心 CV 0.148→0.089、目标 Pearson 0.843→0.886，三项冻结指标同向改善；一阶差分峰位置约 135 px、能量占比降 50% 半径大于扫描上限 420 px，有效光瞳半径不能按降 50% 半径估计，必须由 few-shot 远场 Pearson 选定（选定 487 px）。

4. **与对照基线比较（同一适配前向，模型空间）**：反演 EE_ROI=0.284 / CV=0.089 / Pearson=0.886，高于迁移 shaping 算法同前向预测（0.250 / 0.119 / 0.850）；0 相位模型帧 EE_ROI 更高（0.354）但核心 CV 高达 2.55、Pearson 仅 0.258——EE_ROI 单指标会被未成形的中央亮斑抬高，须与 CV、Pearson 联合判读。采集批次的「transfer」帧实为 32 周期水平 blaze 几何对照（实测 EE_ROI=0.214 / CV=2.724 / Pearson=0.182），**不是** transfer shaping 算法输出，报告把它单独列为几何对照，不参与成形判定。

5. **交付产物**：1200×1920 float64 弧度相位盘与按物理 2π=993 灰度（1064 nm）编码的侧车；驱动编码标度 1023 与物理灰度 993 在复现与产物清单中显式区分。所有反演指标为**离线模型结论**，非机上结论，机上验证另行安排。

## 1. 背景与目标

上一阶段（`target_phase_literature_20261210`）调研确认：目标→相位的经典路线（GS/HIO/MRAF）是仿真模型上的优化器，对模型与真实光路不一致敏感；可微前向 + 自动微分反演已成为主流替代，其中相机在环（CITL）校准用于提取系统 nuisance 参数。本报告把这一路线落到本台：以既有冻结前向为骨架，叠加门控与强度侧层，用少量（相位, 实测远场）锚点在线适配 nuisance，再对未见目标反推相位盘。

**判据口径**：所有「改善/达标」判定一律用**冻结（未扣减）**指标——即对实测/预测帧直接计算 EE_ROI、核心 CV、目标 Pearson，不扣台基、不扣零级。扣台基/扣零级只进诊断表。位移类指标用峰值位置或已扣零级质心。

## 2. 方法

### 2.1 物理前向（层 1）

沿用既有冻结前向 `predict`（含其光瞳门控 `pupil_gate`），**不新增第二套 FFT**。门控、PSF、归一化均为既有前向之上的层。有效光瞳半径 R 列为 few-shot 在线适配参数（见 2.2）。

### 2.2 强度侧层与 few-shot 适配（层 2）

强度侧后处理（可微）：

```
img = ip * exposure_gain + pedestal + zero_level_贡献(零级位置, 零级宽度) ⊗ PSF(sigma)
```

nuisance 向量为 `(exposure_gain, pedestal, zero_level, psf_sigma)`。适配采用**联合线性最小二乘**拟合 `(gain, pedestal, zero_level)` + `psf_sigma` 小网格 Pearson 扫描（原 Adam 方案废弃：Pearson 对 gain/pedestal 不敏感，Adam 从 gain=1 爬不到最小二乘 gain≈1162）。

适配锚点为三个已知形状的（相位, 实测远场）帧；留出未见形状 seed 帧不参与拟合，构成真正的留出检验。

### 2.3 目标→相位反演（层 3）

用同一可微前向（选定 R + 拟合强度侧层）的梯度，对目标远场强度反推 SLM 相位盘。优化目标为 `ShapeObjective` 的 ROI 能量 + 核心 CV 组合损失（承接既有 `evaluate` / `image_metrics` 口径）。

## 3. 实验设置

| 项 | 值 |
|---|---|
| 主批次锚点形状 | 方、三角、圆（已知形状 seed 帧） |
| 留出未见形状 | cross（seed 帧，从未参与拟合） |
| 物理前向 | 冻结前向 checkpoint（SHA256 `4aae1dc8…`） |
| 面板 | 1200×1920；`model_phase`（384×384）经既有映射到 `panel_phase` |
| 相机窗口 | 221×221 像素，窗口跨度 440 CCD px；目标边长 80 CCD px |
| 光瞳物理半径（checkpoint） | 262 px @ (1050, 712.5) |
| 物理 2π 灰度 | 993 @1064 nm |
| 驱动编码标度 | 1023 |
| 反演步数 | 220 |
| 设备 | cuda |

## 4. 结果

### 4.1 few-shot 半径锚点扫描与选定

| R（面板 px） | 锚点平均 Pearson | 总量比 |
|---|---|---|
| 90 | 0.6280 | 1.000 |
| 135 | 0.6438 | 1.000 |
| 180 | 0.6585 | 0.981 |
| 220 | 0.6641 | 0.981 |
| 262 | 0.6670 | 0.981 |
| 300 | 0.6779 | 0.981 |
| 360 | 0.7057 | 0.980 |
| 420 | 0.7180 | 0.980 |
| 460 | 0.7185 | 1.004 |
| **487** | **0.7189** | **1.007** |

选定 R=487 px。R=420–487 呈近似平台（Pearson 0.7180→0.7189），说明在此区间半径估计对结果不敏感；R=262（checkpoint 物理半径）Pearson=0.667，明显低于平台，故不采用。

**实测能量占比扫描与半径判据**：实测 E(r)/E(0) 曲线（`data/capture/hwverify_s2a_run_20261210T095540` 实测证据）——E(r)/E(0) 降 50% 的半径大于 420 px（扫描上限外，记为 NaN），一阶差分峰位置约 90–135 px（r_diff=135）。因此**有效光瞳半径不能按「降 50% 半径」估计**，必须由 few-shot 远场 Pearson 选定；报告中 R 一律为 few-shot 在线适配参数，与实测扫描曲线口径不同。

### 4.2 留出形状前向保真度

| 配置 | 对实测帧 Pearson | 预测/实测总量比 |
|---|---|---|
| 未适配（无门控、无强度侧层） | 0.323 | 0.411 |
| 适配后（R=487 + 拟合强度侧层） | 0.381 | 0.979 |

总量标定从偏离 −59% 收敛到 −2%；形状一致性 Pearson 由 0.323 提升到 0.381。适配后仍明显低于锚点拟合质量（锚点 Pearson：圆 0.704 / 方 0.610 / 三角 0.843），表明留出形状的前向残差主要来自模型—光路失配，而非强度侧层拟合不足。这界定了离线模型在未见形状上的保真度上限（Pearson≈0.38），是后续反演对比的合理参照。

### 4.3 反演结果与半径敏感性

| 配置 | EE_ROI | 核心 CV | 目标 Pearson | 峰值 |
|---|---|---|---|---|
| **反演（cross_seed）** | **0.2839** | **0.0892** | **0.8859** | 71.4 |
| 种子相位（cross_seed，反演前） | 0.2525 | 0.1476 | 0.8433 | 65.7 |

三项冻结指标同向改善。反演耗时约 1.3 s。

**R 敏感性**（其余参数同选定值，仅改 R）：

| R（面板 px） | EE_ROI | 核心 CV | 目标 Pearson |
|---|---|---|---|
| 262 | 0.2690 | 0.3509 | 0.6814 |
| 360 | 0.2848 | 0.1116 | 0.8659 |
| 487 | 0.2839 | 0.0892 | 0.8859 |

R 从 487 降到 262 时核心 CV 由 0.089 恶化到 0.351、Pearson 由 0.886 降到 0.681；R=360 与 R=487 的 EE_ROI 几乎相同（0.2848 vs 0.2839）但 CV/Pearson 仍可见差异。说明在选定 R 附近反演对半径的敏感度较低（平台），但偏离到物理半径则显著退化，故半径选定的重要性集中在「是否落在平台」而非平台内的精确值。

### 4.4 与对照基线比较（同一适配前向，模型空间）

| 基线 | EE_ROI | 核心 CV | 目标 Pearson | 峰值 | 说明 |
|---|---|---|---|---|---|
| 反演（cross_seed） | 0.2839 | 0.0892 | 0.8859 | 71.4 | 本方法 |
| 迁移 shaping 算法（final 相位，同前向预测） | 0.2497 | 0.1186 | 0.8499 | 61.0 | 真正 transfer shaping 基线（模型空间） |
| 0 相位（模型帧） | 0.3536 | 2.5517 | 0.2579 | 1196.6 | 未成形中央亮斑 |
| blaze 几何对照（实测帧） | 0.2141 | 2.7240 | 0.1823 | 1238.0 | 32 周期水平 blaze，仅作几何对照 |

反演在 EE_ROI、核心 CV、目标 Pearson 三项上均优于迁移 shaping 算法同前向预测（0.284 vs 0.250、0.089 vs 0.119、0.886 vs 0.850），在模型空间内相对「真正 transfer shaping 基线」成立。

**重要口径澄清**：

- **0 相位帧 EE_ROI 更高（0.354）但核心 CV 高达 2.55、Pearson 仅 0.258**：EE_ROI 单指标会被未成形的中央亮斑抬高（光集中在目标框中央），必须与 CV、Pearson 联合判读。这也说明 EE_ROI 单独不能作为「成形成功」判据。
- **采集批次「transfer」帧是 32 周期水平 blaze 几何对照**（平移光约 236 px 打出目标框），**不是** transfer shaping 算法输出，绝不能当成形上界或真正 transfer 基线。报告把它单独列为「blaze 几何对照」，仅用于说明几何上能把能量搬进目标框，不参与成形判定。
- 表中「反演」与「迁移 shaping 算法」均为**模型空间**预测（同一适配前向、同一未扣减口径），不是机上实测；「blaze 几何对照」为机上实测帧。三者不可直接当作同口径实测对比。

### 4.5 拟合强度侧层参数（few-shot 适配结果）

| 参数 | 值 |
|---|---|
| exposure_gain | 1607.0 |
| pedestal | 15.12 |
| zero_level | 0.0 |
| psf_sigma | 6.0 |

pedestal 与实测中值（约 15 counts）一致；总量比约 0.98。

## 5. 交付产物与口径

| 产物 | 形状 | dtype | 范围 | SHA256 |
|---|---|---|---|---|
| 相位盘（弧度） | 1200×1920 | float64 | −11.85 … +9.28 rad | `795654e2…` |
| 相位盘（灰度侧车） | 1200×1920 | uint16 | 0 … 993 | `163717dc…` |

- **物理 2π=993 灰度 @1064 nm** 用于把弧度编码为灰度侧车；**驱动编码标度 1023** 是驱动接口的满量程，两者是不同层级的量，本报告只把灰度侧车按 993 编码，并在复现中注明与 1023 驱动标度的区分。
- 相位盘为全帧（1200×1920），非窗内局部；相位值可负（弧度环绕），灰度侧车按 2π 取模后映射到 0–993。
- 全部产物在 `data/debug/target_phase_inversion_20261210/`（原始数据不动，派生/配置/输出隔离）。

## 6. 讨论

1. **离线模型保真度是当前上限**：留出形状前向 Pearson 仅 0.38，表明冻结前向对未见过光路的形状仍有明显残差。反演相对种子相位和迁移 shaping 基线的增益是在**这一模型空间**内成立的结论；增益能否平移到机上，取决于模型—光路残差能否进一步压缩（如更精确的光瞳幅度、零级/台基建模、像素串扰），这是后续机上验证前的先决条件。

2. **半径口径必须统一**：有效光瞳半径不能按实测「降 50% 半径」估计（该值 >420 px、超出扫描上限），必须由 few-shot 远场 Pearson 选定。R=420–487 平台内结果对半径不敏感，但偏离到 checkpoint 物理半径 262 px 时反演明显退化——因此「是否落在平台」比「平台内精确值」更重要。

3. **EE_ROI 单指标不可靠**：0 相位帧 EE_ROI 反而最高，因其为未成形中央亮斑；判定必须联合核心 CV 与目标 Pearson。

4. **相对基线口径**：本报告用「迁移 shaping 算法同前向预测」作真正 transfer shaping 基线，并把采集批次的 blaze 帧降级为几何对照。若读者此前看到「相对 transfer 基线成立」的说法，其基线是 blaze 几何对照（构造性结果），不是 transfer shaping 算法基线；两者口径不同，本报告以算法基线为准。

## 7. 机上对照盘：真正 transfer shaping 算法相位盘与反演相位盘

**目的**：公平机上验证需要两侧的相位盘。第 4.4 节给的「迁移 shaping 算法同前向预测」是**模型空间指标**，不是可直接加载到 SLM 的相位盘。本节把两侧都补齐：针对同一未见目标，一侧为迁移优化器真正输出的 transfer shaping 相位盘，另一侧为反演流程输出的反演相位盘，两者同规格、可上机对照。

### 7.1 形状选择与留出确认

- 参与 few-shot 拟合（强度侧 nuisance 适配）的形状：**方形、三角形、圆形**的 seed 帧。
- 机上对照盘的目标形状：**十字形（cross）与星形（star）**，两者均**未参与**拟合，属严格留出。适配参数（门控半径与曝光增益 / 台基 / 零级 / PSF 尺度）沿用第 4.1 节按 few-shot 远场 Pearson 选定的半径 R=487 及其拟合强度侧参数，对这两个形状**不作任何再拟合**。

### 7.2 两侧相位盘的生成与来源

| 侧 | 生成方式 | 初始化 / 目标 |
|---|---|---|
| transfer shaping | 迁移优化器（可微离焦均匀化目标函数 + 光栅型初始化），60 个模型步；输出模型网格相位后按既有面板映射转为 1200×1920 | 目标形状掩膜由冻结目标场重建，中心与边长沿用既有生成口径 |
| 反演 | 冻结前向（选定门控半径 R=487）+ 已拟合强度侧层 + 形状目标函数梯度反演，220 步 | 该形状的 seed 相位为初始化；目标同上 |

**复现性交叉校验**：迁移优化器对十字形的重跑结果与既有相位盘逐点最大偏差 5.5e-6 rad，说明本侧实现可复现，**并非**采集批次里的 32 周期 blaze 几何对照冒充 transfer。

### 7.3 规格（每帧独立、原始 dtype）

| 相位盘 | 目标形状 | 来源 | 形状 | dtype | SHA256 |
|---|---|---|---|---|---|
| 弧度盘（transfer shaping） | cross | 迁移优化器 final | 1200×1920 | float64 | `9a155bca…` |
| 灰度侧车（transfer shaping） | cross | 迁移优化器 final | 1200×1920 | uint16 | `7ebadab0…` |
| 弧度盘（反演） | cross | 反演流程 | 1200×1920 | float64 | `8721b586…` |
| 灰度侧车（反演） | cross | 反演流程 | 1200×1920 | uint16 | `cebcd0c8…` |
| 弧度盘（transfer shaping） | star | 迁移优化器 final | 1200×1920 | float64 | `382f2a48…` |
| 灰度侧车（transfer shaping） | star | 迁移优化器 final | 1200×1920 | uint16 | `e1c7f739…` |
| 弧度盘（反演） | star | 反演流程 | 1200×1920 | float64 | `834439f1…` |
| 灰度侧车（反演） | star | 反演流程 | 1200×1920 | uint16 | `a42dd67d…` |

- 弧度盘保留原始弧度值（可负、含环绕）；灰度侧车按**物理 2π=993**（@1064 nm 设备读数口径）编码，**驱动编码标度 1023 属另一层级**，两者严格区分，侧车不作驱动直发标度。全部灰度侧车实测取值范围 0…993（未越界）。
- 来源标注（反演 vs 迁移优化器 final）与目标形状逐帧记录在 `data/debug/target_phase_inversion_20261210/phases_bench/` 的 manifest 中；原始数据不动。

### 7.4 模型空间诊断（同一适配前向，冻结未扣减判据）

| 侧 | 目标形状 | EE_ROI | 核心 CV | 目标 Pearson |
|---|---|---|---|---|
| transfer shaping | cross | 0.2497 | 0.1186 | 0.8499 |
| 反演 | cross | 0.2839 | 0.0892 | 0.8859 |
| transfer shaping | star | 0.1703 | 0.2170 | 0.8204 |
| 反演 | star | 0.2419 | 0.4020 | 0.8038 |

同一形状 seed 相位的前向保真度（留出帧从未参与拟合，用于确认模型对该形状的残差水平）：

| 目标形状 | 未适配 Pearson / 总量比 | 适配后 Pearson / 总量比 |
|---|---|---|
| cross | 0.3227 / 0.411 | 0.3813 / 0.979 |
| star | 0.6217 / 0.405 | 0.7413 / 1.006 |

**关键读法**：十字形上反演三项冻结指标同向优于 transfer shaping（与第 4.4 节一致）；星形上反演的 EE_ROI 高于 transfer shaping，但核心 CV（0.402 对 0.217）与目标 Pearson（0.804 对 0.820）**劣于** transfer shaping。该形状未适配前向对实测帧 Pearson 已达 0.622（高于十字形的 0.323），模型对其残差本就较小、反演余量有限。因此**机上对照必须以三项指标联合判读，且不得假定反演在全部形状上占优**；星形是预期反演不占优的形状，其相位盘仍交付以便公平对比。

### 7.5 口径与限制

- 本节全部指标为**离线模型结论**（冻结未扣减判据），非机上结论；机上对照已完成，实测裁定按 [机上公平对照报告](../target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md) 的冻结口径联合判读，离线数值不混入实测陈述。
- 采集批次 `*_transfer` 帧为 32 周期 blaze 几何对照，**不得**充当 transfer shaping 基线；本节的 transfer 侧为迁移优化器真正输出。

## 8. 任务项与后续

- [x] 冻结前向 + 强度侧层 + few-shot 适配 + 可微反演三层闭环（离线）。
- [x] 未见形状留出检验（前向保真度 + 反演指标）。
- [x] 真正 transfer shaping 算法基线（同前向预测）替代 blaze 几何对照。
- [x] 半径口径统一（few-shot Pearson 选定，不用降 50% 半径）。
- [x] 机上验证：把反演相位盘加载到 SLM，采集远场帧，按冻结判据（EE_ROI / 核心 CV / 目标 Pearson）与迁移 shaping 基线对比——已完成，见 [机上公平对照报告](../target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md)；实测结论为证伪性结果，十字形反演三项联合胜、星形混合无联合胜者，跨形状泛化未成立。
- [ ] 模型—光路残差压缩（光瞳幅度、零级/台基、像素串扰建模）以提升留出保真度。

## 9. 结论

在冻结前向模型空间内，few-shot 在线适配 + 目标→相位可微反演在未见形状上相对种子相位与迁移 shaping 算法基线均给出三项冻结指标同向改善（EE_ROI 0.284、核心 CV 0.089、目标 Pearson 0.886），且交付了满足规格的 1200×1920 float64 弧度相位盘与 993 灰度侧车。所有指标为**离线模型结论**。机上公平对照已完成（见 [报告](../target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md)）：十字形反演三项同向占优，星形反演仅窗内能量占比升高、核心变异系数与目标相关系数劣于迁移整形，两者裁定不一致，反演优势跨形状稳定复现未获机上支持；这是证伪性结果，不改写为全胜。

## 复现与自检

```bash
# 1) 主流程（反演 + 半径扫描 + 留出检验 + 产物落盘）
python scripts/slm/target_phase_inversion_20261210.py --holdout cross --device cuda --fit-steps 0 --invert-steps 220

# 2) 报告图（写入 report/.../figures/）
python scripts/slm/target_phase_inversion_20261210_figures.py

# 3) 机上对照盘（真正 transfer shaping 相位盘 + 反演相位盘，cross/star；写入 phases_bench/）
python scripts/slm/target_phase_inversion_20261210_bench_plates.py --device cuda

# 4) 产物形状/dtype 自检（含 phases_bench/ 八帧）
python - <<'PY'
import json, pathlib, hashlib, numpy as np
out = pathlib.Path('data/debug/target_phase_inversion_20261210')
man = json.loads((out/'manifest.json').read_text('utf-8'))
for name, meta in man['phases'].items():
    a = np.load(out/'phases'/name)
    assert a.shape == (1200, 1920), (name, a.shape)
    assert a.dtype == (np.float64 if 'rad' in name else np.uint16), (name, a.dtype)
    assert hashlib.sha256((out/'phases'/name).read_bytes()).hexdigest() == meta['sha256']
print('ok: 2 个相位盘 1200x1920, dtype 与 sha256 与 manifest 一致')
bm = json.loads((out/'phases_bench'/'manifest.json').read_text('utf-8'))
for name, meta in bm['files'].items():
    p = out/'phases_bench'/name
    a = np.load(p)
    assert tuple(a.shape) == tuple(meta['shape']), (name, a.shape)
    assert str(a.dtype) == meta['dtype'], (name, a.dtype)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == meta['sha256'], name
print('ok: 8 帧机上对照盘 shape/dtype/sha256 与 manifest 一致')
PY
```
