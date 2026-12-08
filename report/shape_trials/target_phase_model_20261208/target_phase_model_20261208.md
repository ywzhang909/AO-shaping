# 目标→相位深度学习模型的离线训练与形状族泛化审计（2026-12-08）

<!-- provenance:start -->
> **生成脚本**: [`scripts/ml/train_target_phase_model_20261208.py`](../../../scripts/ml/train_target_phase_model_20261208.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/ml/train_target_phase_model_20261208.py --out data/debug/target_phase_model_dl_20261208`
> **数据/关联脚本**: [`scripts/ml/fig_target_phase_model_20261208.py`](../../../scripts/ml/fig_target_phase_model_20261208.py)
> **数据/关联脚本**: [`src/ml/gsnet/dataset.py`](../../../src/ml/gsnet/dataset.py)
> **数据/关联脚本**: [`src/ml/gsnet/model.py`](../../../src/ml/gsnet/model.py)
> **数据/关联脚本**: [`src/ml/gsnet/train.py`](../../../src/ml/gsnet/train.py)
> **数据/关联脚本**: [`src/ml/gsnet/evaluate.py`](../../../src/ml/gsnet/evaluate.py)
> **运行环境**: 离线
> **说明**: 目标→相位深度学习模型的离线训练与形状族泛化审计：以合成 GS 相位为监督，按目标形状族（训练 square/circle/gaussian/ring，留出 cross/checker）划分，量化相位空间精度与未见形状泛化差距。证据见 data/debug/target_phase_model_dl_20261208/evidence.json。因数据不足、代理前向结构性失真、物理上限与模型无载波/光瞳门控，当前不可上机验证，标记「机上验证未完成」；解锁先决条件见报告「解锁机上验证的先决条件」一节。全程离线，未占用 SLM / CCD / 激光。
<!-- provenance:end -->

## 摘要

本报告记录目标整形形状到 SLM 相位的深度学习模型的**离线**训练与评估结果，并回答"能否上机验证"这一问题。模型 `FourierGSNet` 在 `64×64` 控制网格上以合成 Gerchberg–Saxton（GS）相位为监督，按**目标形状族**划分训练/评估（非像素随机拆分），训练 40 epoch（GPU，`best_epoch=37`，`best_loss=0.2907`，`202.6 s`）。

主要结论：

- 在**训练形状族**（square / circle / gaussian / ring）上，相位空间精度高：圆形平均绝对误差 `phase_MAE = 0.2835 rad`、`cosine = 0.9185`；模型自身前向的整形质量 `far_corr = 0.9979`、`EE_ROI = 0.9344`。
- 在**完全未见过的留出形状族**（cross / checker）上，前向整形质量仍高（`far_corr = 0.9594`、`EE_ROI = 0.9154`），但**相位空间泛化明显下降**：`phase_MAE = 0.8932 rad`（约为训练族的 3.2 倍）、`cosine = 0.5224`。这量化了"同一目标可由多个相位实现、相位本身并非唯一"导致的泛化代价。
- **本模型当前不可上机验证**。它的前向是纯 FFT 合成物理（无硬边受照光瞳、无 PSF 低通、无载波），与实测光路结构性不一致；且不存在真实的"（帧, 目标）→ 相位"训练对。因此本报告标记 **"机上验证未完成"**，并单列「解锁机上验证的先决条件」。
- 本报告的结果是**离线合成数据**上的相位恢复精度与泛化证据，**不构成**"达到或超过 transfer shaping 基线"的机上效果声明。

## 引言（问题与目标）

**目标**：训练一个深度学习模型，以（当前 SLM 相位 + CCD 远场帧 + 光路探测信息 + 目标整形形状）为输入，直接预测应加载的 SLM 相位，并能泛化到训练中未出现的新目标形状。完成判据是**机上效果**：把预测相位加载到在线 SLM，在相同目标与曝光下，其远场整形质量（`EE_ROI`、核心区 `CV`，口径见 `docs/slm/slm_mil_transfer_methodology.md`）达到或超过现有 transfer shaping 基线（`src/ao_shaping/tools/slm/transfer` 及其 MIL 变体）。相位预测精度仅作辅助证据。

**本阶段要回答的问题**：

1. 在现有数据与公开的合成物理下，目标→相位模型能达到多高的相位空间精度？
2. 对训练中从未出现的目标形状族，泛化差距有多大？
3. 该模型能否作为"可上机验证"的候选？若不能，缺什么？

**本阶段拒绝的做法**：把合成物理下好看的离线整形指标（`far_corr≈0.96–0.998`）当成机上效果；把按像素随机拆分得到的训练/测试当泛化证据。

## 数据与方法

### 数据审计结论

对本仓库 `data/debug` 下可用数据的审计（沿用 `report/shape_trials/target_phase_readiness_20261208/` 的证据）：

| 数据集 | 规模 | 是否含目标掩膜 | 能否构造 (目标→相位) 监督对 |
|---|---|---|---|
| `run8_e1e2e3_*` | 86 样本 / 27 个不同相位 | 否（固定探针帧） | 否 |
| `ml.hwdataset` | 1893 条 | 否（前向 only） | 否 |
| `pilot_multishape_20261128_4shapes` | 8 组采集（4 形状 × seed/final） | 是 | 否（每形状仅 1 个相位） |

**结论**：全仓库**不存在**真实的"（帧, 目标）→ 相位"训练对。唯一带目标掩膜的真实数据只有 8 组 pilot 采集，每个形状只有 1 个相位，远不足以构造"每形状多相位 + 留出形状集"的训练/验证/测试结构。

### 为何用合成 GS 监督对

由于真实监督对缺失，本实验用 `ml.gsnet` 的 `compute_gs_phase`（60 次 FFT-GS 迭代）从**目标强度 + 高斯光源**生成真值相位，构造 `(source_intensity, target_intensity, gt_phase)` 监督对。这使"目标→相位"映射的**学习与泛化**可离线量化，但必须明确：**合成物理不等于实测光路**，其结论只描述"在 GS/FFT 物理下模型学到了什么"，不是机上证据。

### 预处理口径（固定记录，训练与推理一致）

- 强度归一化：`source_intensity`、`target_intensity` 各自除以自身最大值（`/ max`）。
- 相位居中：预测与真值相位各自减去面板均值（`phase - phase.mean()`）。
- 误差度量：圆形差 `angular_difference`（把 `pred - gt` 包裹到 `(-π, π]`），避免 `±π` 跳变被当成大误差。
- 控制网格：`grid = 64`（可精确平铺 `1920×1200` 面板：`1920/64=30`、`1200/30=40`）。
- 训练/推理使用同一 `ShapeFamilyDataset` 预处理路径，未引入随机增强。

### 相位族划分（按目标形状族，非像素随机拆分）

- **训练形状族** `TRAIN_SHAPES`：`square`、`circle`、`gaussian`、`ring`。
- **留出形状族** `HELD_OUT_SHAPES`：`cross`、`checker`（训练中**从未出现**）。

`ShapeFamilyDataset` 按确定性循环把形状分配给样本（保证每个形状族在集合内均衡出现），目标尺寸在 `[0.15, 0.45]×grid` 内随机。训练集 640 样本、评估集 160 样本（每个评估集都含 4 个形状族、各 40 样本）；留出集 160 样本（2 个形状族、各 80 样本）。**评估集与训练集不共享像素，且留出形状族完全不参与训练。**

### 模型结构与训练配置

| 项 | 值 |
|---|---|
| 模型 | `FourierGSNet`（10 个 unrolled FFT layer，`base_channels=32`） |
| 参数量 | `7,344,650` |
| 网格 | `grid = 64` |
| 光源 | `source_type = "gaussian"` |
| 训练 epoch | `40`（`best_epoch = 37`，`best_loss = 0.29069`） |
| 优化器 / 学习率 | Adam，`lr = 1e-3`（`ml.gsnet.train.train_gsnet`） |
| batch size | `32` |
| 随机种子 | `0` |
| 计算设备 | `cuda`（NVIDIA GeForce RTX 5080 Laptop GPU） |
| 训练时长 | `202.6 s` |

### 损失与评估指标

**损失**（`ml.gsnet.train`）：`L = w_phase · circular_MSE(pred, gt) + w_shaping · (1 − Pearson(far_pred, far_target))`，其中 `w_shaping = 40`；`circular_MSE` 在包裹相位上计算，`Pearson` 在模型 FFT 前向远场与目标远场之间计算。

**评估指标**：

- `phase_MAE`（rad）：圆形差绝对值均值，用相位居中后的相位计算。
- `phase_cosine`：`cos(angular_difference)` 的均值，越接近 1 越好。
- `far_corr`：模型自身 FFT 前向远场与目标的 Pearson 相关（模型物理下的整形质量）。
- `EE_ROI`：目标核心区内的环绕能量占比。
- `CV`：核心区强度变异系数（越小越均匀）。

> 注意：`CV` 依赖目标本身的平坦度。`gaussian` 目标天然呈高斯分布、`CV` 定义上偏高（本实验 gaussian `CV≈4.10`），因此 `train_shapes` 的汇总 `CV`（1.05）受 gaussian 拉高，不能与 held-out 的汇总 `CV`（0.25）直接横比；判断均匀度应看方形/圆形/环形等平坦目标。

## 结果

### 相位空间预测精度（训练族 vs 留出族）

| 集合 | `phase_MAE` (rad) | `phase_cosine` | `far_corr` | `EE_ROI` | 样本数 |
|---|---|---|---|---|---|
| 训练形状族（seen） | **0.2835** | **0.9185** | 0.9979 | 0.9344 | 160 |
| 留出形状族（unseen） | **0.8932** | **0.5224** | 0.9594 | 0.9154 | 160 |

- 相位空间泛化差距：留出族 `phase_MAE` 是训练族的 **3.15 倍**，`phase_cosine` 从 `0.9185` 降到 `0.5224`。
- 前向整形质量（模型自身物理下）在留出族仍高（`far_corr=0.9594`、`EE_ROI=0.9154`），说明"目标可被较好重建"不等同"相位学到了唯一解"——同一强度目标存在多个可行相位，模型对未见形状给出的是"另一个也可行但不同的相位"，这正是相位空间 cosine 偏低而远场相关仍高的原因。

### 逐形状结果

| 形状 | 划分 | `phase_MAE` | `phase_cosine` | `far_corr` | `EE_ROI` | `CV` |
|---|---|---|---|---|---|---|
| square | train | 0.1944 | 0.9697 | 0.9987 | 0.9210 | 0.0337 |
| circle | train | 0.1969 | 0.9687 | 0.9984 | 0.9207 | 0.0403 |
| ring | train | 0.1974 | 0.9679 | 0.9985 | 0.8962 | 0.0350 |
| gaussian | train | 0.5452 | 0.7677 | 0.9960 | 0.9999 | 4.0983* |
| cross | held-out | 0.7287 | 0.6517 | 0.9456 | 0.9458 | 0.2727 |
| checker | held-out | 1.0576 | 0.3931 | 0.9732 | 0.8849 | 0.2241 |

\* gaussian 的 `CV` 是目标分布固有属性（高斯本就不均匀），不代表整形失败。

方形/圆形/环形三种平坦目标在训练族上 `phase_MAE≈0.19–0.20 rad`、`cosine≈0.97`，是模型最可靠的一档；`cross`、`checker` 这类带尖锐结构/周期条纹的留出目标相位恢复最差（`cosine=0.65`、`0.39`），是泛化的主要短板。

### 图

训练形状族（前 8 个样本，逐行：目标 / GS 真值相位 / 预测相位 / 相位误差）：

![train_shapes phase grid](../../../data/debug/target_phase_model_dl_20261208/phase_grid_train_shapes.png)

留出形状族（前 8 个样本，同上布局）：

![held_out_shapes phase grid](../../../data/debug/target_phase_model_dl_20261208/phase_grid_held_out_shapes.png)

图源脚本：`scripts/ml/fig_target_phase_model_20261208.py`（相位用 `twilight` 色图、误差用 `RdBu`，与报告图规范一致的相位可视化约定）。

### 与 transfer 基线的对比（离线同前向比较，非机上证据）

**不可直接同口径比较**：transfer 基线的前向是 `FrozenDefocusForward`（在实测光路上拟合的物理前向模型），本模型的前向是纯 FFT 合成物理。两者前向不同，因此下述数字**不是**"同口径"对比，仅作量级参照，**不构成机上证据**：

| 量 | 本模型（FFT 合成前向，离线） | transfer 基线（实测远场，机上 pilot） |
|---|---|---|
| `EE_ROI` | 0.9344（seen）/ 0.9154（unseen） | 0.260–0.324（实测） |
| 核心区 `CV` | 1.05（seen，受 gaussian 拉高）/ 0.25（unseen） | 0.592–1.245（实测） |

本模型的离线数字看起来"远好于" transfer 基线，但这恰恰是因为它在一个**不含硬边受照光瞳、不含 PSF 低通**的理想 FFT 前向里自洽；实测光路的弥散与 0 级约束会把任何在 FFT 物理下训练出的相位打回原形。这正是下一节要求先标定前向、再谈上机的原因。

## 讨论（为何当前不可上机验证）

引用 `data/debug/target_phase_readiness_20261208/evidence.json` 的三环阻塞数字：

1. **数据不足**：唯一带目标的真实数据仅 8 组 pilot 采集（4 形状 × 各 1 相位），不存在"每形状多相位 + 留出形状"的真实监督对；`run8`（86 样本 / 27 相位）与 `ml.hwdataset`（1893 条）均为前向无目标数据。本报告的训练对因此只能是**合成 GS 对**。
2. **代理模型失真（结构性，非参数偏差）**：冻结前向 `FrozenDefocusForward` 对 8 组实测的窗口相关仅 `0.595–0.822`，总光强只预测到实测的 `0.334–0.347`、峰值只到 `0.018–0.061`；模型空间 `EE_ROI 0.099–0.126`（实测 `0.260–0.324`）、`CV 0.098–0.225`（实测 `0.592–1.245`）。模型把机上弥散焦斑预测成"完美"形状——这是代理本身没有硬边光瞳与 PSF 低通导致的结构性错误。本模型的纯 FFT 前向问题只会更严重。
3. **物理上限**：把实测 PSF（`FWHM 35.2×28.6 µm`）与目标掩膜作理想非相干卷积得到离线上限——`EE_ROI` 上限 square `0.694` / triangle `0.482` / circle `0.665` / star `0.451`；目标 pearson 上限 `0.922` / `0.842` / `0.918` / `0.806`。这限定了在当前目标尺度下任何相位都越不过的天花板。

补充结构性事实：本模型的相位**不含载波**，而实测光路若不加倾斜/离焦，0 级光斑会远强于整形图样（见 `libs/skills/ao-optical-path-calibration/SKILL.md` 的现场经验条）；本模型的 `64×64` 相位平铺到面板后对 R=262 px 的受照光瞳是局部采样，无法在光瞳外起调制作用。这些都不是"多训几轮"能消除的问题。

**因此**：本报告的模型是"离线可量化、当前不可上机验证"的候选，标记 **机上验证未完成**。离线 `far_corr≈0.96–0.998` 不能替代机上 `EE_ROI/CV` 对比。

## 解锁机上验证的先决条件

要满足 Goal 的完成判据（机上 `EE_ROI`、核心区 `CV` 达到或超过 transfer 基线），按当前证据，至少需要以下两项前置工作：

### (a) 前向模型重标定（受照光瞳门控 + PSF/曝光归一化）

- **设备操作**：SLM 显示平场与相位扫描探针、CCD 采集受照光瞳与远场；沿用 `scripts/slm/probe_optical_path_validity.py` 的六步探测与 `optical_path_record.json` 记录。
- **需固化的量**：受照光瞳门控 `R = 262 px @ (1050, 712.5)`（`report/shape_trials/pupil_extent_20261202/`）；把模型控制网格中心对齐到光瞳中心（修正当前 `(−49.5, +18)` px 的偏心，或改用旧 `panel_disc_radius=200`）；在代理前向中加入**硬边孔径门控**与**实测 PSF 低通**，并用实测帧做曝光归一化（`shaped/flat` 总光通量比约 `0.38–0.40`，0 级搬移量 `+0.45…+0.57`）。
- **大致数据量**：一次完整光路探测（每步 npz + `optical_path_probe.json` + `optical_path_record.json`），1 次即可确定当前几何；PSF 由平场单帧 FWHM 估计。**该步纯离线+短时上机，不依赖训练数据量。**

### (b) 采集带目标掩膜的多形状、多相位监督数据

- **设备操作**：对每个目标形状显示**多个不同相位**（至少 seed 初值 + 若干优化中间态 + final），每相位采集 CCD 远场并保存相位与目标掩膜。
- **为何需要**：当前唯一带目标的数据是 8 组（每形状 1 相位），既无法做"每形状多相位"的训练/验证，也无法划出"完全留出"的形状集；本报告只能退而用合成 GS 对。
- **大致数据量**（建议）：`≥6` 个形状 × 每形状 `≥8` 个相位 ≈ `≥48` 组采集，其中至少 `2–3` 个形状在训练中**完全不出现**作为留出集；每组含 `(raw_frames, model_phase, panel_phase, target, core)`。这样才能在真实光路上重训一个"（相位+帧+探测+目标）→ 相位"的监督模型，并按形状族划分评估泛化。

> 上述两项都需要设备操作与人工决策；本阶段按主会话方向**不展开**先决工作，仅在此登记解锁条件。

## 结论

1. 基于合成 GS 对训练的 `FourierGSNet`，在**训练形状族**上相位精度高（`phase_MAE 0.2835 rad`、`cosine 0.9185`），在**留出形状族**上相位空间泛化明显下降（`phase_MAE 0.8932 rad`、`cosine 0.5224`），量化了"目标→相位"泛化的相位空间代价。
2. 模型自身 FFT 前向的整形质量高（`far_corr 0.96–0.998`、`EE_ROI 0.92–0.93`），但这**不是**机上证据。
3. 当前模型 **不可上机验证**：数据不足、代理前向结构性失真、物理上限、以及模型无载波/光瞳门控——本报告标记 **"机上验证未完成"**。
4. 解锁上机需（a）前向模型重标定（光瞳门控 + PSF/曝光归一化）与（b）采集带目标掩膜的多形状多相位监督数据，详见上一节。

## 参考文献

1. `docs/slm/slm_mil_transfer_methodology.md` §4（报告与图片规范）、§0（术语：`EE_ROI`、核心区 `CV`、相位族划分、零级处理）。
2. `libs/skills/slm-mil-transfer/SKILL.md` 及 `references/`（历史证据与阶段报告结构）。
3. `libs/skills/ao-optical-path-calibration/SKILL.md`（六步光路探测与 `optical_path_record.json`；"未加倾斜/离焦相位时轻微过曝采集"经验条）。
4. `libs/skills/ao-diffraction-efficiency/SKILL.md`（三种分母不可互换、窗口冻结、`+1` 与零级交叠）。
5. `report/shape_trials/target_phase_readiness_20261208/target_phase_readiness_20261208.md`（数据审计、冻结前向保真度、物理上限的三环阻塞证据）。
6. `report/shape_trials/pupil_extent_20261202/pupil_extent_20261202.md`（受照光瞳 `R=262 px @ (1050, 712.5)`）。

## 复现

环境：Windows + PowerShell，虚拟环境 `.venv`（`torch 2.14.0+cu132`，CUDA 可用）。

**训练 + 评估**（写出 `evidence.json` 与检查点）：

```
.venv\Scripts\python.exe scripts/ml/train_target_phase_model_20261208.py --out data/debug/target_phase_model_dl_20261208
```

**生成报告图**：

```
.venv\Scripts\python.exe scripts/ml/fig_target_phase_model_20261208.py
```

**产物**（派生数据，与原始数据分离存放）：

- `data/debug/target_phase_model_dl_20261208/evidence.json`（全部指标与 `meta`）
- `data/debug/target_phase_model_dl_20261208/checkpoint/model.pt`（模型 `state_dict` + 配置）
- `data/debug/target_phase_model_dl_20261208/phase_grid_train_shapes.png`
- `data/debug/target_phase_model_dl_20261208/phase_grid_held_out_shapes.png`

原始数据未被修改（训练与审计只读合成与 `data/debug` 现有数据）。
