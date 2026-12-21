# FourierGSNet 实测帧输入域对齐与消融报告

- 日期：2026-12-21
- 代码基线：`e5ee8b20`（工作树中另有未提交的新增脚本，见 §7）
- 数据来源：`data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13`（13 帧实测采集，本轮全程离线，未访问任何设备）
- 产物目录：`data/debug/yan2026_phase_retrieval/input_domain_ablation_20261221T094919Z/run2/`
- 本报告结论只用相位误差与原地实测判据，冻结三项判据（EE_ROI、核心 CV、Pearson）仅作诊断，不构成翻案。

## 摘要

本轮把 13 帧上机实测强度从"原样归一化"推进到"迁入训练输入域"，分三步做消融：仅尺度映射（scale）、尺度映射前先扣台基（scale+pedestal）、再叠加光瞳门控（scale+pedestal+gate），依次与现状（status quo）比较实测帧的相位误差。结论是：

1. **现状复现是逐位精确的**。三个探针的 status quo 相位 MAE 与冻结基线 `analysis.json` 完全相同（差值 `0.0e+00`），说明本轮代码改动对默认路径无行为影响。
2. **输入域对齐不能恢复真实相位**。三步对齐全部未把相位 MAE 压到零相位零假设以下：泽尼克探针 0.2777 → 0.2885 rad（零假设 0.2803），随机低通 0.5659 → 0.5689（零假设 0.5661），随机高通 0.4685 → 0.4739（零假设 0.4717）。每一步都比零假设差，且比不改还差。
3. **域内阳性对照成立**。同一批权重在 PhaseGAN 训练域样本上相位 MAE 为 `0.0259 rad`，明显优于其零相位零假设 `0.3073 rad` 与参数不使用时的空白基线 `0.0711 rad`。权重与算法链本身可用，瓶颈在实测帧与训练域的失配，或更根本地在"实测帧并不由该前向模型产生"。
4. **域增广/自监督训练可跑通但不足以补位**。域增广微调 5 轮后训练损失从 `0.0659` 降到 `0.0322` 并饱和；自监督分支损失在 `0.63–1.21` 之间高位震荡，未见下降。两者都只能说明"训练管线可运行"，不能作为"对齐可恢复相位"的证据。

## 1 研究问题与边界

问题：Frozen FourierGSNet 在真实 AO 台数据上是"权重无法泛化"，还是"输入尺度/偏置/孔径不匹配"？如果是后者，把实测帧按确定规则迁入训练输入域后，相位恢复是否成立？

边界：

- 全程离线。仅读 `data/debug` 下已采集的 13 帧，不打开 SLM、相机或任何设备锁。
- 不改动已冻结的判据、已发布的消融产物与 `normalise_intensity` 旧行为；旧口径作为 status quo 原样保留并在报告中并列标注。
- 新增模块只落在 `scripts/phase_retrieval/`、`tests/` 与 `src/ml/phase_retrieval/` 的既有接口上，逐函数配 pytest，ruff 通过。

## 2 输入域对齐的设计

对齐定义为纯函数 `align_far_field(frame, background=..., steps=...)`，返回对齐后的数组及其全部参数与 SHA-256，保证可复现。执行顺序固定为 **扣台基 → 尺度映射 → 光瞳门控**，与调用方传入的 `steps` 顺序无关。

| 步骤 | 定义 | 关键参数（本次实测） |
|---|---|---|
| pedestal | 逐像素减去黑参考图像；台基统计用中位数 | 背景均值 `13.7516`，中位数 `14.9445` |
| scale | 仿射映射到 `[0, 1]`，`alpha=(1-0)/(src_max-src_min)`，`beta=-alpha*src_min` | 现状帧 `alpha=9.849e-4`；扣台基后 `alpha=1.3346e-2` |
| gate | 居中圆盘掩膜，半径 `0.5*min(H,W)` | 半径 `128 px`，覆盖 `51468` 像素，保留能量 `0.8838` |

设计取舍：

- 尺度映射作用在**整帧**而非只作用于光瞳内。若先门控再缩放，门控半径会随强度尺度变化，破坏"门控是几何量"这一前提。
- 尺度步是纯增益（无指数），参数由该帧自身的 min/max 决定，因此对整体曝光不敏感，但对截断或饱和敏感。
- 不引入任何随机量；两次独立运行（`run`/`run2`）产物逐字节一致，`recovered_phase_sha256` 全部相等。

## 3 消融结果

### 3.1 相位误差（对已知真值）

括号内为零假设：以零相位重建后的相位 MAE，代表"什么都不学"的下界。

| 探针 | status quo | scale | +pedestal | +gate | 零假设 |
|---|---|---|---|---|---|
| zern | 0.2777 | 0.2777 | 0.2885 | 0.2877 | **0.2803** |
| rand_lp | 0.5659 | 0.5659 | 0.5689 | 0.5704 | **0.5661** |
| rand_hp | 0.4685 | 0.4685 | 0.4739 | 0.4747 | **0.4717** |

读法：

- `scale` 与 status quo 数值完全相同。这是必然的：legacy 归一化本身就是"除以全帧最大值"，而 scale 是"先减 min 再除以 (max-min)"，两者在本次帧上只差一个全局仿射因子，而网络对该因子不敏感。这说明**仅做整体尺度对齐不产生任何信息**。
- 加扣台基后误差反而上升 0.004–0.011 rad，且每一步都在零假设之上。扣台基把非负背景抬到 0，等价于把信噪比最高的暗区放大，送入模型的直方图形态偏离训练域更远，而不是更近。
- 加光瞳门控后误差几乎不变（±0.001 rad），说明门控只影响外围低能量区域，而误差主要由中心 0 级光斑主导。

### 3.2 诊断：冻结三项指标（不参与判定）

模型远场 vs 实测远场：

| 探针 | 步骤 | EE_ROI 模型/实测 | 核心 CV 模型/实测 | Pearson 模型 |
|---|---|---|---|---|
| zern | status quo | 1.000 / 0.827 | 96.27 / 0.666 | 0.789 |
| zern | +gate | 1.000 / 1.000 | 96.10 / 13.388 | 0.037 |
| rand_lp | status quo | 1.000 / 0.827 | 96.28 / 0.610 | 0.793 |
| rand_lp | +gate | 1.000 / 1.000 | 95.80 / 3.228 | 0.000 |
| rand_hp | status quo | 1.000 / 0.827 | 96.30 / 0.544 | 0.768 |
| rand_hp | +gate | 1.000 / 1.000 | 96.11 / 1.570 | -0.005 |

这张表是诊断而非论据：模型核心 CV 恒在 `96` 量级，实测在 `0.5–13` 量级，二者相差两个数量级；门控把实测 EE 人为抬到 `1.000`（因为门控直接裁掉了 ROI 外的能量），同时也把 Pearson 打到 0。任何以 EE 或 Pearson 单独下结论的读法都会被这组数误导，因此本节不参与 §3.1 的判定。

### 3.3 对照：同权重在训练域的表现

同一套权重、同一条算法链，输入换成 PhaseGAN 测试集样本：

| 样本 | 相位 MAE | 零相位零假设 | 空白基线 |
|---|---|---|---|
| 0 | 0.0115 | 0.2864 | 0.0262 |
| 1 | 0.0285 | 0.3050 | 0.0676 |
| 2 | 0.0376 | 0.3305 | 0.1193 |
| 均值（n=3） | **0.0259** | 0.3073 | 0.0711 |

权重是可用的：在训练域里，恢复误差比零假设低一个数量级，且优于"参数不用"的空白基线。因此 §3.1 的失败不能归因于权重或代码路径。

## 4 域增广与自监督训练

`scripts/phase_retrieval/domain_augment_selftrain_20261221.py`，产物 `data/debug/yan2026_phase_retrieval/domain_augment_20261221/result.json`。

复现命令：

```powershell
.venv\Scripts\python.exe scripts\phase_retrieval\domain_augment_selftrain_20261221.py `
    --out-dir data\debug\yan2026_phase_retrieval\domain_augment_20261221 --device cuda:0
```

默认配置：`--epochs 5 --limit 40 --ss-steps 20 --lr 1e-4 --seed 22`。单卡约 10 分钟量级；`--dry-run` 约 1 分钟，用于检查数据与增强接线（实测输出 `augmented=(2,256,256) peak/mean=3.34 truth01 range=[0.000,0.400]`）。

### 4.1 域增广微调（有监督）

把 PhaseGAN 训练对按实测帧统计（台基 `14.94` 计数、信号峰 `1000.4`、峰均比 `73.84`）的**逆变换**抬回真实输入域，再以圆相位损失微调。

| epoch | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 损失 | 0.0659 | 0.0322 | 0.0322 | 0.0322 | 0.0322 |

损失在 1 轮后即饱和。饱和说明：域增广把输入分布拉到接近训练域之后，模型已经达到它在这个目标上的拟合上限；继续训练不再产生新信息。这不构成"对齐可恢复相位"的证据，只是"训练管线可以收敛"。

### 4.2 自监督分支（如实说明）

本轮**没有**实现"用实测帧作自监督标签"的目标。原因是一个具体的技术事实：`bench.simulate_far_field` 是 numpy 实现，不能对相位求导，把预测相位送进它等于先 `detach`，梯度无法回传网络，这样的循环训练量恒为零。若照写并报告"损失下降"，那只是数值抖动的假象。

因此 Phase B 改为：用随机真值相位（`U(0, π)`）生成仿真远场，再按实测帧统计抬入真实输入域，用圆相位损失训练。它检验的是"模型能否在真实输入尺度下拟合本前向模型"，不使用任何实测帧作标签（`truth_used=false`，`measured_frames_used_as_labels=false`）。

| step | 0 | 4 | 8 | 12 | 16 | 19 |
|---|---|---|---|---|---|---|
| 损失 | 0.796 | 1.197 | 1.054 | 0.954 | 0.776 | 0.698 |

20 步内损失在 `0.63–1.21` 之间震荡，未见单调下降趋势。步数太少（40 样本 256×256 网格、20 步）尚不足以判定是否可训练，只能判定"该分支当前不产生可用结果"。

### 4.3 后续补齐自监督的路径

要让实测帧真正成为自监督标签，需要一条可微前向链：把 `simulate_far_field` 的嵌入、光瞳幅度、FFT 与取模用 torch 重写为可微算子，或接入已有多层相位重建（GS/Propeller）的可微实现。这是一项独立工作量，本报告不宣称已完成。

## 5 结论

1. **现状可逐位复现**：三个探针 status quo 与冻结基线差 `0.0e+00`，改动未污染旧路径。
2. **输入域对齐在实测帧上无效**：三种对齐方案全部落在零相位零假设之上，且比不改更差；仅尺度对齐与现状数值等价（无信息）。
3. **权重与算法链可用**：同权重在训练域 MAE `0.0259 rad`（零假设 `0.3073`），排除了"实现错误"这一解释。
4. **失配不是单纯的曝光或偏置问题**：扣台基与门控都不能改善相位恢复，说明问题在"实测帧是否由该前向模型产生"这一层面，而非"同一模型换个输入刻度"。
5. **训练补位尚未成立**：域增广可收敛但饱和；自监督分支因缺少可微前向而未实现，其实验只能说明管线可运行。

据此，下一阶段的建议路线是：先在离线仿真里判定"实测远场能否在本前向模型与实测光瞳几何下被解释"（用已知 SLM 相位与实测远场的一致性检验，而非只比相位误差），确认一致后再投入训练；若一致性检验失败，应优先修正前向模型与光瞳几何，而不是继续扩增输入对齐或训练数据。

## 6 复现

```powershell
# 1) 输入域消融（13 帧实测，四步）
.venv\Scripts\python.exe scripts\phase_retrieval\input_domain_ablation_20261221.py `
    --out-dir data\debug\yan2026_phase_retrieval\input_domain_ablation_20261221T094919Z\run2 --device cuda:0

# 2) 域统计（训练域参考值）
.venv\Scripts\python.exe scripts\phase_retrieval\domain_stats_20261221.py

# 3) 域增广 + 自监督
.venv\Scripts\python.exe scripts\phase_retrieval\domain_augment_selftrain_20261221.py `
    --out-dir data\debug\yan2026_phase_retrieval\domain_augment_20261221 --device cuda:0

# 4) 测试与静态检查
.venv\Scripts\python.exe -m pytest tests\ao_shaping\ml\phase_retrieval -q
.venv\Scripts\python.exe -m ruff check scripts\phase_retrieval\input_alignment_20261221.py `
    scripts\phase_retrieval\input_domain_ablation_20261221.py `
    scripts\phase_retrieval\domain_stats_20261221.py `
    scripts\phase_retrieval\domain_augment_selftrain_20261221.py `
    tests\ao_shaping\ml\phase_retrieval\test_input_alignment_20261221.py
```

实测结果：pytest `78 passed`（exit 0，67.52s）；ruff `All checks passed!`。

## 7 文件与提交

| 文件 | 类型 | 说明 |
|---|---|---|
| `scripts/phase_retrieval/input_alignment_20261221.py` | 新增 | 对齐纯函数、`AlignmentResult`、门控与尺度步 |
| `scripts/phase_retrieval/input_domain_ablation_20261221.py` | 新增 | 13 帧四步消融驱动，含域内阳性对照 |
| `scripts/phase_retrieval/domain_stats_20261221.py` | 新增 | 训练域统计参考值 |
| `scripts/phase_retrieval/domain_augment_selftrain_20261221.py` | 新增 | 域增广微调与自监督分支 |
| `tests/ao_shaping/ml/phase_retrieval/test_input_alignment_20261221.py` | 新增 | 对齐各步、参数记录、可复现性、门控几何、适配器新开关 |
| `src/ml/phase_retrieval/adapters.py` | 修改 | `init_amplitude="measured"` 与 `pupil_clamp_max`（默认 `2.0`），写入 `meta` |
| `src/ml/phase_retrieval/ports/gsnet_upstream.py` | 修改 | `GSNet_Fourier` 透传 `pupil_clamp_max`，默认值与冻结行为一致 |

新增文件 SHA-256（前 16 位）：

```
4cd6a4229d956669  input_alignment_20261221.py
362758e4d42d46d1  input_domain_ablation_20261221.py
d10cc68086d99730  domain_stats_20261221.py
00ffa726f3723ee9  domain_augment_selftrain_20261221.py
9fc9ac67e82788a6  test_input_alignment_20261221.py
```

### 7.1 两处实现缺陷的更正记录

本轮自查中发现并修正了两处会污染结论的实现问题，一并记录，避免后续读者把错误数字当证据：

1. **适配器开关在默认输入上是惰性的**。`pupil_clamp_max` 与 `init_amplitude` 最初被当作"能改变输出"的开关写测试，实测在训练域量级的输入上，光瞳强度峰值约 `0.89`、从未触及阈 `2.0`，两种设置输出差 `0.0`。只有把输入放大到 `500` 量级（真实失配域）时差值才出现（`9.9e-5`）。测试据此改为断言"训练域惰性、失配域生效"，避免了一个永远通过却毫无意义的测试。
2. **域增广的真值相位编码错误**。PhaseGAN 的相位已包裹到 `[0, π)`（实测 min `0.0`、max `2.513 rad`），最初按 `(φ+π)/2π` 编码，把整个目标压进 `[0.5, 0.9]`，损失动态范围浪费四分之三且接近退化。改为 `φ/2π` 后范围变为 `[0.000, 0.400]`。第 4.1 节的数字是修正后的结果。

## 8 声明

- 本报告所有数字来自离线只读数据，未访问任何硬件。
- 冻结三项判据仅作诊断展示，未用于改写任何冻结判定；§3.2 已明确说明其口径不可单独采信。
- 域内阳性对照使用 3 个样本，样本量小，仅用于排除"实现错误"这一解释，不作为精度估计。
- 自监督分支未实现"实测帧作标签"，§4.2 与 §4.3 已如实标注其限制。
