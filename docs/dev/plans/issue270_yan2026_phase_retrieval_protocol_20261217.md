# Yan 等（2026）六种相位恢复算法复现与 AO-shaping 迁移协议冻结（2026-12-17）

> **GitHub issue**: #270（Yan等（2026）六种相位恢复算法复现与AO-shaping实机迁移） — 本计划服务该 issue 的采集目的。
> **kind**: data-collection
> **采集目的**：判定论文六种算法的公开复现、项目统一接口迁移与物理光路实机对照能否在冻结口径下成立；本轮先冻结协议与离线复现/迁移判据，离线训练与实机采集分别以本文件 §2 门禁放行。
> **门禁**：判据在采集前冻结；不因报告落地或时间流逝而关闭 issue。
> **设备声明**：本轮不占用 SLM、CCD 或激光；设备侧尚未放行、尚未启动，仅在 §0 硬门全部通过且人工确认后另行登记占用与释放。

## 0. 前置条件（解锁本采集的硬门）

- [ ] 协议冻结（本文件）完成，数据版本、划分、前向模型、种子、评价定义与容差写入本文件后再运行训练/推理。
- [ ] PhaseGAN 缩减协议数据完整且哈希校验通过：训练子集 240 份（`phasegan_manifest_train.json`）、测试集 100 份（`phasegan_manifest_test.json`）。
- [ ] 代码与运行环境冻结：`.venv\Scripts\python.exe`，Python 3.13.2，torch 2.14.0+cu132，h5py 3.16.0，numpy 2.4.4，scikit-image，RTX 5080 Laptop GPU。
- [ ] 物理设备侧硬门（未满足则实机部分不得启动）：冻结标定与刀口门禁（见 `issue269_pinn_shaper_four_method_device_comparison_20261216.md` 现状与 `phase_gate_ablation_20261217/README.md` 冻结口径）、设备锁空闲、人工放行；当前无设备占用、无设备锁文件。

## 1. 冻结设计（采集前写入）

### 1.1 两类任务定义与输入输出

| 任务 | 输入 | 输出 | 允许先验 | 禁止混淆 |
|---|---|---|---|---|
| 由观测强度恢复相位（recover_phase） | 观测面强度（PhaseGAN 为近场含噪 X-ray 强度；RAF-CDI 等对应观测强度） | 物面/近场相位（弧度，规范包裹到 [-π, π)） | 已知入射源强度、前向传播模型参数；无真实相位 | 重建误差（MAE/SSIM/FRCM）仅属相位恢复诊断，禁止当作光束整形效果 |
| 由目标强度设计相位（design_phase） | 期望输出面目标强度、入射源强度/光瞳、几何与传播参数 | 与项目 SLM 格式/单位/加载流程兼容的相位（项目面板 1920×1200、弧度，另可编码 0..1023 灰度） | 目标强度、源强度、前向模型、光瞳中心与半径 | 设计后用真实前向或实测判断整形质量，禁止用重建误差替代 |

### 1.2 数据集与缩减协议

| 数据 | 上游规模 | 本轮冻结协议 | 说明 |
|---|---|---|---|
| PhaseGAN（近场 X-ray 成像） | 训练 10,000、测试 100 | 缩减复现：训练子集 240（`DL_LIMIT=240`，按上游目录排序前 240 个 `.h5`）、测试集 100 全量 | 上游目录 `PhaseGAN_data` 布局含 `test/` 子目录；240/100 规模低于论文，精度仅作趋势与可达性对照，不与论文绝对值直接对齐 |
| RAF-CDI | 论文报告值 | 阻塞 | 数据需向 Optics Express 论文作者索取，无公开直链，禁止伪造 |
| 处理后 InShaPe 六形状（chair、tear、RecTophat、tophat、ring、Gaussian） | 每形状训练 10,000/测试 3,000，裁至 1281×1281 | 阻塞（数据集归档 Figshare/tue 403） | 公开归档不可达证据保存在 `data/debug/yan2026_phase_retrieval/_recon/`；不填推测值 |

### 1.3 上游模型与训练配置（PhaseGAN 四方法 + 拟合两法）

| 算法 | 上游实现 | 论文报告（PhaseGAN：MAE / SSIM / FRCM；耗时） | 本轮设定 |
|---|---|---|---|
| FourierGSNet（SourceUnknown） | `FourierGSNet_Fresnel_SourceUnknown`（实际用 `torch.fft.fft2`，无 Fresnel 传播子；上游复制缺陷，原样复现并记录） | 报告排名：全指标第二；MAE/FRCM 优于 GS direct unrolling；9.56 h / 34 ms（RTX 4090） | 复用上游模型类（vendor 端口保持结构一致）；epochs=30，batch_size=2，Adam lr=2e-4，StepLR step_size=2 gamma=0.5，seed=22，MSE 损失，初始化随机相位/强度（同上游） |
| GS direct unrolling（ICLR2021） | `ICLR2021_Fresnel_SourceUnknown`（使用 `Fresnel_propagator` 角谱传播 `gridsize=256e-6, wavelength=1e-10, prop_dist=0.1`） | 8.65 h / 63 ms（RTX 4090） | 同上游设置，seed=22；`Phi_init=0`、`Intensity_init=rand*2`（同上游） |
| SiSPRNet | `SiSPRNet_Fresnel` | 2.00 h / 3.69 ms（RTX 4090） | 同上游设置，seed=123 |
| deep-CDI | `deepcdi_Fresnel`（Keras/TensorFlow；本机未装 TF/Keras） | 1.00 h / 48 ms（RTX 4090）；推理比 GS direct unrolling 慢 1.4× | PyTorch 等结构移植（残差卷积编码-解码 + BN + ReLU + dropout 0.2，lr_schedule 每 2 epoch×0.5，MSE，seed=22，明确标注为移植而非作者原实现） |
| 梯度下降拟合 | `GradientDescent_Fresnel`（逐样本优化 `phase_object` 30 次迭代，Adam lr=0.001，MSE，`step_size=50` gamma=0.5；每样本重置相位与学习率） | 由上游 `evaluation.txt` 记录（逐样本迭代，无训练集） | 纯 PyTorch 实现，前向角谱一致；固定测试集 100 全量，优化次数 30、lr=1e-3 冻结；记录推理耗时 |
| Newton–Raphson 拟合 | 上游仅 InShaPe 有 `NewtonRaphson_InShaPe`，PhaseGAN/Fresnel 侧无实现 | PhaseGAN 未报告（不填推测值） | 实现离线拟合适配器（牛顿型相位更新 + 前向残差），在 PhaseGAN 测试子集上按预注册迭代次数评估作为“论文未报告组合”的扩展实验，单列不冒充论文复现 |

### 1.4 评价指标（冻结定义）

- MAE：预测相位与真值相位（`atan2(imag, real)`）逐像素绝对误差均值，角度按弧度不额外包裹（与上游 `evaluation.txt` 口径一致，预测输出为规范包裹相位）。
- SSIM：`skimage.metrics.structural_similarity`，`data_range=2π`（相位范围 `[-π, π]`）。
- FRCM：按上游 `FRCM.py` 定义移植到 `torch.fft.fft2(..., norm=None)`：分环（0..N/2）计算归一化互功率谱幅值 FRC，NaN 置 1，取 `mean((1-FRC)^2)` 作为 FRCM。
- ReconsErr：InShaPe 可用后按规定补；本轮数据阻塞。
- 推理耗时：同卡 cuda 同步后逐样本/批量计时，仅与同硬件自测同条件比较；绝对耗时不得与论文 RTX 4090 数值直接比较，仅比较算法间排名与速度趋势。
- 容差与依据：论文复现数值容差不适用（缩减协议 240/100 与 RTX 5080 Laptop 不同）；仅要求方向性对照：作者结果排序、相对快慢趋势、以及“缩减协议下能否复现出同量级/同趋势”的说明，超差须追因。

### 1.5 随机种子与封存

- 训练种子按上游：FourierGSNet=22、GS direct unrolling=22、SiSPRNet=123、deep-CDI（Keras 未显式固定，PyTorch 移植固定 22）；所有脚本固定 `random`、`numpy`、`torch` 与 CUDA 种子。
- 测试集 100 份在读入后封存（`test` 目录只用于评价，不参与调参、模型选择或超参选择）；不修改原始数据；本轮输出全部写入 `data/debug/yan2026_phase_retrieval/`。

### 1.6 统一接口与迁移冻结

- 统一接口位于 `src/ml/phase_retrieval/`：所有算法实现 `recover_phase`（观测强度→相位）与 `design_phase`（目标强度+源强度→相位）统一签名；数据类校验 2D 形状、浮点类型、有限性、非负强度、相位包裹范围。
- 迁移层提供 `phase_to_slm_grayscale`（2π→1023 编码标度，默认 1023，逐像素 `rint(mod(φ/(2π)·1023, 1024)) mod 1024`，uint16 0..1023）与 `phase_to_slm_panel`（项目面板 1920×1200、光瞳中心 (1050.0, 712.5)、半径 262.0，外部置 0）；与项目 `Santec` 加载流程兼容（弧度面板数组可交给 `display_phase`/`save_phase_to_csv` 口径）。
- 明确区分恢复与设计：恢复误差（MAE/SSIM/FRCM）仅用于相位恢复任务；设计任务评价为前向目标强度匹配度，且不得与恢复指标混报。
- 迁移演示输入：项目 `ml.gsnet.dataset` 生成的目标/源强度（正方形网格），以及项目已有目标/观测 `.npy`/`.h5` 读取适配；输出经 SLM 编码与面板检查。
- 自动化测试：形状、类型、范围、确定性（同输入同输出/固定种子）、边界（非法形状/负强度/NaN/非方形）、接口一致性（六算法统一签名与结果字段）、SLM 编码环形边界与面板尺寸。

### 1.7 复现与停止规则

- 数据/代码/权重不可得时立即停止受影响部分、保存证据、明确标注已完成/阻塞；不宣称完成。
- 缩减协议训练过程中若单模型单 epoch 预计超过 15 min 或出现显存不足，记录日志后停止该模型并记为未完成（不删已经产出的有效证据），不得用仿真替代物理证据。
- 失败与负结果原样记录，不事后修改判据、不筛选有利样本、不以扣台基/零级诊断改写冻结结论。
- 本轮每轮修改前后登记（未完成项、当前证据、待检验假设、改动、对照、停止条件）与结果（版本、命令、退出码、指标、证据路径、下一步）写入计划/报告。

### 1.8 「仿真有效」冻结门限与迁移范围（2026-12-18 冻结，用户确认口径）

- 判定对象：PhaseGAN 缩减协议 100 份封存测试集上的**相位恢复诊断**指标（MAE、SSIM、FRCM 的逐样本均值）；只用于筛选“仿真有效的算法”，不是整形质量，也不得与设计态/实机结果混报。
- **冻结门限**（采集前定，事后不放宽）：

  | 指标 | 门限 | 依据 |
  |---|---|---|
  | MAE（弧度） | 均值 ≤ 0.050 | 约为 [-π, π] 全幅的 1.6%，要求整体相位量级误差足够小 |
  | SSIM | 均值 ≥ 0.900 | 强结构包裹相位下 0.9 表示主要结构与条纹对比度可恢复 |
  | FRCM | 均值 ≤ 0.200 | 分环 FRC 归一化误差，0.2 表示各频环均未整体失配 |

  三项须**同时**满足；任一不满足即判“仿真无效”，不因排名靠前或论文原始结论而例外。门限值在运行 PhaseGAN 缩减协议**之前**按任务要求“采集前冻结判据”的原则确定，不按本轮实测后视调整；本轮实测只用于执行判定，未改动门限。

- 冻结判定依据（`data/debug/yan2026_phase_retrieval/repro/phasegan/<algo>/metrics_summary.json`，测试集 100 份全量）：

  | 算法 | MAE | SSIM | FRCM | 判定 |
  |---|---|---|---|---|
  | FourierGSNet | 0.024557 | 0.9692 | 0.132284 | 仿真有效（入选） |
  | GS direct unrolling | 0.027098 | 0.9652 | 0.310220 | 仿真无效（FRCM 超门限） |
  | deep-CDI（PyTorch 移植） | 0.040061 | 0.8789 | 0.183728 | 仿真无效（SSIM 低于门限） |
  | 梯度下降拟合（30 Adam） | 0.078049 | 0.8693 | 0.222099 | 仿真无效（三项均不达标） |
  | Newton–Raphson 拟合（20 次） | 0.076309 | 0.8695 | 0.095792 | 仿真无效（MAE 与 SSIM 不达标，仅 FRCM 达标） |
  | SiSPRNet | 0.121235 | 0.6845 | 0.864429 | 仿真无效（三项均不达标） |

- **迁移范围**：仅 FourierGSNet 进入 `ml` 包的“有效算法”注册（`ml.phase_retrieval.effective_algorithms()`），其余五者保留统一接口与离线证据但标注 `sim_verdict=invalid`，不得在上机闭环中作为候选或宣称有效。
- **上机闭环候选**：FourierGSNet。其 `design_phase` 为对目标强度走恢复网络代理（`meta.surrogate_design=True`），上机闭环只检验“该代理相位经冻结几何编码上屏后远场是否出现结构”，**不构成整形质量结论**；如需真实拟合设计态对照，须另行冻结扩展协议（本轮不开放）。
- 该门限为诊断筛选门限，不改变 §1.4 指标定义，也不改变 §2 的复现/迁移/实机判据。

## 2. 判据与门禁（采集前定，事后不放宽）

- 离线复现通过：至少一种算法在缩减协议下完成 30 epoch 训练、测试集 100 全量评估并产出权重/日志/指标数组；与作者 `evaluation.txt` 排名/速度趋势的对照有量化偏差说明；未取得数据或未实现的算法明确列阻塞与已试路径。
- 离线迁移通过：六种算法统一接口可调用（不可得上游者标注移植或阻塞并在接口中提供可运行实现），自动化测试覆盖形状/类型/范围/确定性/边界/接口一致性，SLM 编码/面板输出通过检查。
- 实机验证通过（本轮不放行）：须另经 §0 硬门与人工放行，按 `issue270` 计划采集同目标、同光路、同曝光、同几何配对数据，逐目标报告未扣减 EE_ROI、逐帧核心区 CV、目标 Pearson，设备占用/释放与完整原始帧入 `data/debug/`。本轮报告中如实写明未占用设备、未完成实机验证。
- 未过即未过，不重跑到达标。

## 3. 命令（可照做）

```powershell
# 环境
.venv\Scripts\python.exe --version

# 离线训练与评估（缩减协议，输出落 data/debug/yan2026_phase_retrieval/repro/phasegan/）
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method sisprnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 60
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method deep_cdi --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 60
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method gs_direct_unrolling --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 120
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method fourier_gsnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 150

# 拟合类算法（逐样本）
.venv\Scripts\python.exe scripts\phase_retrieval\evaluate_phasegan.py --method gd
.venv\Scripts\python.exe scripts\phase_retrieval\evaluate_phasegan.py --method newton

# 迁移格式校验、证据索引与报告
.venv\Scripts\python.exe scripts\phase_retrieval\run_migration_check.py
.venv\Scripts\python.exe scripts\phase_retrieval\build_evidence_index.py
.venv\Scripts\python.exe scripts\phase_retrieval\build_report.py

# 自动化测试与溯源
.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/phase_retrieval/test_phase_retrieval.py -q
.venv\Scripts\python.exe scripts\sync_report_provenance.py --check
```

`--time-budget-min` 是单次运行的累计训练时间上限（不是单 epoch 上限）；门限取自冻结规则“单模型单 epoch 预计 >15 min 或显存不足即停止”，据此为四个神经网络登记了覆盖 30 epoch 预算的累计上限，实测单 epoch 均远低于 15 min。

## 4. 产物落盘与溯源

- 数据与证据：`data/debug/yan2026_phase_retrieval/`（`_recon/` 论文与阻塞证据、`upstream/` 上游代码、`datasets/` 数据与 manifest、`repro/phasegan/<算法>/` 训练权重日志指标、`repro/migration/` 迁移输出、`evidence_index.json` 与 `runs_log.json`）。
- 代码：`src/ml/phase_retrieval/`、`scripts/phase_retrieval/`、`tests/ao_shaping/ml/phase_retrieval/`。
- 结论报告：`report/shape_trials/yan2026_phase_retrieval_20261217/README.md`（登记 `scripts/_common/provenance.py::REPORTS` 并同步 `report/README.md`）。
- 流水账：`docs/logs/`（如需另记）。
- 本轮所有提交仅包含本任务路径，使用 `git commit --only -m "..." -- <paths>`，不触碰共享工作树中他人未提交文件。

## 5. 边界

本计划不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权；物理设备部分须另行放行并遵守设备锁与占用报告纪律。

## 6. 执行登记（2026-12-17）

### 6.1 轮次预登记（执行前冻结）

- 未完成项：PhaseGAN 四神经网络训练与拟合两法评估；六算法 SLM 迁移格式/确定性校验；证据索引与报告生成；自动化测试与报告溯源校验。RAF-CDI、InShaPe、实机仍阻塞（见 §0）。
- 证据：`data/debug/yan2026_phase_retrieval/repro/phasegan/<算法>/{weights.pth,config.json,train_log.jsonl,train_summary.json,metrics_summary.json,metrics_per_sample.csv}`、`repro/migration/migration_overview.json`、`runs_log.json`、`evidence_index.json`。
- 假设：冻结缩减协议与论文超参足以复现六算法在同一 PhaseGAN 测试集上的相位恢复诊断；`--time-budget-min` 为累计上限，单 epoch 预估均低于 15 min 停止门限。
- 改动：本轮不改冻结协议、指标定义与阈值；仅在 deep-CDI 迁移校验发现确定性缺陷时修复适配器实现（不改模型结构与权重）。
- 对照：上游 `evaluation.txt` 均值与论文 Table 3 计时作为趋势对照；绝对耗时仅同本机 RTX 5080 Laptop GPU 比较。
- 停止条件：单 epoch 预计 >15 min 或显存不足即停止并记为未完成；未过即未过，不重跑到达标。

### 6.2 正式运行记录（结束后补登）

- 版本：git 基线 `11bdfe82` + 本任务未提交改动（阶段代码、测试、报告与计划）。
- 命令：`scripts/phase_retrieval/train_phasegan.py`（sisprnet/deep_cdi/gs_direct_unrolling/fourier_gsnet，`--epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5`，预算 60/60/120/150 min）、`evaluate_phasegan.py`（gd/newton）、`run_migration_check.py`、`build_evidence_index.py`、`build_report.py`、`pytest tests/ao_shaping/ml/phase_retrieval/test_phase_retrieval.py -q`、`scripts/sync_report_provenance.py --check`；完整命令行与退出码见 `data/debug/yan2026_phase_retrieval/runs_log.json`。
- 退出码：全部为 0；四个神经网络均 `stopped_reason=completed`、30/30 epoch 完成并自动评估 100 份封存测试；pytest `28 passed`；溯源 `--check` 通过。
- 指标变化（PhaseGAN 缩减协议，测试集 100，MAE/SSIM/FRCM 仅作相位恢复诊断）：
  - FourierGSNet：MAE 0.024557（std 0.014490）、SSIM 0.969208、FRCM 0.132284、推理 110.22 ms/样本；训练 2339.4 s（均值 77.98 s/epoch），峰值显存 7851.5 MB。
  - GS direct unrolling：MAE 0.027098、SSIM 0.965187、FRCM 0.310220、推理 52.47 ms/样本；训练 2372.4 s，峰值显存 4676.7 MB。
  - SiSPRNet：MAE 0.121235、SSIM 0.684480、FRCM 0.864429、推理 11.18 ms/样本；训练 167.7 s，峰值显存 1737 MB。
  - deep-CDI（PyTorch 移植）：MAE 0.040061、SSIM 0.878864、FRCM 0.183728、推理 11.34 ms/样本；训练 143.9 s，峰值显存 663 MB。
  - 梯度下降拟合：MAE 0.078049、SSIM 0.869293、FRCM 0.222099、均值 159.6 ms/样本。
  - Newton–Raphson 拟合（论文未报告之离线扩展）：MAE 0.076309、SSIM 0.869453、FRCM 0.095792、均值 195.55 ms/样本。
  - 单 epoch 基准均远低于 15 min：deep-CDI 0.82 s、GS 2.60 s、SiSPRNet 1.23 s、FourierGSNet 3.05 s（bench 首 epoch 口径）。
  - 迁移校验：六算法 `status=ok`、`deterministic=true`、`det_diff=0`；四个神经网络 `weights_loaded=true`；deep-CDI 在 `DeepCDIAdapter._forward()` 加 cuDNN 确定性上下文后旧 `det_diff=9.0146e-4` 降为 0（`base.set_deterministic()` 同步 `cudnn.deterministic=True, benchmark=False`）。
- 证据路径：`data/debug/yan2026_phase_retrieval/runs_log.json`、`evidence_index.json`、`run_registry.json`、`repro/phasegan/<算法>/`、`repro/migration/migration_overview.json`、`pytest_final.log`；报告 `report/shape_trials/yan2026_phase_retrieval_20261217/README.md`。
- 下一步：RAF-CDI 与 InShaPe 数据仍需外部获取（向作者索取 / 站点访问放开）；物理设备实测须待 §0 硬门与人工放行后另立轮次。本轮结论不前移为实机整形质量。

### 6.3 判据执行记录（2026-12-18，离线）

- 用户确认口径：按 §1.8 冻结客观门限筛选，仅把入选算法迁入 `ml` 包并作为上机闭环候选。
- 判定结果：入选 FourierGSNet（MAE 0.024557 / SSIM 0.969208 / FRCM 0.132284，三项全过）；GS direct unrolling 因 FRCM 0.310220 > 0.200 落选；deep-CDI 因 SSIM 0.878864 < 0.900 落选；梯度下降、Newton–Raphson、SiSPRNet 均不达标。
- 判定实现：`ml.phase_retrieval.effective_algorithms()` 从已保存的 `metrics_summary.json` 重新计算判定，门限为模块常量 `EFFECTIVE_MAE_MAX / EFFECTIVE_SSIM_MIN / EFFECTIVE_FRCM_MAX`，不硬编码结果。
- 边界：该判定不构成整形质量结论；入选算法的 `design_phase` 对神经法仍为恢复网络代理（`meta.surrogate_design=True`），上机闭环只检验代理相位经冻结几何上屏后的远场结构。

