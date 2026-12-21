# Yan等（2026）六种相位恢复算法复现与AO-shaping迁移研究报告

<!-- provenance:start -->
> **生成脚本**: [`scripts/phase_retrieval/build_report.py`](../../../scripts/phase_retrieval/build_report.py)
> **复现命令**: `.venv\Scripts\python.exe scripts\phase_retrieval\build_report.py`
> **数据/关联脚本**: [`scripts/phase_retrieval/build_evidence_index.py`](../../../scripts/phase_retrieval/build_evidence_index.py)
> **数据/关联脚本**: [`scripts/phase_retrieval/train_phasegan.py`](../../../scripts/phase_retrieval/train_phasegan.py)
> **数据/关联脚本**: [`scripts/phase_retrieval/evaluate_phasegan.py`](../../../scripts/phase_retrieval/evaluate_phasegan.py)
> **数据/关联脚本**: [`scripts/phase_retrieval/run_migration_check.py`](../../../scripts/phase_retrieval/run_migration_check.py)
> **运行环境**: 离线复现+单次上机；上机段占用SLM/CCD/激光跑一次FourierGSNet recover_phase已知相位验证（2026-12-20），原始帧与释放证据在data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z/；其余仍为只读产物
> **说明**: Yan等（2026）六种相位恢复/设计算法复现与SLM迁移报告；证据索引与运行登记由build_evidence_index.py生成，PhaseGAN缩减协议为训练240/测试100；RAF-CDI与InShaPe数据不可获得、未实机验证，均如实标注未完成。2026-12-20按冻结补充协议单次上机验证recover_phase：A-B-B-A采集脚本文件名碰撞致7帧原始字节被覆盖、完整20帧哈希门禁失败；13帧真实留存派生分析显示measured与simulated control几乎一致且三探头均不优于零相位零假设，机上不支持FourierGSNet。
<!-- provenance:end -->

> 本报告由`scripts/phase_retrieval/build_report.py`从已保存产物自动生成；数值与哈希以`data/debug/yan2026_phase_retrieval/`为准。
> 计划与协议：`../../../../../../../../beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md`；证据索引：`data/debug/yan2026_phase_retrieval/evidence_index.json`。
> **页面**: <http://127.0.0.1:3425/a/ih5qmj7hgind5fslohiubezsju/>

## 摘要

围绕Yan等（2026）论文《Efficient Gerchberg–Saxton algorithm deep unrolling for phase retrieval with a complex forward path》给出的六种相位反演/光束整形算法，本任务在AO-shaping仓库建立了统一离线复现、评价与SLM迁移接口，并在冻结的缩减协议下完成PhaseGAN数据集的复现对照。PhaseGAN缩减协议为240份训练样本与100份全量封存测试样本；本轮完成6/6种算法的测试评估：FourierGSNet、GS direct unrolling、SiSPRNet、deep-CDI、梯度下降拟合、Newton–Raphson拟合。

论文另外两类数据集受阻：RAF-CDI数据须向Optics Express论文作者索取且无公开下载；处理后InShaPe六形状数据托管站点（Figshare与埃因霍温理工站点）返回403。两类数据均未伪造，报告如实记为未完成。

物理设备部分未放行：本轮未占用SLM、CCD或激光，未执行任何实机采集，因此不宣称任何实机验证或整形质量结论。本报告明确区分三层结论：论文复现对齐（PhaseGAN六算法对照已完成；RAF-CDI与InShaPe两数据集阻塞）、项目迁移可用（离线格式与接口已验证）、实机验证有据（未完成、阻塞中）。

## 1. 任务、协议与冻结口径

### 1.1 两类任务的输入输出与指标边界

| 任务 | 输入 | 输出 | 允许先验 | 指标含义 |
|---|---|---|---|---|
| 由观测强度恢复相位（recover_phase） | 观测面强度（PhaseGAN为近场含噪X-ray强度） | 物面/近场相位（弧度，规范包裹到[-π, π)） | 入射源强度、前向传播参数；无真实相位 | MAE/SSIM/FRCM只用相位重建诊断，不是光束整形效果 |
| 由目标强度设计相位（design_phase） | 目标强度、源强度/光瞳、几何与传播参数 | 与SLM面板格式、单位、加载流程兼容的相位 | 目标强度、源强度、前向模型、光瞳几何 | 需用真实前向或实测判断整形质量；禁止用重建误差替代 |

### 1.2 数据集与缩减协议

| 数据 | 论文规模 | 本轮实际执行 | 状态 |
|---|---|---|---|
| PhaseGAN近场X-ray | 训练10000、测试100 | 训练前240份、测试100份全量 | 已完成复现（见第2节） |
| RAF-CDI | 论文报告值 | 无公开数据；需向文章作者索取 | 阻塞（未伪造，禁止填推测值） |
| 处理后InShaPe六形状 | 每形状训练10000、测试3000 | 托管归档Figshare与埃因霍温理工站点403 | 阻塞（未伪造，禁止填推测值） |

测试集100份从进入评估起封存，仅用于最终评价；所有模型只用训练集更新参数，测试集不参与模型选择或调参。上游`test`清单中前3个条目带有早期下载阶段的`skip`标记，但3个文件实际可读且其SHA-256与训练集无重叠；按冻结协议100份全部纳入评估，该事实记录在评估元数据与证据索引中，未静默丢弃。

### 1.3 运行环境与硬件

- Python 3.13.2（虚拟环境`.venv\Scripts\python.exe`），PyTorch 2.14.0+cu132，CUDA 13.2，NumPy 2.4.4，h5py 3.16.0，scikit-image。
- GPU：NVIDIA GeForce RTX 5080 Laptop GPU。论文使用RTX 4090；不同硬件绝对耗时只在同机内比较，不直接相减。
- 绝对耗时规则：仅同卡、同条件测量；训练与推理计时不与其他GPU任务并行。论文表3数值只用于排序与快慢趋势对照。

### 1.4 评价指标定义

- MAE：预测相位与真值相位`atan2(imag, real)`逐像素绝对误差均值（弧度）。SSIM：`skimage.metrics.structural_similarity`，`data_range=2π`。FRCM：按上游`FRCM.py`移植的二维复数FFT环带傅里叶环相关均值，NaN环置1。以上均只度量相位重建诊断，不代表光束整形质量。
- 推理耗时：逐样本`cuda`同步计时，记录均值、中位数与首样本（含CUDA上下文初始化开销，报告时并列中位数以便比较）。

## 2. 论文复现结果（PhaseGAN）

### 2.1 总表

| 算法 | MAE均值±标准差 | SSIM均值±标准差 | FRCM均值±标准差 | 本机推理中位数（均值）ms | 上游evaluation.txt均值（MAE/SSIM/FRCM） | 论文表3推理耗时 |
|---|---|---|---|---|---|---|
| FourierGSNet | 0.024557±0.014490 | 0.9692±0.0179 | 0.132284±0.052219 | 108.70（均值110.22） | 0.008382 / 0.9761 / 0.007171 | 34.0ms |
| GS direct unrolling | 0.027098±0.015917 | 0.9652±0.0203 | 0.310220±0.044214 | 50.21（均值52.47） | 0.008843 / 0.9789 / 0.007059 | 63.0ms |
| SiSPRNet | 0.121235±0.023147 | 0.6845±0.0149 | 0.864429±0.014733 | 10.08（均值11.18） | 0.106164 / 0.6103 / 0.838247 | 3.69ms |
| deep-CDI | 0.040061±0.012764 | 0.8789±0.0181 | 0.183728±0.068476 | 10.73（均值11.34） | 0.008282 / 0.9521 / 0.002782 | 48.0ms |
| 梯度下降拟合 | 0.078049±0.047158 | 0.8693±0.0689 | 0.222099±0.049053 | 49.56（均值79.69） | 0.077973 / 0.8491 / 0.079893 | 未报告 |
| Newton–Raphson拟合 | 0.076309±0.047000 | 0.8695±0.0690 | 0.095792±0.055502 | 105.41（均值135.62） | 未报告 | 未报告 |

注：上游evaluation.txt为论文随附的上游评测输出；梯度下降对应`GradientDescent_Fresnel/evaluation.txt`，FourierGSNet对应SourceUnknown变体，GS direct unrolling对应ICLR2021_Fresnel的SourceUnknown变体。Newton–Raphson上游无PhaseGAN实现，因此无上游对照值。上游结果基于全量训练集与更长训练，与本轮缩减协议不构成同条件对比，仅作方向与实现自检参照。

### 2.2 论文报告排名与耗时趋势对照

论文表3（PhaseGAN示例数据集）报告：FourierGSNet训练9.56h、推理34ms；GS direct unrolling训练8.65h、推理63ms；SiSPRNet训练2.00h、推理3.69ms；deep-CDI训练1.00h、推理48ms。按表3数值，FourierGSNet推理快于GS direct unrolling约63/34≈1.85倍，快于deep-CDI约48/34≈1.41倍。
论文表4排名（PhaseGAN）：FourierGSNet在MAE、SSIM、FRCM三项均为第2，GS direct unrolling分别为第3、第1、第3。按上游evaluation.txt均值核对：MAE上deep-CDI（0.008282）<FourierGSNet（0.008382）<GS direct unrolling（0.008843），与论文中FourierGSNet优于GS direct unrolling的结论一致；SSIM上GS direct unrolling（0.978882）>FourierGSNet（0.976086），与GS direct unrolling排名第1一致；FRCM上deep-CDI（0.002782）最小，但ICLR2021 SourceUnknown（0.007059）略低于FourierGSNet（0.007171），与论文排名（FourierGSNet第2、GS第3）存在微小出入。上游同时提供FourierGSNet_WOT变体（MAE 0.009173、SSIM 0.973922、FRCM 0.004485），说明具体数值依赖上游变体与评测批次；本轮如实记录差异，不挑选有利变体翻案。

论文正文另指出：PhaseGAN近场X-ray任务中FourierGSNet、GS direct unrolling与deep-CDI精度相近，前两者在相位图中存在重复高频同心环伪影，故频域指标FRCM明显弱于deep-CDI；SiSPRNet表现最差并出现模式塌缩（预测近似恒定的最小包围框）。

### 2.3 逐算法结果与说明

### FourierGSNet

- 训练：30个epoch全部完成（请求30个），最终训练集相位MSE为0.003143，训练总耗时2339.4s（平均77.98s/epoch），峰值显存约7852MB。
- 测试集100份全量：MAE 0.024557±0.014490，SSIM 0.969208±0.017931，FRCM 0.132284±0.052219。
- 同机推理耗时：均值110.22ms（中位数108.70ms，首样本161.4ms含CUDA初始化；逐样本记录见产物目录）。

### GS direct unrolling

- 训练：30个epoch全部完成（请求30个），最终训练集相位MSE为0.006876，训练总耗时2372.4s（平均79.08s/epoch），峰值显存约4677MB。
- 测试集100份全量：MAE 0.027098±0.015917，SSIM 0.965187±0.020346，FRCM 0.310220±0.044214。
- 同机推理耗时：均值52.47ms（中位数50.21ms，首样本48.8ms含CUDA初始化；逐样本记录见产物目录）。

### SiSPRNet

- 训练：30个epoch全部完成（请求30个），最终训练集相位MSE为0.054132，训练总耗时167.7s（平均5.59s/epoch），峰值显存约1737MB。
- 测试集100份全量：MAE 0.121235±0.023147，SSIM 0.684480±0.014928，FRCM 0.864429±0.014733。
- 同机推理耗时：均值11.18ms（中位数10.08ms，首样本50.8ms含CUDA初始化；逐样本记录见产物目录）。

### deep-CDI

- 训练：30个epoch全部完成（请求30个），最终训练集相位MSE为0.008248，训练总耗时143.9s（平均4.80s/epoch），峰值显存约663MB。
- 测试集100份全量：MAE 0.040061±0.012764，SSIM 0.878864±0.018064，FRCM 0.183728±0.068476。
- 同机推理耗时：均值11.34ms（中位数10.73ms，首样本25.0ms含CUDA初始化；逐样本记录见产物目录）。
- 实现说明：上游为TensorFlow/Keras，本机未安装，采用等结构PyTorch移植（seed=22），不冒充作者原实现。

### 梯度下降拟合

- 拟合方法（无训练阶段），按冻结迭代次数在100份封存测试样本上逐样本拟合与评估。
- 测试集100份全量：MAE 0.078049±0.047158，SSIM 0.869293±0.068900，FRCM 0.222099±0.049053。
- 同机推理耗时：均值79.69ms（中位数49.56ms，首样本2781.8ms含CUDA初始化；逐样本记录见产物目录）。
- 口径：上游Fresnel脚本默认200次迭代；本轮按冻结协议固定30次Adam迭代、lr=1e-3、weight_decay=1e-4。

### Newton–Raphson拟合

- 拟合方法（无训练阶段），按冻结迭代次数在100份封存测试样本上逐样本拟合与评估。
- 测试集100份全量：MAE 0.076309±0.047000，SSIM 0.869453±0.068983，FRCM 0.095792±0.055502。
- 同机推理耗时：均值135.62ms（中位数105.41ms，首样本3342.9ms含CUDA初始化；逐样本记录见产物目录）。
- 口径：上游PhaseGAN/Fresnel侧没有Newton–Raphson实现；本轮为预先登记的离线扩展（20次方向牛顿迭代），不冒充论文复现项。

### 2.3a 「仿真有效」冻结门限判定

按协议§1.8，判定口径在缩减运行前冻结：MAE均值≤0.050、SSIM均值≥0.900、FRCM均值≤0.200，三项同时满足才算「仿真有效」。门限不因本轮实测结果调整。判定由`ml.phase_retrieval.registry.sim_verdict`直接读取各算法`metrics_summary.json`重算，结果不由脚本硬编码。MAE/SSIM/FRCM是相位恢复诊断指标，达标只说明恢复相位与封存测试相位一致，**不等于整形质量**。

| 算法 | MAE均值 | SSIM均值 | FRCM均值 | 判定 | 未达标项 |
|---|---|---|---|---|---|
| FourierGSNet | 0.024557 | 0.969208 | 0.132284 | 仿真有效 | — |
| GS direct unrolling | 0.027098 | 0.965187 | 0.310220 | 未通过 | frcm 0.310220 > 0.2 |
| SiSPRNet | 0.121235 | 0.684480 | 0.864429 | 未通过 | mae 0.121235 > 0.05；ssim 0.6845 < 0.9；frcm 0.864429 > 0.2 |
| deep-CDI | 0.040061 | 0.878864 | 0.183728 | 未通过 | ssim 0.8789 < 0.9 |
| 梯度下降拟合 | 0.078049 | 0.869293 | 0.222099 | 未通过 | mae 0.078049 > 0.05；ssim 0.8693 < 0.9；frcm 0.222099 > 0.2 |
| Newton–Raphson拟合 | 0.076309 | 0.869453 | 0.095792 | 未通过 | mae 0.076309 > 0.05；ssim 0.8695 < 0.9 |

结论：入选「仿真有效」的算法为FourierGSNet。其余算法保留完整接口、实现与离线证据，但在`ml`包中标注为未通过冻结门限，不进入上机闭环候选，也不得在任何结论中表述为有效方法。

### 2.4 与论文/上游偏差的量化与原因

| 偏差来源 | 说明 |
|---|---|
| 缩减协议（训练240/测试100） | 上游训练10000、测试100；样本量缩小约42倍，绝对精度显著低于论文值属预期，只作方向与趋势对照 |
| 硬件差异 | RTX 5080 Laptop GPU与论文RTX 4090不同，绝对耗时不可直接对齐，同机比较保留原始逐样本耗时 |
| 数据自洽性告警 | 实测PhaseGAN样本的`real`/`imag`幅度近恒定（幅度平方≈0.99999），以`atan2(imag,real)`相位做gridsize=256e-6、λ=1e-10、z=0.1的ASM前向，与h5中`ph/intensity`相关系数仅约0.313、MSE约0.0281、均值1.0对0.844；z扫描0.001–1.0仍以0.1最佳，说明PhaseGAN强度与该简单近场→远场模型不完全自洽，迭代拟合法与物理前向拟合会受此影响 |
| 实现差异 | deep-CDI为PyTorch移植（上游Keras/TF），其GPU反卷积改用cuDNN确定性路径（未改前重复调用最大差约9e-4）；Newton–Raphson为离线扩展；梯度下降按冻结协议用30次迭代（上游默认200次）；FourierGSNet沿用上游实际`torch.fft.fft2`实现（上游目录归类为Fresnel但代码调用FFT） |
| 运行结果差异 | FourierGSNet本轮MAE 0.0246/SSIM 0.9692/FRCM 0.1323，上游0.0084/0.9761/0.0072；GS direct unrolling本轮MAE 0.0271/SSIM 0.9652/FRCM 0.3102，上游0.0088/0.9789/0.0071；SiSPRNet本轮MAE 0.1212/SSIM 0.6845/FRCM 0.8644，上游0.1062/0.6103/0.8382；deep-CDI本轮MAE 0.0401/SSIM 0.8789/FRCM 0.1837，上游0.0083/0.9521/0.0028；梯度下降拟合本轮MAE 0.0780/SSIM 0.8693/FRCM 0.2221，上游0.0780/0.8491/0.0799；差异主要来自缩减协议训练样本不足及硬件/实现差异，不据此宣称算法优劣翻案 |

### 2.5 图表

![精度对照](figures/accuracy_comparison.png)

![训练收敛](figures/training_loss.png)

![推理耗时](figures/inference_time.png)

![单样本相位重建](figures/sample_phase_reconstruction.png)

## 3. 六种算法统一接口与SLM迁移说明

统一接口位于`src/ml/phase_retrieval/`：所有算法实现`recover_phase`（观测强度→相位）与`design_phase`（目标强度+源强度→相位），输出为规范包裹到[-π, π)的float32二维相位与算法/模式/元数据；输入校验拒绝非二维、非浮点、含NaN/Inf、负强度与形状不一致。`Mode.RECOVER`与`Mode.DESIGN`严格分离，迁移层`slm_encode_result`把相位编码为项目面板（1920×1200，光瞳中心(1050.0, 712.5)、半径262.0像素，2π对应1023灰度，uint16，光瞳外置0），与项目SLM加载口径兼容。

| 算法 | 上游实现/来源 | 本文接口与迁移转换 | 允许先验 | 验证方法 |
|---|---|---|---|---|
| FourierGSNet | `FourierGSNet_Fresnel_SourceUnknown` | recover: 观测强度（256×256）→展开网络→相位；design: 目标强度+源强度→已知源展开网络→相位→面板编码 | 观测强度；可选源强度 | 接口契约测试、训练测试评估、离线迁移格式检查 |
| GS direct unrolling | `ICLR2021_Fresnel_SourceUnknown` | recover: 观测强度→10块展开（上游ICLR2021结构）→相位；design: 目标强度+源强度→展开网络→相位→面板编码；前向为缓存ASM传播 | 观测强度、源强度 | 同上 |
| SiSPRNet | `SiSPRNet_Fresnel` | recover: 观测强度（256×256）→SiSPRNet→相位；design: 目标强度作为强度通道输入同网络→相位→面板编码（替代式迁移冒烟路径） | 观测强度 | 同上 |
| deep-CDI | `deepcdi_Fresnel`（Keras/TF移植） | recover: 观测强度（任意方形，256×256训练）→PyTorch残差CNN→相位；design: 目标强度作为强度通道输入同网络→相位→面板编码（替代式迁移冒烟路径） | 观测强度 | 同上（标注非原实现） |
| 梯度下降拟合 | `GradientDescent_Fresnel` | 逐样本优化：从零相位出发，30次Adam迭代最小化前向强度MSE；design对目标强度与源强度做同样拟合；输出编码面板 | 观测/目标强度、源强度、前向参数 | 接口契约测试、测试集拟合评估、离线迁移检查 |
| Newton–Raphson拟合 | 上游无PhaseGAN实现（仅InShaPe） | 逐样本方向牛顿更新（离线扩展20次迭代），按前向残差更新相位；输出编码面板 | 观测/目标强度、源强度、前向参数 | 同上（标注为扩展） |

### 3.1 有效算法注册与上机候选范围

`ml.phase_retrieval.registry`提供`sim_verdict`、`all_verdicts`、`effective_algorithms`、`load_trained_weights`与`build_effective_adapter`：门限为模块常量，判定从已保存证据重算；`build_effective_adapter`对未通过门限的算法直接抛`AlgorithmUnavailableError`，避免把无效方法当作已验证接口静默调用。本轮实际注册的有效算法为FourierGSNet。上机闭环候选仅限此范围；其余算法只能作为离线对照复现，报告与脚本均标注其未通过冻结门限。

### 3.2 离线迁移格式校验

迁移校验以项目`ml.gsnet.dataset`生成的256×256正方形目标（边长80像素）与高斯源强度为输入，对六种算法各执行两次`design_phase`并编码到1920×1200 SLM面板（2π对应1023灰度、光瞳中心(1050.0, 712.5)、半径262.0像素），检查相位范围、面板形状/类型、灰度范围、光瞳内外能量分布与确定性。若训练权重存在则加载训练权重并记录SHA-256，否则使用固定种子的确定性初始化。该检查只验证接口、单位、格式与确定性，**不构成整形质量结论**。

| 算法 | 状态 | 确定性 | 相位范围[-π, π) | 加载训练权重 | 灰度范围 | 光瞳内标准差 | 光瞳外绝对值最大 |
|---|---|---|---|---|---|---|---|
| FourierGSNet | 通过 | 是 | 是 | 是 | 0..1022 | 0.3584 | 0.0 |
| GS direct unrolling | 通过 | 是 | 是 | 是 | 0..1022 | 0.1941 | 0.0 |
| SiSPRNet | 通过 | 是 | 是 | 是 | 0..1022 | 0.1274 | 0.0 |
| deep-CDI | 通过 | 是 | 是 | 是 | 0..1022 | 0.4309 | 0.0 |
| 梯度下降拟合 | 通过 | 是 | 是 | 否 | 0..1023 | 0.0053 | 0.0 |
| Newton–Raphson拟合 | 通过 | 是 | 是 | 否 | 0..1023 | 0.0031 | 0.0 |

![SLM编码示例](figures/slm_encoding_example.png)

## 4. 物理设备实测：一面板一进程的单面板原子采集

上一轮多面板会话采集被拒收：同一进程内先后写入多个面板，参考帧的峰位在会话中漂移 ±69–76 列，超过 60 px 的稳定性限，无法证明会话内几何未变。因此采集改为 **一面板一进程**：每次运行只开一次 SLM、只写一个面板、固定曝光采集若干帧后立即释放，几何稳定性改为**跨会话**比较——同一面板（SHA-256 相同）在不同会话重采，峰位必须落在同一处。面板→相机光瞳映射尚未实测，记录里因此不出现“光瞳内/外亮像素”这类分拆，只记录面板自身的越界计数与帧自身的量。

采集记录目录：`data/debug/yan2026_phase_retrieval/panel_atomic`；汇总：`data/debug/yan2026_phase_retrieval/panel_atomic/summary_20261218.json`。设备：SLM #1（Santec，1064 nm，2π→1022 灰度，内部存储模式）与大恒 MER-2 全幅 2592×1944、12 bit 相机；每次采集均经设备锁、`wait_until_idle` 与冷却，`finally` 写`device_release.json`（`slm_zeroed`/`slm_closed`/`camera_closed`/`lock_released`）。

### 4.1 采集记录

| 会话 | 面板 | 曝光/ms | 峰值 | 峰值/同曝光零级 | 峰位 (y,x) | 帧内峰位漂移/px |
|---|---|---|---|---|---|---|
| `20261218T033606Z_black` | 全零面板（零级控制） | 0.05 | 2712 | 1.000 | (1159, 1273) | dy=0, dx=1 |
| `20261218T034006Z_zerosquare` | GS 方形相位，目标与零级重合 | 0.05 | 426 | 0.157 | (1158, 1273) | dy=1, dx=1 |
| `20261218T040706Z_gssquare` | GS 方形相位 + 全光瞳 π 常数（零级位移假设） | 0.05 | 514 | 0.190 | (1159, 1272) | dy=0, dx=1 |
| `20261218T041505Z_flat` | 光瞳内常数灰 511（光瞳限幅的平场） | 0.05 | 1368 | 0.504 | (1167, 1271) | dy=3, dx=2 |
| `20261218T043817Z_black` | 全零面板（零级控制） | 0.04 | 3232 | 1.000 | (1159, 1274) | dy=1, dx=1 |

### 4.2 跨会话几何稳定性

- 面板 `black` 的 SHA 前缀在 2 个会话中重采，峰位跨度 dy=0 px、dx=1 px。

### 4.3 各面板相对零级控制的响应

峰值比是该面板帧峰值与同轮全零面板帧峰值之比；径向剖面以各帧自身峰位为心做正部归一，因此剖面差衡量的是“峰周围是否铺开”，不能说零级是否移动——那一问看的是峰值比下降多少。

| 对比 | 峰值比 | 峰位偏移 dy/dx | r≤30 剖面差 | r≤80 剖面差 |
|---|---|---|---|---|
| zerosquare vs black | 0.132 | -1/-1 | -0.007 | -0.007 |
| gssquare vs black | 0.159 | -2/+0 | -0.007 | -0.001 |
| flat vs black | 0.423 | -3/+8 | +0.000 | +0.002 |

### 4.4 观测与判读

1. **平场面板的峰值被削掉，轴上能量被抵消。** 同一曝光（0.05 ms）下，全零面板峰值 2712，光瞳内常数灰 511 的面板峰值 1368，比值见表中 `flat vs black`。这与 `0.5·(1+e^{iπ}) = 0` 一致：光瞳内相位为 π，轴上各点贡献相消，能量被推到轴外，所以“峰值下降”既可能来自搬走，也可能来自抵消，不能单独当作整形成功。
2. **GS 方形（zerosquare）峰值比明显下降，但峰位几乎不动。** 峰周围 r≤10 的能量占比从全零面板的 0.174 降到 0.036，亮区外接框仍停在 y 1132–1180、x 1248–1297（全零面板为y 1132–1188、x 1251–1298）：峰值下降来自把能量摊开，而不是把峰移走。
3. **π 常数位移假设被直接检验并否定。** 若 `S = 7739` 相机像素每周期的倾斜标度成立，全光瞳 π 常数应把零级移开 3869 相机像素，相机上应当看不到原来的光斑；实测帧上原光斑仍在（峰位与零级相差 1 列，见 4.1 节），未出现被搬走的迹象。因此这个标度不能当作“小相位→大位移”的换算：它是倾斜项随空间频率的变化率，不是常数相位的作用量。位移结论保留为负结果，不改动任何冻结几何或门禁。
4. **光斑尺寸与光瞳几何仍是首要未解项。** 所有面板的亮区都在同一百像素见方的范围内，与 12-08 实测平场 FWHM（35.2×28.6 µm，约 16×13 相机像素）以及 12-16/17 刀口给出的真实光瞳 R≈235、中心 (1016–1038, ~700–718) 相符，而与冻结的 R=262、中心 (1050.0, 712.5) 不符。面板上相位切在冻结圆内，可能有一部分落在真实光束之外。
5. **代理相位已判定无效。** FourierGSNet 代理相位上屏后的帧几乎等同黑参考帧（目标 Pearson ≈ −0.006），不再作为上机整形候选；后续上机整形改用真实数值设计相位。

本轮所有入表帧均未饱和（`saturated_px = 0`），帧内峰位漂移 ≤1 px。0.05 ms 在首轮零饱和，但复采零级时先后出现 5–52 个饱和像素而被脚本拒收，说明该台架在 0.05 ms 附近对光强变化敏感；0.04 ms 是复采时的安全值，其记录已并入本节表格，被拒收的帧没有替换任何记录。本节所有数字都是**诊断口径**，与冻结门禁的 EE/CV/Pearson 分母不同，不构成翻案。

## 5. 失败分析、阻塞与停止规则

| 项目 | 状态/原因 | 证据 |
|---|---|---|
| RAF-CDI数据 | 需向作者索取，没有公开直链；未猜测或生成替代数据 | `data/debug/yan2026_phase_retrieval/_recon/` |
| InShaPe六形状数据 | Figshare与埃因霍温理工归档返回403；未猜测或生成替代数据 | 同上 |
| 物理设备实测 | 设备侧已放行，单面板原子采集已完成；结果是结构诊断，未产生整形质量结论 | 报告§4；`data/debug/yan2026_phase_retrieval/panel_atomic/` |
| 高耗时网络 | GS direct unrolling与FourierGSNet按15分钟/epoch停止规则判断：单epoch实测均低于900s门限（见单epoch基准），故按预算执行；若任一轮未完成按实际停止原因记入状态 | 见各算法状态与单epoch基准 |

## 6. 复现命令与运行登记

所有命令在仓库根目录执行，使用`.venv\Scripts\python.exe`。

```powershell
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method sisprnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 60
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method deep_cdi --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 60
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method gs_direct_unrolling --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 120
.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method fourier_gsnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --time-budget-min 150
.venv\Scripts\python.exe scripts\phase_retrieval\evaluate_phasegan.py --method gd
.venv\Scripts\python.exe scripts\phase_retrieval\evaluate_phasegan.py --method newton
.venv\Scripts\python.exe scripts\phase_retrieval\run_migration_check.py
.venv\Scripts\python.exe scripts\phase_retrieval\build_evidence_index.py
.venv\Scripts\python.exe scripts\phase_retrieval\build_report.py
.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/phase_retrieval/test_phase_retrieval.py -q
```

| 序号 | 命令 | 退出码 | 结果 |
|---|---|---|---|
| 1 | `.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method sisprnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --seed 123 --time-budget-min 60` | 0 | 30/30 epoch，stopped_reason=completed；测试100 MAE=0.121235，SSIM=0.684480，FRCM=0.864429，推理11.18 ms；产物 repro/phasegan/sisprnet/ |
| 2 | `.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method deep_cdi --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --seed 22 --time-budget-min 60` | 0 | 30/30 epoch，stopped_reason=completed；测试100 MAE=0.040061，SSIM=0.878864，FRCM=0.183728，推理11.34 ms；产物 repro/phasegan/deep_cdi/ |
| 3 | `.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method gs_direct_unrolling --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --seed 22 --time-budget-min 120` | 0 | 30/30 epoch，stopped_reason=completed；测试100 MAE=0.027098，SSIM=0.965187，FRCM=0.310220，推理52.47 ms；产物 repro/phasegan/gs_direct_unrolling/ |
| 4 | `.venv\Scripts\python.exe scripts\phase_retrieval\train_phasegan.py --method fourier_gsnet --epochs 30 --batch-size 2 --lr 2e-4 --step-size 2 --gamma 0.5 --seed 22 --time-budget-min 150` | 0 | 30/30 epoch，stopped_reason=completed，2339.4 s，峰值显存7851.5 MB；测试100 MAE=0.024557，SSIM=0.969208，FRCM=0.132284，推理110.22 ms；产物 repro/phasegan/fourier_gsnet/ |
| 5 | `.venv\Scripts\python.exe scripts\phase_retrieval\evaluate_phasegan.py --method gd` | 0 | 冻结30次Adam迭代逐样本拟合完成；测试100 MAE=0.078049，SSIM=0.869293，FRCM=0.222099，均值159.6 ms/样本；产物 repro/phasegan/gradient_descent/ |
| 6 | `.venv\Scripts\python.exe scripts\phase_retrieval\evaluate_phasegan.py --method newton` | 0 | 冻结20次Newton–Raphson迭代逐样本拟合完成（论文未报告组合之离线扩展）；测试100 MAE=0.076309，SSIM=0.869453，FRCM=0.095792，均值195.55 ms/样本；产物 repro/phasegan/newton_raphson/ |
| 7 | `.venv\Scripts\python.exe scripts\phase_retrieval\run_migration_check.py` | 0 | 六算法SLM格式/确定性校验全部 status=ok、deterministic=true、det_diff=0；四个神经网络 weights_loaded=true；产物 repro/migration/migration_overview.json（deep-CDI cuDNN确定性修复后重跑） |
| 8 | `.venv\Scripts\python.exe scripts\phase_retrieval\build_evidence_index.py` | 0 | 重生成 evidence_index.json 与 run_registry.json（SHA-256、尺寸、指标/耗时汇总） |
| 9 | `.venv\Scripts\python.exe scripts\phase_retrieval\build_report.py` | 0 | 重生成 report/shape_trials/yan2026_phase_retrieval_20261217/yan2026_phase_retrieval_20261217.md 与 4 张图 |
| 10 | `.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/phase_retrieval/test_phase_retrieval.py -q` | 0 | 28 passed in 8.97s（形状/类型/范围/确定性/边界/接口一致性） |
| 11 | `.venv\Scripts\python.exe scripts\sync_report_provenance.py --check` | 0 | 报告溯源头与 index 行一致（DRIFT=0） |

各算法产物（权重、配置、逐epoch日志、逐样本指标CSV/数组、汇总JSON）位于`data/debug/yan2026_phase_retrieval/repro/phasegan/<算法>/`；迁移校验产物位于`data/debug/yan2026_phase_retrieval/repro/migration/`。

## 7. 证据索引与哈希

`scripts/phase_retrieval/build_evidence_index.py`扫描全部产物并写下`data/debug/yan2026_phase_retrieval/evidence_index.json`，包含协议文件哈希、数据集清单哈希、上游evaluation对照、单epoch基准、各算法逐文件SHA-256、迁移校验汇总与运行登记。测试集/训练集原始h5文件保持只读未改动，全部在新目录下生成派生结果。

## 8. 结论与完成判据的差距

1. **论文复现对齐**：PhaseGAN数据集的SiSPRNet与deep-CDI完成30个epoch全量训练及100份测试评估；梯度下降拟合与Newton–Raphson离线扩展完成100份评估；FourierGSNet与GS direct unrolling亦已完成全量训练评估；RAF-CDI与InShaPe六形状因数据不可获得而阻塞。
2. **项目迁移可用**：统一接口、六算法适配器、SLM面板编码与离线迁移格式校验已建立并有自动化测试；明确区分相位恢复与相位设计，未把MAE/SSIM/FRCM当作整形质量。
3. **实机验证有据**：部分完成，且结论为负。设备侧已放行，按一面板一进程的原子采集取得五个会话的原始帧（全零、平场、GS 方形、GS 方形+π、复采零级），帧均未饱和、峰位跨会话稳定在 1 px 内；但四条设计面板都没有把零级搬出画面，π 常数位移假设被实测否定，冻结光瞳几何（R=262）与刀口实测（R≈235）冲突仍未解决。因此**未取得**任何整形质量证据，冻结门禁的实机部分仍为未通过；下一步是先把光瞳几何定死，再谈设计相位。

## 参考文献

- Yan, Holenderski, and Meratnia, "Efficient Gerchberg–Saxton algorithm deep unrolling for phase retrieval with a complex forward path," Advanced Photonics Nexus 5(2), 026005 (2026), DOI: 10.1117/1.APN.5.2.026005.
- 上游代码与评测文件：`data/debug/yan2026_phase_retrieval/upstream/FourierGSNet/`（只读存档）。
- PhaseGAN示例数据集：`data/debug/yan2026_phase_retrieval/datasets/PhaseGAN_data/`。

## 最终证据：FourierGSNet `recover_phase` 单次上机验证（2026-12-20）

### 摘要

按冻结补充协议（`../../../../../../../../beam-shaping/logs/plans/issue270_recover_phase_bench_frozen_supplement_20261220.md`）在用户显式放行下占用 bench 一次，仅验冻结门认证的 `recover_phase`（已知相位上屏→CCD远场→冻结模型恢复），不复测 `design_phase`、不改门禁。采集脚本 A-B-B-A 序列 20 帧、曝光 0.025ms、全程无饱和、设备锁与 SLM/相机干净释放、冷却 210s。发现采集脚本文件名碰撞缺陷：A-B-B-A 第二轮 `zern/half/black` 写入首轮同名文件，7 帧原始字节被覆盖，完整 20 帧逐帧哈希门禁如实失败（退出码 1）。以 13 帧哈希真实匹配的留存原始帧（无像素改动、逐帧 SHA 校验仍生效）派生目录完成冻结分析：三探头 measured 与同采样 simulated control 几乎一致，且均不优于零相位零假设。**结论：机上结果不支持 FourierGSNet 具备实机 `recover_phase` 能力。**

### 任务项与判定

| 任务 | 状态 | 证据 |
|---|---|---|
| 上机前自核锁与进程 | 完成 | `bench.lock` 不存在、python/pythonw 进程 0 |
| Dry-run 复核序列与参数 | 完成 | 退出码 0；序列 20 帧（协议文本写 21 帧，脚本冻结序列求和为 20，如实记录）、曝光 0.025/0.025ms |
| 单次设备会话采集 | 完成 | 目录 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z/`；20 帧、uint16 全帧、逐帧 SHA、曝光读回全 0.025ms、`saturated_px=0` |
| 停止条件/设备异常 | 未触发 | 无 -10002；`device_release.json` 三项全 true、`capture_complete=true`、`elapsed_s=228.05`（含 210s 冷却） |
| 完整 20 帧冻结分析 | 失败 | `frame hash mismatch: zern_000.npy`（7 帧被覆盖），退出码 1，原始目录保留失败证据 |
| 13 帧真实留存派生分析 | 完成 | 派生目录 `_derived13`；逐帧数组 SHA 校验全通过；退出码 0 |
| 冻结门是否翻案 | 否 | MAE/SSIM/FRCM 冻结门不变；整形有效性与相位恢复有效性均未建立 |

### 冻结指标（13帧派生分析，两套口径并列）

冻结评分口径：`MAE<=0.05`、`SSIM>=0.9`、`FRCM<=0.2`（权重 SHA `e8d526b9…`，初始化 seed 22，来自冻结门注册）。下表为相位恢复指标 `phase_mae_rad`（去低阶）与 `raw_phase_mae_rad`（原始包裹），相对同采样仿真控制与零相位零假设判定。

| 探针 | measured 去低阶MAE | 仿真control 去低阶MAE | 零假设 去低阶MAE | measured 原始MAE | 仿真control 原始MAE | 零假设 原始MAE |
|---|---|---|---|---|---|---|
| zern | 0.278765 | 0.285689 | 0.000000 | 0.587696 | 0.587370 | 0.533965 |
| rand_lp | 0.566317 | 0.568410 | 0.514903 | 0.574941 | 0.576869 | 0.528213 |
| rand_hp | 0.469878 | 0.474771 | 0.392769 | 0.474229 | 0.479294 | 0.392767 |

判定：

- 去低阶口径下 zern 零假设 MAE≈0（真值 zern 主要落在被扣除的低阶子空间，零输出即满分），必须用原始口径 `raw_phase_mae_rad` 区分；原始口径下 measured 三探头均未优于零假设。
- measured 与 simulated control 的 MAE 差值 < 0.006rad，说明机上测量未引入可区分于同采样仿真的改进；结合离线证伪 0/6 优于零假设，机上不提供正向证据。
- 冻结门 MAE 0.024557/SSIM 0.969208/FRCM 0.132284 属离线测试集成绩，本次上机 `phase_mae_rad` 0.279–0.566 远劣于门限，**不构成翻案，也不把上机诊断当新门成绩**。扣台基/扣零级的任何诊断均不用于改写冻结判定。

### 完整命令、退出码与关键输出

| 序号 | 命令 | 退出码 | 关键输出 |
|---|---|---|---|
| 1 | `.venv\Scripts\python.exe -c "from ao_shaping.tools.kernels.device_mutex import default_lock_path;print(default_lock_path('bench').exists())"` | 0 | False；python/pythonw 进程数 0 |
| 2 | `.venv\Scripts\python.exe scripts/phase_retrieval/bench_recover_capture_20261220.py --dry-run --operator issue270_recover_phase_20261220 --out-dir .../bench_recover_dryrun_20261220T130729Z --exposure-ms 0.025 --flat-exposure-ms 0.025 --wait-until-idle 120 --post-acquire-delay-s 210` | 0 | 序列 20 帧、曝光 0.025/0.025ms |
| 3 | `.venv\Scripts\python.exe scripts/phase_retrieval/bench_recover_capture_20261220.py --device --device-released --operator issue270_recover_phase_20261220 --out-dir data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z --exposure-ms 0.025 --flat-exposure-ms 0.025 --wait-until-idle 120 --post-acquire-delay-s 210` | 0 | 20 帧、20 条 SHA 清单、全 0.025ms、无饱和、release 三项 true、elapsed 228.05s；磁盘 13 个唯一帧文件（见缺陷） |
| 4 | `.venv\Scripts\python.exe scripts/phase_retrieval/bench_recover_analysis_20261220.py --capture-dir data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z` | 1 | `分析失败：frame hash mismatch: zern_000.npy`（首轮帧被覆盖） |
| 5 | `.venv\Scripts\python.exe -c "派生13帧哈希匹配目录 _derived13"` | 0 | 保留 13/20 帧，标签计数 black=3/half=1/zern=3/rand_lp=3/rand_hp=3，无像素改动 |
| 6 | `.venv\Scripts\python.exe scripts/phase_retrieval/bench_recover_analysis_20261220.py --capture-dir data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13` | 0 | zern 0.278765/0.285689/0.000000、rand_lp 0.566317/0.568410/0.514903、rand_hp 0.469878/0.474771/0.392769（measured/control/null去低阶MAE） |

### 缺陷与数据路径

- 采集脚本 `bench_recover_capture_20261220.py` 以 `label_repeat.npy` 命名，A-B-B-A 第二轮重复标签写回首轮同名文件，致首轮 zern×3/half×1/black×3 共 7 帧原始字节不可恢复；本次未改冻结脚本，原始目录保留 20 条清单与失败证据，派生目录 `_derived13` 仅取哈希真实匹配的 13 帧。此为证据完整性缺陷，须另案修复命名（本车道不改协议、不扩大上机）。
- 原始帧、清单、释放证据与派生分析全部在 `data/debug/yan2026_phase_retrieval/` 下，未改动任何原始数据。
- 一句话结论：**机上结果不支持 FourierGSNet 具备实机 `recover_phase` 能力；冻结门不翻案，整形有效性与实机相位恢复有效性均未建立。**
