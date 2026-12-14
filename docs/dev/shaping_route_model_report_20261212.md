# 整形当前最优路线与模型结构（2026-12-12）

![整形光束整形示意](shaping_report_cover_20261214.png)

**封面**　SLM 光束整形示意：入射激光经面板整形、聚焦为远场光斑（生成式示意图，示意性质）。

> 范围：2026-11-20 至 2026-12-04 整形速度探索。依据：`agent_notes_20261129.md` 起的日记录、`unified_shaping_measurement_standard_20261201.md` §8（归档于 `docs/dev/_archive/forward_model_judgement_docs/`）、`sota_integration_method_20261210.md`，以及 `report/shape_trials/` 下的分析报告。本报告为离线汇总，未占用 SLM / CCD / 激光，未做设备实验。

<!-- provenance:start -->
> **生成方式**: 人工撰写（离线汇总，未做设备实验）
> **运行环境**: 离线；无新增硬件实验、训练或离线测量
> **说明**: 路线与模型结构综述（含前向预测模型结构总览与三泳道分图、同模型同目标仿真验证、实测光斑与 GS/模型对照），附文献方法对比与高功率/矢量调控研究路线；全部为对既有捕获/冻结检查点的离线分析，未做新设备实验
> **页面**: http://127.0.0.1:3425/a/7ybpeecyq473vy2g42ulpgq2si/
<!-- provenance:end -->

## 1. 结论摘要

- 当前最优路线：离线修口径 → 设备窗口只采集、求解外移 → SVD 去相关方向并用少探针建闭环矩阵 → 同曝光 A/B 配对验收（计划已冻结，未执行）。
- 速度结论不以跨日 ms 比较。同口径证据仅限步数、轮数、帧数，以及同设备同脚本的对照。
- 闭环改善率按 C2 口径（RMS 降幅）引用，当前最佳 42.1%；10.2% 与 19.7% 为历史中间状态，不作现行结论。
- 未证实加速或闭环成功：短闭环 CV 更平但 EE 下降；离轴大目标联合胜出条件未满足。

## 2. 当前最优路线

1. 离线修口径：低频结构重拟合门禁通过（corr 0.9384，rel_l2 0.3283）；静态 PSF opt-in 通过（28.59% / 21.30%）。
2. 设备窗口只做采集：求解外移，npz 落盘与求解解耦，窗口化落盘。对话中估计 SLM 占用约 248 s 降至 22.7 s（待 A/B 验证）。
3. 方向与闭环矩阵：SVD 去相关方向 + 少探针。注意 §8 中实测去相关未达设计。
4. 同曝光 A/B 配对验收：计划已冻结，未执行，需用户逐次放行后才能上机。

![整形当前最优路线总览](shaping_route_roadmap_20261212.png)

**图 1**　整形当前最优路线：离线修口径 → 设备窗口只采集 → 少探针建闭环矩阵 → 同曝光配对验收。箭头标注为各步骤的出口判据。源文件 `shaping_route_roadmap_20261212.drawio`。

## 3. 模型结构

- 接口层：`scripts/slm/target_phase_inversion_20261210.py::invert_phase` 保持同签名，返回 `phase_model`、`image`、`metrics`、`loss_trace`、`seconds`。`phase_model` 为完整模型网格弧度相位，不是网络权重或灰度（见 `sota_integration_method_20261210.md` §2.1）。
- 迁移流程：四阶段 CCD 锚定整形（transport_cv → mono12_cv → mono12_continue → mono12_dense），阶段之间严格串行；各阶段以上一阶段接受的相位为起点（见 `transfer_speedup_analysis_20261202.md` §1）。
- 低频结构重拟合：作为门禁，通过后才进入设备窗口流程。
- 静态 PSF：仅 opt-in，不默认开启。
- 闭环 refit：窗口化后单次 refit 1.68 s，全幅 3.27 s（同口径对比，见 §4）。

![整形模型结构](shaping_model_structure_20261212.png)

**图 2**　整形模型结构：物理前向、误差参数、反演层与验收指标的装配关系。源文件 `shaping_model_structure_20261212.drawio`。

### 3.1 前向预测模型结构

前向预测模型是反演层求解「相位 → 远场」映射的固定物理底座，记为 `FrozenDefocusForward`。它不持有可训练参数，唯一对输入相位可微的叶子即传入相位本身；模型结构分**命令侧、传播侧、相机侧**三段，核心约束是「一次 FFT 为唯一光传播」。

**（1）命令侧（相位预处理，不上传播）**

输入相位为 SLM 控制网格（240×240）上的弧度相位，并允许外置叠加 `focus_phase`（离焦）与 `carrier_phase`（载波）两项。`total_phase_grid` 先合成命令总相位；随后应用低频对比度项 `lowfreq_gain`（默认 1.0 即恒等，仅在需要压低命令相位低频对比时启用），作用在面板布局前的命令上。再经面板布局填充、裁剪到 1200×1920 实际显示区域（按面板真实显示采样，不做缩放）。最后施加**光瞳门控**：照明盘内保留原相位，盘外置为 piston（常数相位），门控为前向之上的后处理层，不增加任何 FFT。该门控针对实测受照光瞳与模型假定高斯振幅不一致的问题（实测受照光瞳为半径约 262 px 的硬边盘，而模型默认高斯振幅覆盖整块面板，盘外命令相位不附着光、只能把零级搬走，是 20261128 pilot 上模型预测与实测偏离的主因之一）。

**（2）传播侧（一次 FFT 为唯一光传播）**

面板命令相位先经 SLM 非线性展开（`φ_eff = φ + a·sinφ + b·sin2φ`，系数由拟合冻结），叠加菲涅尔离焦焦度与残余 Noll 像差项。随后以高斯振幅（中心、宽度由参数给定）乘以相位项构造入射复场 `field = A·exp(i·φ)`，可叠加幅度门控截断。复场进入唯一一次 FFT（`focal_intensity`，Fraunhofer 传播，FFT 尺寸 1024×1024），输出频域辐照度，再经 `irradiance_scale / axial_scale²` 标度（轴向偏移与参考曲率修正）。反传有伴随计算，预算单独计，不混入「一次前向」口径。

**（3）相机侧（采样与后处理）**

频域辐照度经 `sample_intensity` 重采样到相机像素网格（含面板→相机线性映射 `ramp_matrix` 的逆映射，映射在模型构造时一次性建立）。随后施加 Blaze 低通核（可分离 25×25 高斯卷积，σ 存参为实际 σ 的一半，属历史约定；现提供按实测平场 FWHM 配置的 actual-sigma 接口，两条路径不混用）。最后做增益与背景线性后处理 `result = sampled·gain + background`，可选 bias_counts 与曝光归一。输出为相机采样网格上的预测强度，对输入相位可微。

**冻结参数（`FrozenDefocusParameters`）** 分为四类：几何/传播（`defocus_diopter`、`origin_xy`、`axial_reference_curvature_diopter`、`grid_size=240`、`fft_size=1024`、`pixel_samples=3`、`ramp_matrix`）；振幅/相位（`amplitude_center_xy`、`amplitude_width_xy`、`slm_axial_offset_m`、`residual_noll_radians`、`slm_phase_a/b`、`lowfreq_gain/sigma`、`phase_sign`）；相机（`sigma_ccd_px`、`blaze_sigma_actual_ccd_px`、`gain`、`background`、`bias_counts`）；门控（`pupil_gate`、`amplitude_gate`，幅度门控默认关）。

**结构边界**：类自身不持有可训练参数；一次 FFT 是唯一光传播，反传有伴随计算、预算单独计；光瞳门控、幅度门控、低频对比度均为前向之上的后处理层，不增加传播面；前向与光瞳冻结后，反演层（Adam / 圆周平滑近端梯度 / 网络）在其外围适配，不修改传播物理、不用目标测试帧调支撑。

![前向预测模型结构（总览）](shaping_forward_model_structure_20261214_overview.png)

**图 3**　前向预测模型三段结构总览（FrozenDefocusForward）：命令侧（相位预处理与光瞳门控）、传播侧（SLM 展开、离焦、高斯振幅入射、唯一一次 FFT 1024×1024）、相机侧（采样、Blaze 低通、增益背景与输出）。三条泳道分图见图 3-1～图 3-3，源文件 `shaping_forward_model_structure_20261214.drawio`（4 页：总览、命令侧、传播侧、相机侧）。

![命令侧](shaping_forward_model_structure_20261214_lane_command.png)

**图 3-1**　命令侧：合成命令总相位 → 低频对比度（默认恒等）→ 面板布局填充裁剪至 1200×1920 显示区（不缩放）→ 光瞳门控（照明盘内保留、盘外置 piston，后处理层不加 FFT）。输入为 SLM 控制网格 240×240 弧度相位。

![传播侧](shaping_forward_model_structure_20261214_lane_propagation.png)

**图 3-2**　传播侧：SLM 非线性展开 → 叠加离焦与残余 Noll 像差 → 高斯振幅入射复场 → 唯一一次 FFT 1024×1024（Fraunhofer 传播）→ 辐照度标度。

![相机侧](shaping_forward_model_structure_20261214_lane_camera.png)

**图 3-3**　相机侧：重采样到相机像素网格（ramp_matrix 逆映射）→ Blaze 低通核（可分离 25×25 高斯）→ 增益与背景线性后处理 → 输出相机采样网格上的预测强度。

### 3.2 前向模型仿真验证与实测对照

**（1）同模型同目标仿真（模型自洽，非实测）**：用 `FrozenDefocusForward.predict` 对 `data/debug/target_phase_bench_capture_20261209/phases/{shape}_seed.npz` 存储的目标做 Adam 反演（600 步，lr 0.08，loss=Σ(p−t)²×1e4），再以冻结 checkpoint 前向预测该目标对应的命令相位。仿真口径与基准一致：`grid_size=240`、光瞳门控 R=262 px @ (1050, 712.5)、窗口 221 px、曝光 1.0 ms。三项冻结指标（Pearson / CV / EE(ROI) / IoU 半峰）见各图注与 `shaping_simulation_metrics_20261214.json`。**边界声明**：此为单一仿真前向模型的自身一致性检查，**不是本台 bench 的代理**；结论仅用于同模型内相对排序，不用于推断上机性能（详见 §5.2 边界声明）。

![方形仿真](shaping_simulation_square_20261214.png)

**图 3-4**　方形目标的前向模型仿真：左=目标（seed.npz 存储，bbox 41 px），中=命令相位（包裹到 (−π, π]，仅调制盘内，240×240 控制网格的 73×73 调制盘），右=FrozenDefocusForward.predict 预测强度。Pearson 0.935，CV 0.328，EE(ROI) 0.807，IoU(半峰) 0.667。

![星形仿真](shaping_simulation_star_20261214.png)

**图 3-5**　星形目标的前向模型仿真（同口径）。Pearson 0.898，CV 0.359，EE(ROI) 0.722，IoU(半峰) 0.702。

![三角形仿真](shaping_simulation_triangle_20261214.png)

**图 3-6**　三角形目标的前向模型仿真（同口径）。Pearson 0.929，CV 0.323，EE(ROI) 0.798，IoU(半峰) 0.756。

**（2）实测光斑与 GS/模型对比（真实 bench 测量）**：`run_20261210T020143Z` 的 plan_a 帧（`camera_xy.npy` 采样网格，221×221 窗口），每形状取 no command（零帧）/ GS seed / model final 三档，基线为同形状零帧的第 1 百分位。

![实测与 GS/模型对比](shaping_bench_vs_gs_20261214.png)

**图 3-7**　实测光斑对比：三形状 × 三档（no command / GS seed / model final），221×221 窗口，1st 百分位基线。相对零帧，GS 与 model final 的 target Pearson 均提升（方形 0.343→0.535，星形 0.544→0.635，三角形 0.570→0.728），CV 同步下降（更平），但 EE(ROI) 略降（峰被整形展宽、能量外扩）——与该批次「短闭环 CV 更平但 EE 下降」的既有结论一致。GS 与 model final 两档数值接近（final 由 GS seed 派生，非独立解）。指标见 `shaping_bench_vs_gs_20261214.json`。

## 4. 速度与效果口径表

| 项 | 数值 | 口径 / 来源 | 备注 |
|---|---|---|---|
| transfer 单形状墙钟 | square 779.3 s；star 838.1 s | ab_session_20261124，落盘 cost.json | 块数 11/19/27/11，与 STAGE_RECIPES 的 4/8/12/4 不一致，未定位 |
| 端到端墙钟 | 300.96 s | journal.json（20261117_202916） | 优化器本体约 1 s，占比 <0.5% |
| 优化器单步 | 7.4–53.0 ms；K=8 相对 K=1 为 2.42–4.23× | GPU 微基准 results.json | 次线性，批前向 K 非主要加速途径 |
| refit 同口径对比 | CUDA 7.44 s vs CPU 58.50 s | 同设备同脚本 | 上机 8.5× / 15.3× 为既有结论 |
| 窗口化 refit | 1.68 s vs 全幅 3.27 s | 唯一同口径 refit 对比 | refit#0 预热（10–12 s）不计入 |
| 翻转响应（组合） | 全帧约 11 fps；ROI 200×200 约 209 fps | flip_gray_sweep_report_20261204.md | 受相机帧率限制，不代表 SLM 纯相位翻转速度 |
| 短闭环（路线 b 几何写入后） | CV 1.1787→1.0166；flatness 0.1852→0.2111；EE 0.00814→0.00503 | shortloop_20261203.md | 混合结果，EE 下降，未声称方形整形成功 |

不得引用：time-to-target 的 1.8796 / 0.529 / 0.10（不作加速证据）；r04–r08 的 1430–1741 ms 与「稳态 1620 ms / 37.7×」（已作废）。

## 5. 与文献整形方法对比

**评价口径**：所有对比以「同目标、同预算、可复现可对比」为准。同目标指目标远场图案一致（本台任务书口径为方形/星形/三角形，尺寸与位置以 CCD 像素标定）；同预算指计算或实验开销在同一量级（迭代数、探针数、墙钟）；可复现指方法有公开 DOI/arXiv 且指标可在同一前向模型上复算。文献报告的性能多在其各自光学系统（波长、光瞳、曝光、目标尺度）上取得，**不能直接与本台测量互比**；凡跨系统比较一律标注为「方向性参考」而非性能排名。

### 5.1 文献方法分类与本仓映射

文献总览见 `docs/beam_shaping/papers/literature_survey.md`（25 篇核实记录），分类与本仓对应如下。

| 文献类别 | 篇数 | 方法主线 | 本仓对应 | 本仓状态 |
|---|---|---|---|---|
| (A) 经典/相位生成 | 8 | GS 族、最优传输初始化、反馈 GS、混合元启发式 | GS + CCD 闭环 | 已有实现，见 §2–§3 |
| (B) 可微分/SPGD | 5 | 自动微分全息、M-SPGD、物理嵌入式 NN | PyTorch 可微、SPGD | 已有实现 |
| (C) 强化学习 | 5 | PPO/SAC/DDPG 无波前传感器闭环 | `optimizer/rl`（SAC） | 已有实现，未见 RL 直接驱动 SLM 的强对照 |
| (D) 目标函数/指标 | 5 | 重叠系数、VecCos、M²、均匀度+效率 | `beam_metrics` | 已有实现 |
| (E) 偏振/振幅+相位 | 2 | 矢量 AO（相位+偏振）、偏振非线性 CGH | 无 | 仅规划，见 §6 |

> 闭环覆盖注记：Kim 2019（自适应 CCD 校正）、Wang 2024（反馈 GSW）、Hong 2018（反馈波前整形）、Cheng 2022（反馈 NES）、Parvizi 2023 / Durech 2021 / Gutierrez 2024 / Li 2025（RL 闭环）、Yang 2020（M-SPGD 单模光纤耦合）、Hu 2023（嵌入式 NN 控制环）均属反馈机制；本仓的「同曝光 A/B 配对验收 + CCD 锚定迁移」属同一反馈家族，但以**固定目标与设备窗口内配对差**为判据，与文献以重叠系数/VecCos 为奖励的实现方式不同。

### 5.2 同模型同目标仿真基准

同一 2f-Fourier 单相位 SLM 模型（高斯入射 × 相位板 → 透镜传播 → 焦平面，n_grid=128，λ=532 nm，f=125 mm，目标=方形 32 px）上对非基线方法的复算结果如下（`beam_shaping_papers.md`）。

| 方法 | PIB | 效率 | CV（越小越好） | Strehl† | 零级 | 迭代数 |
|---|---|---|---|---|---|---|
| 未整形（零相位） | 0.480 | 0.480 | 4.380 | 0.175 | 0.034 | 0 |
| 解析振幅基线 | 0.250 | 1.000 | 0.000 | 1.000 | 0.034 | 0 |
| GS | 0.357 | 0.430 | 2.837 | 0.247 | 0.027 | 150 |
| 可微分 | 0.354 | 0.000 | 2.138 | -0.018 | 0.030 | 200 |
| SPGD-freeform | 0.479 | 0.479 | 4.365 | 0.175 | 0.034 | 400 |

- PIB 为目标区能量占比（越高越好），CV 为目标区内强度系数变异（越低越好），零级为未衍射占比；†Strehl 为均值中心化余弦相似度，不是物理 Strehl 比（见该报告说明）。
- **方向性结论**：在 400 次迭代下，SPGD-freeform 的 PIB/CV/Strehl 与未整形几乎一致，即该配置下未形成有效整形，属负样本而非方法成绩；GS 与可微分在 150–200 次迭代下把 CV 从 4.38 压到 2.1–2.8，但 PIB 与未整形相比不升反降（0.357/0.354 vs 0.480），说明该单一前向模型下「均匀度改善」与「目标区能量保留」不同步。
- **边界声明**：此基准是单一仿真前向模型，**不是本台 bench 的代理**。既有结论（`target_phase_sota_20261210/SOTA_MODELS.md` 与 MIL 判定）表明 `FrozenDefocusForward` 在真实 pilot 批次上不可当 bench 代理（模型空间 EE_ROI 0.10–0.13 vs 实测 0.26–0.32，CV 0.10–0.20 vs 0.59–1.24），且实测受照光瞳 R=262 px 仅占相位盘 9.36% 面积，光瞳外相位不被调制而留在零级。因此本表只用于同模型内相对排序，**不用于推断上机性能**。

### 5.3 反演层候选（可复现对照）

在固定前向、固定光瞳与冻结指标下，反演层的候选机制及与本仓约束的接口见 `target_phase_sota_20261210/SOTA_MODELS.md` §2。要点：

- 现有基线（解析误差参数最小二乘 + Adam 相位优化）保留为目标能量项约束的参照，不预设能量恢复。
- 展开式近端梯度/先验投影（PnP/TV）先做不训练空间近端迭代，再考虑学习步长；对相位的 sin/cos 或相邻圆周差操作。
- 未训练网络相位参数化作为第二种反演层对照。
- 摊销初始化/学习型代理仅在反演耗时成为实测瓶颈时引入；扩散先验暂列低优先级。

**关键前提**：光瞳内门控与光斑尺寸可行性验证之前，任何 target→phase 模型都无法在本台证明优于迁移基线（`transfer` 路线）。

## 6. 高功率与矢量调控研究路线

本节为**规划与展望**，本仓无高功率/矢量设备，无本地实测；文献均已核实（DOI/arXiv 可查）。

### 6.1 硬约束与动机

本台 SLM 为相位型 LCoS，相位调制依赖液晶层取向；高平均功率密度会造成热损伤，聚焦到 SLM 表面会叠加损伤阈值约束（独立振幅相位控制与双程几何讨论见 arXiv:2606.07821；LCoS 损伤机制综述见激光 2000 应用说明）。因此在当前相位掩膜路线上直接提高功率受限于 SLM 损伤阈值，**不能与迁移/反演路线共用同一功率档**。

### 6.2 代表性文献路线

| 路线 | 代表文献 | 机制 | 与本仓主线的接口 |
|---|---|---|---|
| 少模光纤放大器模式合成 | Lin 2021，Photonics Research 9(5) 856–864，DOI 10.1364/PRJ.412342；arXiv:2010.01551 | 相位型 SLM 在**输入端**自适应调整入射波前与偏振，再由少模光纤放大器做模式合成与功率扩展，可按需生成 LP 模、标量 OAM 模与圆柱矢量模，平均功率 >10 W、峰值功率 >11 kW | 关键在 SLM 只承担输入功率、不在高功率端，从而绕开 LCoS 损伤阈值；与本仓共享同一目标图案与指标口径 |
| 双程 SLM 几何 / 振幅+相位 | arXiv:2606.07821 | 单相位 SLM 双程或分束，独立控制振幅与相位，缓解高功率约束 | 与本仓单相位掩膜正交，可作替代前向 |
| 偏振（矢量）调控 | He 2023（eLight）、Ackermann 2023（Sci. Rep.） | SLM 相位 + 偏振元件合成矢量光束（径向/方位偏振等） | 目标从标量强度扩展到偏振分布，指标需新增偏振纯度 |

### 6.3 本仓对接方案（规划）

1. 先做**光瞳内门控与光斑尺寸可行性验证**（前置条件，当前最优路线的下一实验），确认 0 级搬移与目标尺度可达后，再考虑功率扩展。
2. 高功率矢量路线作为**并行硬件支线**：用少模光纤放大器模式合成替代 LCoS 相位板，目标定义与指标口径复用现有 `beam_metrics` 口径，新增偏振纯度与模式含量。
3. 与主线的共享层：同一套「离线修口径 → 窗口只采集 → 同曝光配对验收」流程可平移，但需按放大器非线性与模式耦合重做前向模型。
4. 风险：本仓无高功率/矢量设备，该支线仅作路线调研与规划；若立项，需先做器件可用性与损伤阈值摸底。

## 7. 下一步研究路线

- **近期（本仓当前）**：完成 §2 路线冻结后的设备窗口 A/B 配对验收；验证窗口化求解与同曝光配对差的加速收益（SLM 占用估计 248 s → 22.7 s 待实测）。
- **中期**：光瞳内门控与光斑尺寸可行性验证，是任何 target→phase 模型上机对比的前提；随后按 §5.3 的候选顺序做反演层可复现对照。
- **远期**：高功率矢量调控支线（§6）的器件摸底与立项评估，与迁移/反演主线共享指标口径。

## 8. 未决问题与风险

- 方向去相关未在实测中实现：direction_abba r2 中 E2–E3 实测余弦 −0.8437（设计值约 0），M2–E1 实测 −0.9917；实测有效秩约 2。
- direction_abba r2 的逐块对差（复算减在线）全部为 0，疑似两者取自同一来源，需核对后才能作为一致性证据。
- ab_session 的块数（11/19/27/11）与 STAGE_RECIPES（4/8/12/4）差异来源未定位。
- y 锚帧映射 +37 px 偏差未修。
- time-to-target 缺替代判据。
- flip_gray 的 windowsum 组全部 error，SLM 纯相位翻转速度无可用数据；settle 判据与 ROI 的关系未确认。
- pupil_b 闭环 EE 反降，不声称 EE 改善。
- 离轴大目标硬件对照（target_phase_offzero_20261211）为负结果：十字 ΔCV −0.0526，星形 ΔPearson −0.0029，联合胜出条件未满足。
- 几何适配已证伪（改善 0.62%）。

## 9. 口径与取代关系

- C1（Zernike 线性度 25/28 与 26/28）：判据不同，不互斥，引用时须注明判据。
- C2（闭环改善率）：按修复轮次递进，42.1% 为当前最佳，已取代 19.7% 与 10.2%。
- C3（噪声地板 0.00282 与 0.00040）：帧数与固定中心不同，各自注明测量条件，不互相比较。

## 10. 参考

- `docs/dev/_archive/forward_model_judgement_docs/unified_shaping_measurement_standard_20261201.md` §8
- `docs/slm/sota_integration_method_20261210.md`
- `docs/slm/slm_transfer_workflow.md`
- `report/shape_trials/transfer_speedup_analysis_20261202/transfer_speedup_analysis_20261202.md`
- `report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.md`
- `report/shape_trials/flip_gray_sweep_20261203/flip_gray_sweep_report_20261204.md`
- `report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.md`
- `docs/dev/next_experiment_plan_20261212.md`
- `docs/beam_shaping/papers/literature_survey.md`（25 篇核实文献总览与分类）
- `docs/beam_shaping/papers/beam_shaping_papers.md`（同模型同目标仿真基准）
- `report/shape_trials/target_phase_sota_20261210/SOTA_MODELS.md`（反演层候选与可复现对照）
