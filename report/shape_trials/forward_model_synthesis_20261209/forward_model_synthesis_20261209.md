# 正向预测模型综述与历史归因报告

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线（只读合并 report/shape_trials/ 下与正向预测模型相关的历史报告；未占用 SLM/CCD/激光，未采集、未回放设备）
> **说明**: 综合合并报告：由 37 份已物理删除的历史报告合并产出（人工综合撰写，无单一生成脚本）；原文件可经 git 历史追溯。
<!-- provenance:end -->

> **生成方式**: 人工综合撰写，无生成脚本；只读合并 `report/shape_trials/` 下与正向预测模型相关的历史报告。
> **运行环境**: 离线文档整理；未占用 SLM/CCD/激光，未采集、未回放物理设备。
> **范围说明**: 本报告不改写任何历史报告、不回改任何预注册/冻结阈值；历史报告中的旧口径仅在正文加注「已被后续实测取代」，原文不动。
> **阅读顺序**: 先讲清楚「现在」是什么状态、最优路线怎么走（第 1 节），再往下附全部历史调试记录与判据演化（第 2、5、6 节）。

---

## 摘要

本报告合并 `report/shape_trials/` 下与「正向预测模型」（physical forward / `FrozenDefocusForward` / `PhysicalForwardFit`，含后续 target→phase 深度模型）相关的全部历史报告，给出一个统一口径的现状判断与失败归因。

核心事实有四条。第一，正向预测模型是一条**参数可解释的确定性 2f 物理链路**，参数空间为低维模态结构（离焦 `d`、光轴原点、入射高斯振幅、Noll 5–11 像差、共享辐射参数），并非深度网络；它在「已见形状族」上离线精度良好（训练族 phase MAE 0.2835 rad、cosine 0.9185、EE_ROI 0.9344），但迁移到台架后出现数量级偏差（模型中位 CV 0.10–0.15 对实测 0.58–1.24；模型 EE_ROI 0.099–0.126 对实测 0.261–0.320；`target_pearson` 排序一致性仅 9/28，低于随机）。

第二，方向门禁（`gradient_usable`）在 run1 至 run8 的每一轮都判负，但**判负主因从「观测噪声不足（`diff_snr<6`）」迁移为「模型响应偏差（β 越界 + E2/E3 cosine<0.8）」**：run8 现场复采已把 SNR 与参考漂移两项推到通过（E1 低幅 cosine 0.83–0.91、`diff_snr` 7.6–12.7、漂移 0.579 设计 px），唯独 β 点估计 2.09–2.64（约为设计预测的 2.1–2.6 倍）越界、E2 cosine 0.618–0.739、E3 cosine 0.071–0.255 均不足 0.8。这属于模型对幅值与方向的响应偏差，不是曝光或观测问题。

第三，run3（0.08 ms）/run4（0.09 ms）/run5（0.10 ms，未执行）的曝光档对比证明：**能靠曝光改善的判据（SNR）在 0.08–0.09 ms 已满足，继续升曝光不再改善 β 与方向余弦；不能靠曝光改善的判据（β 越界、E2/E3 cosine 不足）在 run3/run4 结构完全一致**。run5 未执行——其预计峰值约 3754 counts 已达安全线 3890.25 的 96.5%，只把光斑推向饱和、无边际收益。

第四，历史口径勘误：早期「约 90% 窗口能量 / 7.50 counts 常数台基」不可复现，**实测台基占比为 65.5%**（221×221=48841 px 采样窗、暗场中值 15 counts）；以此为分母差异导致的 EE/CV 判负是**口径伪触发**，不是成形失败的唯一原因。

当前最优路线（2026-12-11 修订）：**前向重标定三项修正（PSF σ 分离、光瞳门控几何、曝光归一化）与模型侧三项修正（β 超响应、E2/E3 方向编码、模板失配）均已落地并有单测钉住**；差距根因定位为光瞳门控缺失（相位作用于整块面板而实测仅在受照光瞳内调制）。**原点对齐已验证**：以全幅平场峰位对齐前向后，star 在 R180/R220/R262 的反演联合判定由全 False 转为全 True。**机上公平对照为证伪性结果**——留出形状上无联合胜者（十字反演联合胜、星形混合），不得把离线增益写成机上整体提升。设备恢复后顺序：S2a 遮挡扫描裁定受照光瞳半径 → 门控采集（预注册：留出形状外围 Pearson 中位 ≥0.15 且较无门控基线提升 ≥0.5，≥80 帧）→ 闭环可微优化三路对照 → 同日 E1/E2/E3 复验（冻结判据不退）。在此之前，transfer 基线仍是唯一台架验证过的路线。

---

## 1. 当前状态与最优路线（现状优先）

### 1.1 正向预测模型是什么、物理约定

正向预测模型是一个**可微物理预测器**，输入 SLM 相位、输出相机侧远场强度。它拟合的物理量固定为：离焦 `d`（屈光度）、光轴原点、入射高斯振幅、Noll 5–11 像差、共享辐射参数（增益/背景）；**不是带 Dropout 的深度网络**（`report/shape_trials/transfer_uncertainty/transfer_uncertainty_20261104.md` §对象与实验边界）。

几条贯穿全线的物理/工程约定：

| 约定 | 取值 / 形式 | 出处 |
|---|---|---|
| SLM | Santec SLM-200，1920×1200，8 µm 像元，1064 nm 下 2π = 993 灰度 | `report/shape_trials/physical_refine/forward_model_transfer_plan_20261104.md` §1 |
| CCD | Daheng MER2-507，2592×1944，2.2 µm 像元；run8 台架回读为 2× bin 的 1296×972 | 同上；`.../run8_e1e2e3_20261207/` |
| 模型控制网格 / FFT / 积分 | 128² 控制网格、1024² FFT、3×3 亚像元积分 | `transfer_uncertainty_20261104.md` |
| 辐射模型 | `g·optical + b + bias_counts/exposure_ms`，把「光学加性背景」与「与曝光无关的电子偏置」分开 | `report/shape_trials/cold_start/cv_diagnosis_20261026.md` |
| 衍射尺度 | 以实测平场 FWHM 为基准（约 16×13~14 CCD px、2.2 µm/px，即 ~35×29–31 µm），**不由假设焦距反推** | `.../bench_forward_calib_20261208/`；`.../target_phase_readiness_20261208/` |
| 极性约定 | `phase_sign=+1`（历史）vs `−1`（硬件实测）；`+1` 作用域连同载波/倾斜一起取反，与硬件不一致，未解决 | `report/shape_trials/forward_model_polarity/forward_model_polarity_20261107.md` |
| 低频结构自由度 | 模型补入 `lowfreq_gain` / `lowfreq_sigma_panel_px`（σ=12 panel px），修正族间 CV 系统性错判 | `report/shape_trials/lowfreq_structure_refit_20261203.md` |

**拟合与验证指标口径**（三段式，`../../../../../../../../device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md` §4.1）：

- **A 图像项（像不像）**：Pearson `correlation`（声明掩膜）、`relative_l2`、`masked_cv`（掩膜内 std/mean）、`masked_energy_fraction`。
- **B 差分项（能不能用来做梯度）**：同方向同幅值的 ± 扰动差分，`diff_cosine ≥ 0.8`、`β ∈ [0.75, 1.25]`、`diff_snr ≥ 6`、两块一致性。
- **C 能量项（有没有骗过判据）**：掩膜净能量（命名分母）、无饱和、参考漂移在预注册容限内。
- **噪声分辨门**（独立、不可换算）：`relative_l2` 变化 0.20、`correlation` 0.5、相对强度变化 2×10⁻³。

> 约定：A 通过只说明外观相似；**B 未通过的方向不得用于大步梯度更新**；C 未通过时 A/B 的改善不得写成效率提升（`../../../../../../../../device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md` §4.1）。

### 1.2 当前已确立的事实

1. **模型在已见族离线可信、跨族泛化差**：训练族 phase MAE 0.2835 rad / cosine 0.9185，留出族（cross/checker）MAE 0.8932 rad / cosine 0.5224（`report/shape_trials/target_phase_model_20261208/target_phase_model_20261208.md` §结果）。留出族远场 EE_ROI 仍有 0.9154，说明模型学到的是「训练族的远场能量集中模式」而非可迁移相位映射（同上；`.../target_phase_bench_synthesis_20261209/` 摘要）。
2. **模型对台架的绝对偏差是系统性的**：模型 CV 乐观约一个数量级、EE_ROI 系统性低估（数值见第 3.1 节），`target_pearson` 排序一致性 9/28 低于随机（`.../pilot_multishape_20261128/`；`.../closed_loop_algorithm_offline_20261208T113203Z/` §2 第 4 项）。
3. **光路可辨识性上限不因探针设计而改变**：结构化 ±Zernike 探针把设计 Gram 条件数压到 1.0（随机对照 4.05），但远场 2f 交叉耦合使逐模 peak/leakage 落在 0.69–0.88（低于 2.0 辨识地板），交叉响应矩阵条件数 17425 —— 探针设计的价值在「逐模可归因的 Jacobian 测量」，不在原始恢复精度（`report/shape_trials/physical_refine/forward_model_transfer_20261107.md`）。
4. **方向门禁已冻结、且从未被回改**：六项阈值在 `direction_amplitude_abba_20261201`（2026-12-01）预注册冻结，逐字复现于 run1–run8，无一轮改阈值（详见第 5.1 节）。
5. **台基口径已勘误**：实测为 65.5%，旧的「89.9% / 7.50 counts」不可复现（详见第 5.4 节）。
6. **前向重标定三项修正已落地并有单测钉住**（2026-12-10）：PSF 存储口径与实际 σ 分离（存储 σ 4.33 px → 实际 σ 2.17 px，修正目标 σ≈12–14 CCD px）、光瞳门控几何加载、曝光归一化。落地后模型 EE_ROI 由 0.100–0.126 修正至 0.041–0.073，实测 0.260–0.320；跨曝光归一化比 0.8007 判 warn（约 20% 系统偏差，首要影响 diff_snr）（`report/shape_trials/forward_recalib_apply_20261210/`）。
7. **差距根因定位为光瞳门控缺失**（2026-12-10）：检查点相位作用于整块 1920×1200 面板，而实测受照光瞳仅占 R=262 内（约 9.36% 面板面积），光瞳外约 42% 面积的光不被调制、留在 0 级，是模型-实测绝对偏差（CV 一个数量级、EE_ROI 低估）的主导物理原因（`report/shape_trials/forward_model_gap_rootcause_20261210/`）。
8. **原点对齐修复 star 反演失败**（2026-12-11）：检查点原点 (1224.57, 1102.68) 与本会话全幅平场峰位 (1234, 1107) 相差约 (9.4, 4.3) CCD px。以 flat_peak 峰位对齐前向后，star 在 R180/R220/R262 三个半径的反演联合判定由 checkpoint 原点的全 False 转为全 True；cross 在两种原点下均胜（`report/shape_trials/target_phase_origin_inversion_20261211/`）。
9. **机上公平对照为证伪性结果**（2026-12-10）：同批采集的留出形状上，反演对 transfer 无联合胜者——十字反演三项联合胜，星形仅 EE 升高、CV 与 Pearson 均劣，判混合；多半径机上交错重复的联合裁定序列为 `transfer_wins_joint, mixed, mixed, inverted_wins_joint, inverted_wins_joint, mixed`（`report/shape_trials/target_phase_bench_verify_20261210/`；`.../target_phase_direction_v2_20261210/`）。
10. **离线 SOTA 基准**（2026-12-10）：相对 transfer 基线，5/6 格联合胜（R262/star EE 低 0.0043 不判胜）；相对既有反演无任何一格三指标同时超越（`report/shape_trials/offline_sota_bench_20261210/`）。
11. **离线稳健性扫描**（2026-12-11）：cross 半径扫描 10/10 全胜；star 7/10 胜（R180/R220/R262 处 EE 下降），R487 薄边际不跨半径稳健（`report/shape_trials/target_phase_robustness_scan_20261211/`）。

### 1.3 当前阻塞与失败定位

- **方向门禁从未放行**：run1 至 run8 每一轮 `gradient_usable=false` / `gradient_usable_directions=[]`；最近一轮（run8 现场 r3）唯一通过的是 E1 低幅方向的部分指标，E2/E3 仍因 cosine <0.8 判负（`.../run8_e1e2e3_deviceverify_20261208/run8_e1e2e3_deviceverify_判读报告.md` §3–§4）。同日 E1/E2/E3 复验（约 38.8 min、264 探针）待设备恢复后执行。
- **判负由模型响应偏差主导**：β 越界（run8 E1 β 2.09–2.64，约为设计预测的 2.1–2.6 倍）与 E2/E3 cosine 不足，属模型对幅值与方向的响应偏差，非曝光或观测（详见第 3 节）。模型侧三项修正（β 超响应、E2/E3 方向编码、模板失配）已在车道 B 落地（commit 269d3d2d，分支 `lane-forward-recalib-20261210`），待机上复验确认。
- **光瞳半径仍未裁定**：s2b3 遮挡扫描下降沿未收敛（`FALLING_EDGE_UNCONVERGED`，R99 中位 166 px、分歧 921 px），s2b2 已停止；历史 R=262 @ (1050,712.5) 被推翻为受照边界，仅作离焦拟合参数。决策文件 `mode: panel`、`radius_status: unresolved`，即暂不裁切、不施加光瞳门控（`data/debug/pupil_geometry/20261211/pupil_geometry_decision.json`）。
- **上机采集物理阻塞**：SLM #1 `SLM_Ctrl_Open` 返回 −10002（USB 设备未找到），全量 PNP 枚举仅 7 个 USB 设备、零 Santec/SLM/FTDI，串口枚举为空，属物理层故障，须操作员复位（断电重上电→换 USB 口→等枚举→只读面板状态验证指纹），代理不得自行重试 open（硬件纪律）。
- **训练数据不足以训 target→phase**：唯一带目标掩膜的真实数据只有 8 组 pilot 采集；run8 的 86 样本只有相位+窗口帧、无目标（`.../target_phase_readiness_20261208/`）。Stage3 多形状采集（48 帧，6 形状 × 8 幅值，留出 star/cross/annular）已完成，为闭环可微优化提供新数据（`data/capture/multishape_20261210/`）。
- **前向原点改动待提交**：原点对齐改动（`FrozenDefocusForward` 支持 `reference_frame`/`align_reference_frame`）离线验证通过（py_compile exit 0、173 passed、pilot n=6 Pearson −0.0249→0.4813），尚未提交。

### 1.4 最优路线

路线在 2026-12-10/12-11 证据基础上修订为**前向重标定已落地 → 模型侧修正已落地 → 原点对齐已验证 → 机上门控采集与闭环优化待设备恢复**：

1. **前向重标定三项修正已落地**（2026-12-10）：PSF σ 存储/实际分离、光瞳门控几何加载、曝光归一化已进入代码路径并有单测钉住。效果：模型 EE_ROI 由 0.100–0.126 修正至 0.041–0.073（实测 0.260–0.320），跨曝光比 0.8007 判 warn（约 20% 系统偏差，首要影响 diff_snr）。差距根因确认为光瞳门控缺失——检查点相位作用于整块面板而实测仅在受照光瞳内调制（`.../forward_recalib_apply_20261210/`；`.../forward_model_gap_rootcause_20261210/`）。
2. **模型侧修正已落地**（2026-12-10，车道 B）：β 超响应根因、E2/E3 方向编码/模板失配修正，commit 269d3d2d（分支 `lane-forward-recalib-20261210`），lead 独立复跑定向测试 173 passed。
3. **原点对齐已验证**（2026-12-11）：`FrozenDefocusForward` 支持 `reference_frame`/`align_reference_frame`；以全幅平场峰位对齐后，star 在 R180/R220/R262 的反演联合判定由全 False 转为全 True，pilot n=6 Pearson −0.0249→0.4813。原点对齐应作为部署前向默认设定（`.../target_phase_origin_inversion_20261211/`；`data/debug/forward_origin_20261211/verification.json`）。
4. **机上证据为证伪性，无联合胜者**（2026-12-10）：同批留出形状上，十字反演联合胜、星形混合；多半径交错重复裁定序列 `transfer_wins_joint, mixed, mixed, inverted_wins_joint, inverted_wins_joint, mixed`。离线 SOTA 基准相对 transfer 5/6 格联合胜、相对既有反演无任何一格三指标同时超越。**不得把单项目或离线增益写成机上整体提升**（`.../target_phase_bench_verify_20261210/`；`.../target_phase_direction_v2_20261210/`；`.../offline_sota_bench_20261210/`）。
5. **光瞳门控采集预注册**（2026-12-11）：主判据为留出形状外围 Pearson 中位 ≥0.15 且较无门控基线提升 ≥0.5；≥80 帧，采集阶段不加相位门控、写全口径相位，门控是离线分析选项（`.../forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md`）。
6. **设备恢复后顺序**（硬件逐次人工放行）：
   - S2a 遮挡扫描裁定受照光瞳半径 R（`scripts/slm/hwverify_s2a_pupil_knee_20261209.py`），resolved 后同窗口接 Stage3 多形状多相位采集（≥6 形状 × 每形状 ≥8 相位 ≈ ≥48 组）。
   - 闭环可微优化三路对照（transfer / checkpoint / 原点对齐反演，用留出形状 star/cross/annular）。
   - 同日 E1/E2/E3 判据复验（约 38.8 min、264 探针），冻结判据不退（β∈[0.75,1.25]、cosine≥0.8、diff_snr≥6、参考漂移≤1 px、饱和=0）。
7. **在 transfer 基线与 target→phase 之间保持纪律**：transfer 基线仍是唯一台架验证过的路线；target→phase 模型在（a）前向重标定 +（b）光瞳门控采集两步完成前，不得宣称上机性能提升（`.../target_phase_bench_synthesis_20261209/` 摘要有「无机上性能提升声明」）。

---

## 2. 历史技术演进与实验范畴

正向模型相关报告横跨 2026-10-26 至 2026-12-09，构成「冷启动 → 曝光偏置诊断 → 全局/局部可微 → 少样本迁移 → 结构化探针/极性/观测链精化 → 低频结构重拟合 → PILOT 台架代理 → 方向门禁 E1 多轮 → target→phase 深度模型与台架采集」的递进链。按实验范畴，可分为**离线仿真/拟合**与**台架实测**两大类，二者不可互换判据。

### 2.1 冷启动与曝光偏置诊断（2026-10-26）

- **冷启动**（`report/shape_trials/cold_start/cold_start_20261026.md`）：无历史权重、无历史目标相位，标称高斯振幅、零像差，所有配置记 `gs_iterations=0`。拟合轨迹训练损失 0.255154→0.122829、验证相关 0.847120→0.904579、验证 CV 绝对误差 0.695836→0.643443；但继续到 160 次后相关升到 0.912735 而 CV 误差反增到 0.899475。确立「模型损失下降不等于物理改善」。
- **曝光偏置诊断**（`report/shape_trials/cold_start/cv_diagnosis_20261026.md`）：把辐射模型改为 `g·optical + b + bias_counts/exposure_ms` 后，固定光学参数的对照显示验证 CV 绝对误差 0.643443→0.348742（iter 65）、0.899475→0.266393（iter 160）；8 组独立整形相位核心 CV 平均绝对误差 0.395719→0.331031。但同时提醒「整体窗口 CV 改善不保证最终整形核心预测改善」。

### 2.2 全局 → 局部可微的转向（2026-11-01 至 2026-11-03）

- **超视场泛化纯仿真**（`report/shape_trials/fov_generalization/fov_generalization_20261101.md`）：器件=带像差/粗糙度的 Sim2f，模型=同几何无误差 Sim2f，两独立对象，**不含任何实验测量**。确认门 `confirm_l1` 比值在 96×96 窗为 1.751/1.761（拒绝），64×64 窗为 0.260（接受）；核心教训是「窗内残差不是验收标准，必须用独立测量做分支选择」。
- **观测链/零级标定**（`report/shape_trials/physical_refine/physical_refine_results_20261102.md`）：顺序测量层标定后验证 NCC 0.910458→0.914180、`psf_sigma_px=1.277884`、相干零级 `eta=0.077239`；并指出旧生产 NCC≈0.27 是「探测器光度 + `pred>0` 支持域」造成的评分假象。
- **局部一阶响应模型**（`report/shape_trials/local_forward/local_forward_20261103.md`）：放弃全局 FFT 物理预测，改用实测标定的局部一阶响应 `I(c)=clamp(I0+Σ J_k c_k,0)`（27 个二维余弦相位模式、总阶数≤6、无 piston，每模式 ±0.25 rad 中心差分辨识 `J_k`）。5 组均值 objective 1.178754→0.999736（改善 15.19%）、EE 0.526416→0.599921、NCC 0.305311→0.400656；NCC 仅约 0.40，不外推到任意形状。

### 2.3 迁移、结构化探针、极性与观测链精化（2026-11-04 至 2026-11-07）

- **少样本物理参数迁移**（`report/shape_trials/transfer_uncertainty/transfer_uncertainty_20261104.md`）：理想 2f 起点用 12 条实测训练命令拟合后，8 条独立测试形状相对 L2 从 0.67259 降至 0.45920（−31.73%）；历史热启动基线 0.45039；+4 主动采样 0.44361（−1.51%）、+4 随机 0.44582。主动 vs 随机配对区间跨零，**不支持主动选样有可靠优势**；残留形状误差约 0.44，模型仍需改进。
- **issue #229 结构化探针实施**（`report/shape_trials/physical_refine/forward_model_transfer_20261107.md`）：`zernike_block` 第三档（梯度掩码 + 0.5 rad 块 L2）+ 结构化 ±Zernike 探针 + 块间在线回灌。设计 Gram 条件数 1.0（随机 4.05），但远场交叉耦合 peak/leakage 0.69–0.88、条件数 17425 ⇒ 探针设计不改变光学可辨识性上限。
- **极性核查**（`report/shape_trials/forward_model_polarity/forward_model_polarity_20261107.md`）：`phase_sign` 由 +1 改 −1 后，单模屏方向中位相关由 −0.459 翻正到 +0.459（0/42→42/42），但单对 ≥0.50 只从 0/42 到 17/42、全局平移最优 +0.481，均未过 ≥0.50 门禁；且 U/C 全帧相关 M1 由 +1 的 0.851 降到 −1 的 0.637，出现自洽性矛盾 ⇒ 极性缺陷未真正修好，作用域（含载波/倾斜）与硬件不一致。
- **观测链精化规划**（`report/shape_trials/measured_forward_refine_20261107/measured_forward_refine_20261107.md`）：亚像素 2D 配准「支持进入实现」；实测 PSF 有信号但不稳健；增益场 ill-conditioned 不支持；LUT 数据不足；加性背景不可辨识。

### 2.4 锚定/迁移计划与低频结构重拟合（2026-11 中旬 至 2026-12-03）

- **物理迁移实施计划**（`report/shape_trials/physical_refine/forward_model_transfer_plan_20261104.md`）为 #229 给出 P0–P6 阶段、探针族与在线回灌门。
- **M3 锚定与迁移**（`report/shape_trials/anchored_m3_20261116/anchored_m3_20261116.md`、`.../fresh_checkpoint_direction_gate_20261118/`、`.../transfer_geometry_adaptation_20261124.md`、`.../transfer_psf_adaptation_20261124.md`、`.../physical_refine/transfer_mil_hardware_plan_20261118.md`）：`transfer_mil_hardware_plan_20261118` 的重拟合把验证 corr 0.7175→0.8193、relative_l2 0.6963→0.5174、CV 1.0518→0.5114。
- **低频结构自由度重拟合**（`report/shape_trials/lowfreq_structure_refit_20261203.md`）：起点 `delivery1920` 在 12 探针验证集 corr 0.7665 / rel_l2 0.6447（双失败，门槛 corr≥0.90、rel_l2≤0.50）；补低频结构自由度（σ=12 panel px）重拟合后 **corr 0.9384 ≥0.90、rel_l2 0.3283 ≤0.50 双门通过**，12 探针 CV 比族间一致区间 [0.818,1.116]、族均值 spread≈0.10（原约 0.5）。

### 2.5 PILOT 台架代理（2026-11-28）

`report/shape_trials/pilot_multishape_20261128/pilot_multishape_20261128.md`：4 形状 × 2 块 × 5 步，曝光固定 0.2 ms，零饱和，8 条接受记录全部 `model_only`。相机层峰值 2311–2762/4095（56.4–67.4% FS），`clipped_px=0`。

冻结前向 vs 实测（final 帧）暴露系统性偏差：

| 形状 | target_pearson 实测 | cv 模型 / 实测 | EE_ROI 模型 / 实测 |
|---|---:|---:|---:|
| 方框 | 0.563 | 0.139 / 1.240 | 0.124 / 0.320 |
| 三角 | 0.746 | 0.098 / 0.674 | 0.103 / 0.281 |
| 圆 | 0.646 | 0.124 / 1.007 | 0.116 / 0.310 |
| 星 | 0.749 | 0.153 / 0.624 | 0.099 / 0.261 |

结论：模型 CV 乐观约一个数量级（0.10–0.15 对 0.58–1.24），EE_ROI 系统性低估（0.099–0.124 对 0.261–0.320），图像域相关 0.595–0.822。这一批是「真实数据上正向代理失配」的第一手证据，也是后续 target_phase 报告反复引用的锚。

### 2.6 方向门禁 E1 多轮与 run1–run8（2026-12-01 至 2026-12-08）

`report/shape_trials/direction_amplitude_abba_20261201/`（run1–run4 子报告）、`.../forward_model_review_20261201/`、`.../run7_e1_analysis_20261207/`、`.../run8_e1e2e3_20261207/`（首轮 + bin 尺度重跑）、`.../run8_e1e2e3_deviceverify_20261208/`、`.../nuisance_recapture_20261208/c2_vs_run8_diff_attribution.md`：这是一条围绕 E1（0.030689 rad）、E2（0.062122 rad）、E3（0.077916 rad）三方向 ± 扰动 ABBA 的判据验证线，逐轮详细数值见第 5.2 节，曝光档对比见第 5.3 节。

### 2.7 target→phase 深度模型与台架采集（2026-12-08 至 2026-12-09）

- **深度模型**（`report/shape_trials/target_phase_model_20261208/target_phase_model_20261208.md`）：`FourierGSNet`，10 层 unrolled FFT，base_channels 32，参数 7,344,650，grid 64；训练族 square/circle/gaussian/ring、留出 cross/checker。训练族 phase MAE 0.2835 rad / cosine 0.9185 / far_corr 0.9979 / EE_ROI 0.9344；留出族 phase MAE 0.8932 rad / cosine 0.5224 / far_corr 0.9594 / EE_ROI 0.9154。
- **可验性审计**（`report/shape_trials/target_phase_readiness_20261208/target_phase_readiness_20261208.md`）：三环阻塞——数据不足、代理失真、验收阈值不可达（PSF FWHM 物理上限使 EE 对 4 形状全不可达、pearson 三角与星不可达）。
- **台架采集**（`report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md`）：non-evidence；第 20 帧 `square_seed_zero` 同触 `ee_roi_lt_0.5`（0.3113）与 `core_cv_gt_1.5`（2.244）；相位确实到达远场（逐像素帧差 max|Δ|=1770、峰值 3932→2219），但形状类指标几乎不动。
- **台架-离线综合**（`report/shape_trials/target_phase_bench_synthesis_20261209/target_phase_bench_synthesis_20261209.md`）：合并离线模型、冻结前向重标定、光瞳二义复核与幅度门控证伪三条线。
- **幅度门控证伪**（`report/shape_trials/amplitude_gate_recalib_20261208/amplitude_gate_recalib_20261208.md`）：模型台基能量占比 0.899→0.943（反升），整窗 Pearson 0.652 < legacy 0.783、排序 9/28 < 相位门控 21/28 ⇒ 幅度门控不能修正台架失配。

---

## 3. 失败归因与瓶颈分析

按「模型本身 / 观测噪声 / 不可控外因」三类拆分，结论是**判负由模型响应偏差主导**。

### 3.1 模型本身的响应偏差（主导）

1. **β 超响应**：run8 现场 r3 E1 低幅 β 点估计 2.09–2.64（95% CI 整体越界），约为设计预测幅度的 2.1–2.6 倍（`.../run8_e1e2e3_deviceverify_20261208/run8_e1e2e3_deviceverify_判读报告.md` §3）。run3/run4 则是 β 反向越下界（E1 序列 0.930→0.419→0.239 与 1.146→0.527→0.287）（`.../forward_model_review_20261201/forward_model_review_20261201.md` §4 F04/P0）。两批方向相反，说明模型对幅值的响应标度在台架上系统性失配。
2. **E2/E3 方向余弦不足**：run3 E2 cosine 0.751–0.830（多数不足）、E3 0.418–0.647；run4 E2 0.705–0.763、E3 0.342–0.557；run8 r3 E2 逐块对模板 0.618–0.739、E3 0.071–0.255（同上两源）。这是方向编码/基与实测远场不匹配，属模型侧。
3. **绝对指标数量级偏差**：PILOT 上模型 CV 0.10–0.15 对实测 0.58–1.24、EE_ROI 0.099–0.124 对 0.261–0.320（第 2.5 节表）；`target_pearson` 排序一致性 9/28 低于随机（`.../closed_loop_algorithm_offline_20261208T113203Z/` §2 第 4 项）。
4. **可辨识性上限不随探针设计改变**：peak/leakage 0.69–0.88（<2.0 地板）、交叉响应条件数 17425（`.../physical_refine/forward_model_transfer_20261107.md`）。
5. **极性/台基失配**：U/C 全帧相关 +1(0.851)→−1(0.637) 的自洽性矛盾（`.../forward_model_polarity_20261107/`）；模型台基能量占比 0.899→0.943（幅度门控实验，`.../amplitude_gate_recalib_20261208/`）。

### 3.2 观测噪声（加帧可解的下限）

1. **`diff_snr<6` 可在补帧后覆盖**：run7 失败主因是 `diff_snr` 全线 <6（最小 2.2210，`.../run7_e1_analysis_20261207/` §4）；run8 按块补帧后多数 ≥6（bin 重跑最小 3.94）（`.../run8_e1e2e3_20261207/run8_e1e2e3_判读报告_bin尺度重跑.md`）。补帧需求 `n_target = n_now × (SNR_target/SNR_now)²`，run7 归因给约 3.32× 下限余量。**但补帧只保证噪声下限被覆盖，不保证 cosine/β/漂移过线**（`.../run8_e1e2e3_20261207/run8_e1e2e3_判读报告.md` §6）。
2. **测量口径污染（非物理但影响观测量）**：12-bit 帧中值暗偏置 14.0/4095（暗场记录偏置约 15 counts、σ≈0.9；`report/shape_trials/dark_frame_record_20261119.md`），光斑能量仅占全帧 4.4%；旧门禁全幅加权质心落在取景框中心 (647.19,486.00) 而非真实光斑 (615.13,551.79)，1 px 平移只读出 0.0136 px（稀释约 73×），修正后 0.9900 px（`.../closed_loop_algorithm_offline_20261208T113203Z/` §4.3）。

### 3.3 不可控外因

1. **参考漂移（机械稳定性）**：run1 1.07–1.30 px、run7 1.07 px、run8 首轮 1.1123 px、run8 bin 重跑 1.950 设计 px，直到 run8 现场 r3 才降到 0.579 设计 px 首次通过（各轮源见第 5.2 节）。
2. **疑似 L2 体制改变（上报硬件排查）**：run8 首轮 18/18 块 `template_mismatch`，根因判为工具/成像尺度失配（模板 2592×1944 → 回读 1296×972，光斑 (1228,1102)→(614,551)）（`.../run8_e1e2e3_20261207/run8_e1e2e3_判读报告.md` §3–§5）。
3. **C2 vs run8 差异未定量归因**：C2 窗口峰值约 run8 的 1.90 倍、整帧总计数比约 1.006、run8 漂移 1.95 设计 px，「原因未定，光路/焦斑状态变化仅为候选」（`.../nuisance_recapture_20261208/c2_vs_run8_diff_attribution.md` §7）。
4. **设备/光瞳**：现场 `SLM_Ctrl_Open` 返回 −10002（USB 物理不可达）；受照光瞳 R 存在约 2.9 倍口径二义（90 px vs 262–270 px），12-08 两扫 `floor_rel` 0.918–0.953、无清晰下降结构（`.../bench_forward_calib_20261208/` §光瞳重算）；光瞳外约 42% 面积的光未调制、留在 0 级。

### 3.4 定位：判负由模型响应偏差主导

此前（run1/run2、run7）判负可归因于观测噪声（`diff_snr<6`）与参考漂移；到 run8 现场 r3，**SNR 与漂移两项已通过**（E1 低幅 cosine 0.83–0.91、`diff_snr` 7.6–12.7、漂移 0.579 设计 px），剩余判负项稳定收敛为「β 越界 + E2/E3 cosine 不足」。这两项在 run3/run4 结构一致、在 run8 可重复但方向与预测不符（`run8_e1e2e3_deviceverify_判读报告.md` §3.3「存在可重复但与预测方向不符的响应，排除噪声」）。因此**判负由模型对幅值与方向的响应偏差主导，而非曝光或观测**。这一结论直接决定了 run5 不执行、以及不通过改测量层「修好」的纪律（见第 5.3 节与第 1.4 节）。

---

## 4. 术语替换对照表

本表列出历史报告中**含义模糊或已被勘误**的用语，给出原词、原义（含出处）、本报告统一替换表述与替换理由。历史报告原文不改；本报告正文一律使用「替换表述」列。

| 原词 | 原义（出处） | 替换为 | 替换理由 |
|---|---|---|---|
| 「膝点」 | 遮挡/径向剖面定位受照盘半径 R 的比喻式定位点。原文：「R 改用台架车道遮挡膝点（占位待值…）」（`report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md` 行 283）；判定脚本定义「膝点 = 50% 下降点 + 一阶差分最大点」（`scripts/slm/hwverify_s2a_pupil_knee_20261209.py` 行 19） | **「E(r)/E(0) 降至 50% 的半径」**（主口径）；**「一阶差分峰值」**作平行交叉核对描述（该峰值随网格离散偏小，仅作核对） | 「膝点」是比喻词、无唯一定义；50% 下降点有可复算的定量定义；一阶差分峰值只能作核对，不能当主判据 |
| 「平台」 | 三个不同对象共用一词：(a) 饱和/满量程区段（如 `.../hw_gs_square_scans_20261023.md` 峰值判据「在一段 D 上饱和」）；(b) 目标函数/得分进入平缓区段（如 `.../dual_optimization/experiment_plan_20261027.md`「趋于平台」、`.../defocus_differentiable/diffopt_efficiency_20261108.md`「进入平台」）；(c) 归一化径向剖面「先平后降」形态（如 `.../bench_forward_calib_20261208.md` 行 42「无清晰平台后下落结构」） | 分场景替换：**「满量程饱和区段」／「目标函数进入平缓区段（迭代增益趋零）」／「径向剖面未见先平后降结构」** | 「平台」一词多义，指饱和、优化停滞、剖面形态三种互不相同的现象；不区分会造成判据串用 |
| 「拟合度」 | 泛指「拟合好坏」，未指明是 R²、Pearson 还是 relative_l2。示例（不在 shape_trials 内）：「U-Net 的 +0.8997 买的是更高的拟合度」（`report/zernike_phase2amp/zernike_amp_report/report.md` 行 314）；`report/slm/daily/daily_2026-09-15.md` 行 51「拟合度量 R² = 0.9397」（经核查 shape_trials 下无此词） | 按实际指标具名：**「验证集相关系数」／「验证集相对 L2」／「R²」** | 「拟合度」不指明具体指标，易与下游判据（correlation/relative_l2）混用；本报告一律具名 |
| 「台基占比 89.9% / 7.50」 | 早期口径：窗口约 90% 能量为 7.50 counts 常数台基（`report/shape_trials/forward_recalib_20261208/forward_recalib_20261208.md` 行 19–27，旧口径 EE_ROI 0.110） | **实测台基占比 = 65.5%**（221×221=48841 px 采样窗、暗场中值 15 counts；`.../target_phase_bench_capture_20261209/` 行 421） | 7.50 counts / 89.9% 在新数据上复现不出；65.5% 为可复算实测值，旧值标注为已被取代、不作判据 |

补充（工程自定义术语，非歧义词，仅登记以免误读）：

| 术语 | 含义 |
|---|---|
| 梯度可用性门 / `gradient_usable` | 方向门禁六项全过才置 `true`；否则该方向不得用于大步梯度更新 |
| 亚线性压缩 | 实测差分随幅值增长远慢于线性预测（`direction_amplitude_abba_20261201` 摘要） |
| 判负结构 | 一组固定判据项（β、E2/E3 cosine 等）在相邻轮次呈现同样的不通过模式 |
| 设计 px vs 原生 px | 判读窗口折算到冻结设计尺度 vs 相机原生（bin）像素；两者按固定倍数换算，不可混用 |
| `raw_frozen` / `diagnostic_only` | 冻结判据读数（唯一验收依据） vs 补偿/归因读数（仅诊断） |

---

## 5. 调试历史与判据演化

### 5.1 方向门禁六项阈值与预注册

**冻结阈值（六项，逐轮逐字一致）**：

| 判据 | 门限 | 出处/说明 |
|---|---|---|
| `diff_snr` | ≥ 6.0 | `scripts/slm/direction_abba_analysis_20261201.py::TARGET_SNR = 6.0` |
| `cosine`（vs predicted） | ≥ 0.8 | E1 新增预注册 |
| `β` | ∈ [0.75, 1.25] | E1 新增预注册 |
| 两块一致性 | `two_block_cosine ≥ 0.8` 且 `two_block_rms_ratio ∈ [0.7, 1.4]` | E1 新增预注册 |
| 饱和 | `saturated_fraction = 0.0` | E1 新增预注册 |
| 参考漂移 | 质心位移 ≤ 1.0 px | E1 新增预注册 |

- **首次预注册冻结**：`report/shape_trials/direction_amplitude_abba_20261201/direction_amplitude_abba_20261201.md` §2.3（2026-12-01）原文「以下判据预注册冻结，不按数据回头调」；任一项不过 → `gradient_usable=false` 并附中文 `reasons`；幅值超出 `amp_bounds_rad=[0.03,0.10]` 打 `outside_verified_range`，仅描述、不进判定。
- **不回溯本批**：该组门不回套 2026-12-01 批次（该批 E1 `β=1.375`、E2 `cos=0.724`，若套用会双双判负）；正因如此才需要 E1 的幅值扫描，而非改写阈值（`../../../../../../../../device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md` §4.1）。
- **β 三态（非改阈值）**：run7 增补 β 解析 95% CI 三态（`inside`/`low_confidence`/`outside`）：`diff_snr<6` 的块一律「低置信，待加帧、不判负」，只有 CI 整体落在 [0.75,1.25] 外才高置信判负（`report/shape_trials/run7_e1_analysis_20261207/run7_e1_analysis_20261207.md` §3）。
- **建议版非标准**：`forward_model_review_20261201` §4 的 F01–F05 验收条件标为「下一阶段建议标准，应在新数据采集前冻结」，并非已通过的实验标准。
- **禁止事后放宽**：`.../closed_loop_algorithm_offline_20261208T113203Z/` §1 与 `../../../../../../../../device-calibration/logs/archive/nuisance_prereg_20261208.md` §7 均明令「禁止事后放宽阈值或以补偿值做历史改判」。

### 5.2 逐轮演化（run1 → run8）

| 轮 | 日期 | 曝光 | E1 β 序列（0.030→0.060→0.090 rad） | E1 cosine | `diff_snr` 最小 | 参考漂移 | E2/E3 cosine | 判定 |
|---|---|---|---:|---:|---:|---:|---|---|
| run1 | 2026-12-01 | 自适应 0.141/0.074/0.066 ms | 0.990→0.414→0.244 | 中位 0.914–0.955 | 4.98（0.030 块1）/5.25（0.090 块2） | **1.07–1.30 px（超限）** | E2 0.703–0.710、E3 0.462–0.681 | 三方向 false |
| run2 | 2026-12-02 | 0.066 ms | 1.235→0.610→0.286 | 0.900–0.975 | **3.1–5.8（<6）** | 0.39–0.87（通过） | — | 仍 false（SNR 门） |
| run3 | 2026-12-02 | **0.08 ms** | 0.930→0.419→0.239 | 0.957–0.974（通过） | **8.16（通过）** | **0.41（通过）** | E2 0.751–0.830（多数不足）、E3 0.418–0.647 | false（β + E2/E3 cosine） |
| run4 | 2026-12-02 | **0.09 ms** | 1.146→0.527→0.287 | 0.966–0.985（通过） | **6.86（通过）** | **0.48（通过）** | E2 0.705–0.763、E3 0.342–0.557 | false（β + E2/E3 cosine） |
| run5 | — | 0.10 ms（未执行） | 未采集 | — | — | — | — | 决定不补采（见 5.3） |
| run7 | 2026-12-07 | 现场 | 0.8399→2.1493（mean 1.7526） | 0.8035–0.9430 | 3.7952–8.2663 | **1.07（超限）** | E2 0.2395–0.8802、E3 0.1373–0.6239 | false |
| run8 首轮 | 2026-12-07 | 现场 | 0.368–0.778（18/18 块 `template_mismatch`，β 无效） | 0.075–0.647 | 3.93–12.33 | **1.1123（超限）** | 尺度失配 | false（模板失配） |
| run8 bin 重跑 | 2026-12-07 | 现场 | 1.36–2.30（CI 整体越界） | 0.917–0.968（E1 恢复） | 3.94/4.81（0.060，<6） | **1.950 设计 px（超限）** | E2 0.460–0.771、E3 0.224–0.588 | false |
| run8 r3 现场复采 | 2026-12-08 | 自动 0.043–0.084 ms | **2.09–2.64**（≈设计 2.1–2.6 倍） | 0.83–0.91（低幅过门） | **7.6–12.7（通过）** | **0.579（首次通过）** | E2 0.618–0.739、E3 0.071–0.255 | false（β + E2/E3 cosine） |

读法与结论：run1→run2 失败主因是漂移与 SNR；run3/run4 把 SNR/漂移推过线后，**负结构稳定为 β 越界 + E2/E3 cosine 不足**；run7 回到 SNR 不足（噪声下限）；run8 首轮是尺度失配（模板层面）；bin 重跑把 E1 cosine 恢复但 0.060 块仍 SNR 不足且 β 越界；run8 r3 把 SNR 与漂移都推过线，**唯余 β 与 E2/E3 cosine**。全轮饱和 `saturated_fraction=0`、无 fail→pass。数据源见 `direction_amplitude_abba_20261201/`（run1–run4 子报告）、`forward_model_review_20261201.md` §4、`run7_e1_analysis_20261207.md` §4、`run8_e1e2e3_20261207/`（两份）、`run8_e1e2e3_deviceverify_20261208/`。

### 5.3 曝光档对比：run3（0.08 ms）/ run4（0.09 ms）/ run5（0.10 ms，未执行）

**光路探针与安全线**：合并光路探针 `e1_highexp_20261202` 四档 0.05/0.08/0.09/0.10 ms 判 `ok`，峰值 2057/2093/2503/2410 counts，均低于安全线 3890.25（`report/shape_trials/forward_model_review_20261201/forward_model_review_20261201.md` §5）。

三档结论：

1. **曝光能改善的判据只有 SNR（`diff_snr`），且已在 0.08–0.09 ms 满足**：run2@0.066 ms 的 `diff_snr` 3.1–5.8<6；run3@0.08 ms 最小 8.16、run4@0.09 ms 最小 6.86，均通过（同上 §4 表）。因此「升曝光提高 SNR」的边际需求已饱和。
2. **曝光不能改善的判据（β 越界、E2/E3 cosine<0.8）是模型响应偏差**：run3 E1 β 0.930→0.419→0.239、run4 1.146→0.527→0.287，均反向越下界；E2/E3 cosine 两档均不足。升曝光对 β 与方向余弦无改善——这是 run5 不执行的直接依据。
3. **run5（0.10 ms）未执行**：其预计峰值约 3754 counts，已达安全线 3890.25 的 **96.5%**；再升曝光只把光斑推向饱和、添加饱和风险，而 β 与方向余弦无边际收益（同上 §5；决策依据 `e1_exposure_verdict_20261202.json`）。

> 口径提示：决策档「预计峰值约 3754 counts」与同批光路探针 0.10 ms **实测**峰值 2410 counts 是两个不同量（预计 vs 实测），按原文并列，不强行调和。

**run3/run4 负结构一致**：两档都是「SNR 与漂移通过、β 越界、E2/E3 cosine 不足、三方向 `gradient_usable=false`」，判负结构一致，属物理预测模型响应偏差（`forward_model_review_20261201.md` §4 F04/P0 逐字）。这正是「不靠曝光、不靠改测量层」纪律的来源。

### 5.4 台基口径勘误与 EE 分母

- **实测台基占比 = 65.5%**（221×221=48841 px 采样窗、暗场中值 15 counts；`.../target_phase_bench_capture_20261209/` 行 421）。旧的「约 90% / 7.50 counts 常数台基」（`forward_recalib_20261208.md` 行 19–27）复现不出，标注为已被取代。
- **EE 分母三口径不可互换**：窗口内能量分母（`_group_metrics` 对采样窗直接算，EE 被台基压低到 0.3113）vs 全帧分母（§8 冻结定义，EE raw zero 0.00452、self 0.00438）vs 扣台基（zero EE 0.3113→0.8258、CV 2.244→2.388；self EE 0.2962→0.7560）。结论：EE 判据为**台基/分母口径伪触发**（扣台基后 zero EE 0.8258>0.5），但成形仍未达标（扣零级后 Pearson self 0.752、other 0.760<0.8），该 run 保持 **non-evidence**（同上 §15）。
- **测量口径污染量化**：12-bit 帧中值暗偏置 14.0/4095、光斑能量仅占全帧 4.4%、全幅质心稀释约 73×（`closed_loop_algorithm_offline_20261208T113203Z/` §4.3）；暗场记录偏置约 15 counts、σ≈0.9 counts、暗电流斜率 0.079 counts/ms、冻结 floor 14.9375 counts（`dark_frame_record_20261119.md`）。

---

## 6. 典型脚本 / 参数表 / 关键指标演化表

### 6.1 参数表（正向模型与采集）

| 项 | 取值 | 出处 |
|---|---|---|
| SLM | Santec SLM-200 1920×1200、8 µm、1064 nm、2π=993 灰度 | `forward_model_transfer_plan_20261104.md` |
| CCD | Daheng MER2-507 2592×1944、2.2 µm；run8 回读 1296×972（2× bin） | 同上；`run8_e1e2e3_20261207/` |
| 模型控制网格 / FFT / 积分 | 128² / 1024² / 3×3 亚像元 | `transfer_uncertainty_20261104.md` |
| Noll 像差模态 | 5–11（残差） | `forward_model_transfer_20261107.md` |
| 低频结构 | `lowfreq_gain`、`lowfreq_sigma_panel_px=12` | `lowfreq_structure_refit_20261203.md` |
| PILOT 采集 | 4 形状 × 2 块 × 5 步、曝光 0.2 ms、峰值 2311–2762/4095 | `pilot_multishape_20261128.md` |
| target_phase 模型 | `FourierGSNet`、10 层 unrolled FFT、base_channels 32、参数 7,344,650、grid 64 | `target_phase_model_20261208.md` |
| 训练/评估/留出 | 640 / 160 / 160；训练族 square/circle/gaussian/ring、留出 cross/checker | 同上 |
| 安全线 / 探针四档峰值 | 3890.25 / 2057·2093·2503·2410 counts | `forward_model_review_20261201.md` §5 |
| E1/E2/E3 设计幅值 | 0.030689 / 0.062122 / 0.077916 rad | `direction_amplitude_abba_20261201.md` §2.1 |

### 6.2 典型脚本（仅作溯源引用，不作正式术语）

| 脚本 | 作用 |
|---|---|
| `scripts/slm/generate_cold_start_report.py` | 冷启动报告渲染 |
| `scripts/slm/transfer_uncertainty_experiment.py` | 少样本迁移/主动选样 |
| `scripts/ml/sim2f_local_forward_report.py` / `sim2f_local_forward_experiment.py` | 局部一阶响应模型 |
| `scripts/ml/sim2f_fov_extrapolation.py` | 超视场泛化仿真 |
| `scripts/slm/generate_forward_model_polarity_report_20261107.py` | 极性核查 |
| `scripts/slm/direction_abba_analysis_20261201.py` | 方向门禁判据（`TARGET_SNR=6.0`） |
| `scripts/slm/e2_mixed_phase_capture_20261202.py` | E2/E3 混合相位采集（E1 未过时拒绝采集） |
| `scripts/slm/hwverify_s2a_pupil_knee_20261209.py` | 受照盘 R 定位（现口径：E(r)/E(0) 降至 50% 的半径 + 一阶差分峰值核对） |

### 6.3 关键指标演化表

| 日期 | 阶段 | 关键指标（原文值） | 出处 |
|---|---|---|---|
| 2026-10-26 | 冷启动 | 训练损失 0.255154→0.122829；验证相关 0.847120→0.904579；验证 CV 0.695836→0.643443（继续到 160 次 CV 反升到 0.899475） | `cold_start_20261026.md` |
| 2026-10-26 | 曝光偏置修正 | 验证 CV 0.643443→0.348742（iter65）、0.899475→0.266393（iter160）；8 组核心 CV 平均绝对误差 0.395719→0.331031 | `cv_diagnosis_20261026.md` |
| 2026-11-01 | 超视场仿真 | confirm_l1 比 96×96=1.751/1.761（拒绝）、64×64=0.260（接受） | `fov_generalization_20261101.md` |
| 2026-11-02 | 观测链标定 | 验证 NCC 0.910458→0.914180；`psf_sigma_px=1.277884`；`eta=0.077239` | `physical_refine_results_20261102.md` |
| 2026-11-03 | 局部一阶模型 | objective 1.178754→0.999736（−15.19%）；EE 0.526416→0.599921；NCC 0.305→0.401 | `local_forward_20261103.md` |
| 2026-11-04 | 少样本迁移 | 形状相对 L2 0.67259→0.45920（−31.73%）；baseline 0.45039、+主动 0.44361、+随机 0.44582 | `transfer_uncertainty_20261104.md` |
| 2026-11-07 | 结构化探针 | 设计 Gram 条件数 1.0（随机 4.05）；peak/leakage 0.69–0.88；交叉响应条件数 17425 | `forward_model_transfer_20261107.md` |
| 2026-11-07 | 极性核查 | 单模屏中位相关 −0.459→+0.459（0/42→42/42）；≥0.50 0/42→17/42；U/C 全帧相关 M1 0.851→0.637 | `forward_model_polarity_20261107.md` |
| 2026-11-18 | 重拟合 | 验证 corr 0.7175→0.8193；relative_l2 0.6963→0.5174；CV 1.0518→0.5114 | `physical_refine/transfer_mil_hardware_plan_20261118.md` |
| 2026-11-28 | PILOT 代理 | 模型/实测 CV 0.139/1.240、0.098/0.674、0.124/1.007、0.153/0.624；EE_ROI 0.099–0.124 对 0.261–0.320 | `pilot_multishape_20261128.md` |
| 2026-12-01 | 方向门禁 run1 | E1 β 0.990→0.414→0.244；漂移 1.07–1.30 px | `direction_amplitude_abba_20261201.md` |
| 2026-12-02 | run2/3/4 曝光档 | run2 β 1.235→0.610→0.286、SNR 3.1–5.8；run3 β 0.930→0.419→0.239、SNR 8.16；run4 β 1.146→0.527→0.287、SNR 6.86 | `forward_model_review_20261201.md` §4 |
| 2026-12-03 | 低频结构重拟合 | corr 0.7665→0.9384；rel_l2 0.6447→0.3283；CV 比族间 spread 约 0.5→0.10 | `lowfreq_structure_refit_20261203.md` |
| 2026-12-07 | run7 | E1 β 0.8399–2.1493、cosine 0.8035–0.9430、SNR 3.7952–8.2663；漂移 1.07 px | `run7_e1_analysis_20261207.md` §4 |
| 2026-12-07 | run8 首轮 | 18/18 块 `template_mismatch`；漂移 1.1123 px | `run8_e1e2e3_20261207/run8_e1e2e3_判读报告.md` |
| 2026-12-07 | run8 bin 重跑 | E1 cosine 0.917–0.968、0.060 块 SNR 3.94/4.81；β 1.36–2.30；漂移 1.950 设计 px | `.../run8_e1e2e3_判读报告_bin尺度重跑.md` |
| 2026-12-08 | run8 r3 现场复采 | E1 β 2.09–2.64、cosine 0.83–0.91、SNR 7.6–12.7；E2 cosine 0.618–0.739、E3 0.071–0.255；漂移 0.579（首次通过）；饱和 0 | `.../run8_e1e2e3_deviceverify_判读报告.md` |
| 2026-12-08 | 台架-代理对比 | 核心 CV 模型 0.178→0.813 对实测 0.743；模型约 90% 窗口能量来自台基 | `bench_forward_calib_20261208.md` |
| 2026-12-08 | 幅度门控证伪 | 模型台基能量占比 0.899→0.943；整窗 Pearson 0.652<legacy 0.783；排序 9/28<相位门控 21/28 | `amplitude_gate_recalib_20261208.md` |
| 2026-12-08 | target_phase 深度模型 | 训练族 MAE 0.2835/cosine 0.9185/EE 0.9344；留出族 MAE 0.8932/cosine 0.5224/EE 0.9154 | `target_phase_model_20261208.md` |
| 2026-12-09 | 台架采集 | 窗内 EE 0.3113、CV 2.244；扣台基 EE→0.8258；非 evidence | `target_phase_bench_capture_20261209.md` |
| 2026-12-10 | 前向重标定落地 | 模型 EE_ROI 0.100–0.126→0.041–0.073（实测 0.260–0.320）；跨曝光比 0.8007（warn）；定向测试 173 passed | `forward_recalib_apply_20261210/` |
| 2026-12-10 | 差距根因 | 光瞳门控缺失：相位作用整块面板，受照光瞳仅占 9.36% 面积，光瞳外 42% 留在 0 级 | `forward_model_gap_rootcause_20261210/` |
| 2026-12-10 | 机上公平对照 | 十字反演联合胜、星形混合（EE 升但 CV/Pearson 劣）；判定 mixed_no_joint_winner | `target_phase_bench_verify_20261210/` |
| 2026-12-10 | 多半径交错重复 | 联合裁定 `transfer_wins_joint, mixed, mixed, inverted_wins_joint, inverted_wins_joint, mixed` | `target_phase_direction_v2_20261210/` |
| 2026-12-10 | 离线 SOTA 基准 | 相对 transfer 5/6 格联合胜（R262/star EE 低 0.0043 不判胜）；相对既有反演无一格三指标同超 | `offline_sota_bench_20261210/` |
| 2026-12-11 | 原点对齐反演 | star R180/R220/R262 checkpoint 原点全 False→flat_peak 原点全 True；pilot Pearson −0.0249→0.4813 | `target_phase_origin_inversion_20261211/` |
| 2026-12-11 | 离线稳健性扫描 | cross 10/10 全胜；star 7/10 胜（R180/R220/R262 EE 降），R487 薄边际 | `target_phase_robustness_scan_20261211/` |
| 2026-12-11 | 光瞳门控采集预注册 | 留出形状外围 Pearson 中位 ≥0.15 且较无门控基线提升 ≥0.5；≥80 帧 | `forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md` |
| 2026-12-11 | 光瞳半径裁定 | s2b3 `FALLING_EDGE_UNCONVERGED`，R99 中位 166 px、分歧 921 px；决策 `mode: panel`、`radius_status: unresolved` | `data/debug/pupil_geometry/20261211/` |

---

## 合并来源清单

以下为本次综合所合并的原始报告（相对仓库根路径）。历史报告原文均未改动。

**正向模型主报告（`report/shape_trials/` 系列）**
- `report/shape_trials/cold_start/cold_start_20261026.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/cold_start/cv_diagnosis_20261026.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/physical_forward_no_gs_plan_20261027.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/fov_generalization/fov_generalization_20261101.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/physical_refine/physical_refine_results_20261102.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/local_forward/local_forward_20261103.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/transfer_uncertainty/transfer_uncertainty_20261104.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/physical_refine/forward_model_transfer_plan_20261104.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/physical_refine/forward_model_transfer_20261107.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/measured_forward_refine_20261107/measured_forward_refine_20261107.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/forward_model_polarity/forward_model_polarity_20261107.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/experiment_summary_20261108.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/anchored_m3_20261116/anchored_m3_20261116.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/fresh_checkpoint_direction_gate_20261118/fresh_checkpoint_direction_gate_20261118.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/physical_refine/transfer_mil_hardware_plan_20261118.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/transfer_geometry_adaptation_20261124.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/transfer_psf_adaptation_20261124.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/pilot_multishape_20261128/pilot_multishape_20261128.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/mil_transfer_loop_20261130/mil_transfer_loop_20261130.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/direction_amplitude_abba_20261201/direction_amplitude_abba_20261201.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/forward_model_review_20261201/forward_model_review_20261201.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/lowfreq_structure_refit_20261203.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/run7_e1_analysis_20261207/run7_e1_analysis_20261207.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/run8_e1e2e3_20261207/run8_e1e2e3_判读报告.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/run8_e1e2e3_20261207/run8_e1e2e3_判读报告_bin尺度重跑.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/run8_e1e2e3_deviceverify_20261208/run8_e1e2e3_deviceverify_判读报告.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/nuisance_recapture_20261208/c2_vs_run8_diff_attribution.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/closed_loop_algorithm_offline_20261208T113203Z/closed_loop_algorithm_offline_20261208.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/bench_forward_calib_20261208/bench_forward_calib_20261208.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/amplitude_gate_recalib_20261208/amplitude_gate_recalib_20261208.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/forward_recalib_20261208/forward_recalib_20261208.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/dark_frame_record_20261119.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/target_phase_model_20261208/target_phase_model_20261208.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/target_phase_readiness_20261208/target_phase_readiness_20261208.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）
- `report/shape_trials/target_phase_bench_synthesis_20261209/target_phase_bench_synthesis_20261209.md`（已并入本报告，原文件已物理删除，可经 git 历史追溯）

**2026-12-10/12-11 补充报告（独立存在，未并入本报告，仅在本报告 §1.2/§1.3/§1.4/§6.3 引用）**
- `report/shape_trials/forward_recalib_apply_20261210/`（前向重标定三项修正落地与单测）
- `report/shape_trials/forward_model_gap_rootcause_20261210/`（光瞳门控缺失根因定位）
- `report/shape_trials/target_phase_bench_verify_20261210/`（机上公平对照，证伪性结果）
- `report/shape_trials/target_phase_direction_v2_20261210/`（多半径机上交错重复）
- `report/shape_trials/offline_sota_bench_20261210/`（离线 SOTA 基准）
- `report/shape_trials/target_phase_origin_inversion_20261211/`（原点对齐反演对比）
- `report/shape_trials/target_phase_robustness_scan_20261211/`（离线稳健性扫描）
- `report/shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md`（光瞳门控采集预注册）
- `data/debug/pupil_geometry/20261211/pupil_geometry_decision.json`（光瞳几何决策：panel 模式、未裁定）
- `data/debug/forward_origin_20261211/verification.json`（前向原点对齐离线验证）

**判据/口径引用文档（`../../../docs/dev/`）**
- `../../../../../../../../device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md`（三段式 A/B/C 与噪声分辨门）
- `../../../../../../../../device-calibration/logs/archive/transfer_strength_gate_preregistration_20261119.md`（强度门预注册，禁止事后回改阈值）
- `../../../../../../../../device-calibration/logs/archive/nuisance_prereg_20261208.md`（禁止事后放宽阈值或以补偿值历史改判）
