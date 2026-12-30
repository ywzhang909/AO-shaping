---
类型: 实验报告
领域: shape_trials
证据类型: 实测
复现状态: 已验证
实验结论: 未达标
实验日期: 2026-12-23
代码版本: 24b6b20e（含采集脚本dynamic_closed_loop_stage01_20261223.py、dynamic_closed_loop_ws_opmpc_20261223.py与桌面控制台集成模块ws_opmpc_core.py/ws_opmpc_bench.py/ws_opmpc_page.py）
原始数据: data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/、data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z/
冻结判据: report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md（Stage 0至Stage 4分阶段冻结门禁）
文档状态: 正式
---

# WS-OPMPC：面向真实1064nm设备的离轴光瞳门控可微物理动态闭环整形模型与实机验证

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/dynamic_closed_loop_stage01_20261223.py`](../../../scripts/slm/dynamic_closed_loop_stage01_20261223.py)
> **数据/关联脚本**: [`scripts/slm/dynamic_closed_loop_ws_opmpc_20261223.py`](../../../scripts/slm/dynamic_closed_loop_ws_opmpc_20261223.py)
> **数据/关联脚本**: [`scripts/slm/generate_ws_opmpc_20261223_figures.py`](../../../scripts/slm/generate_ws_opmpc_20261223_figures.py)
> **数据/关联脚本**: [`scripts/slm/offaxis_stage0_calib_20261225.py`](../../../scripts/slm/offaxis_stage0_calib_20261225.py)
> **数据/关联脚本**: [`scripts/slm/offaxis_stage1_verify_20261225.py`](../../../scripts/slm/offaxis_stage1_verify_20261225.py)
> **数据/关联脚本**: [`src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py`](../../../src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py)
> **运行环境**: 硬件实测（Santec SLM-200 #1 + Daheng MER2-507-23GM NIR 1064nm台架：Stage 0–4 两次独立长连接会话 + 2026-12-28 offaxis-size 阶段0–1 真机会话，实测轮次零饱和且干净释放；阶段0含11:11轮（10档至0.20ms，0.20ms档饱和自判all_pass=false）与11:26轮（9档至0.18ms全通过）；阶段1含09:40/10:22历史失败轮、11:32设备占用中止（0帧）与11:32最新实测失败轮（0.14ms，75px成形门未过、已按规则停机））+ 离线复算、盲测与绘图
> **说明**: 按预注册实验计划完成Stage 0至Stage 4全流程真机采集：Stage 0–2全部通过冻结门禁（4/4静态形状A-B-B-A实测Pearson 0.919–0.954、核心区CV 0.259–0.333、较开环降48.3%–55.8%）；Stage 3单轮硬件周期压至523.6ms（1.90Hz）且100轮压测零异常，但单帧串扰未过严苛0.05门限；Stage 4 D2六形状突变5/6达标（83.3%，ring达Pearson 0.966/CV 0.184），但切换耗时及D1/D3严苛CV门未全过。按严苛全门口径记未达标，明确下一步提速与精度优化靶点。补充2026-12-28后续：离轴提速线完成v12离线复核（公开回归39/39配对等价、总耗时差中位数−43.7ms、60项定向测试通过）与两轮独立盲测（blind_holdout_02未过含B13 exit 13；blind_holdout_03准入9例中7例全过、2例仅相对速度未过）；离轴尺寸线阶段0复测九档（0.02–0.18ms）全通过，覆盖11:11的0.20ms饱和失败归档（历史失败保留，零级均值[1356.0,926.0]）；阶段1最新实测轮（11:32，0.14ms，75px）三帧B逐帧仅核心信噪比未过10，均值CV 0.3312/SNR 7.4321/EE 0.6241、最佳轮r3 CV 0.3564/SNR 8.0565，shaping_gate=false、uniformity_gate=true，未通过、已按规则停机；11:32:09设备占用中止0帧不计有效轮；闭环SNR下降直接源于core_mean_bgsub下降47.2%而bg_sigma恒定1.4826。
<!-- provenance:end -->

## 摘要

**问题与动机（Abstract）**：在真实高功率1064 nm激光光束整形任务中，当目标光斑形状、位置与尺寸需要随时动态变化时，纯深度学习逆向预测模型（如`PhasorUNet`、`FourierGSNet`、`SiSPRNet`）受限于真实配对监督数据缺失、面板受照光瞳面积失配（仅占约9.36%–29.8%）及未调制零级直射光干扰，在真实硬件台架上屡次出现跨光路泛化失效（轴上`Target Pearson ≈ -0.04 ~ 0.53`，三指标联合胜`0/10`）。为此，本文提出并实机验证了一种**离轴一阶光瞳门控可微物理闭环模型（WS-OPMPC: Warm-Started Off-Axis Pupil-Gated Model-Predictive Control）**，将实测标定的`2×2`载波雅可比矩阵`J`、严格光瞳内门控、无涡旋平滑二次初相位、GPU可微衍射前向传播`ℱ_θ(φ)`与相机在环乘性目标预补偿（CITL-IFTA）统一于双环分层架构，并集成至`beam_quality`实时桌面控制台。

**核心贡献（Contributions）**：
1. **揭示并定位真机失效物理根因**：通过12-23实机同心圆闪耀光阑径向扫描（`r ∈ [60, 520] px`），首次定量证实历史`r ≈ 230 px`门控仅截获约`50%`入射能量（`r50 = 234.0 px`，`r80 = 415.4 px`，`r90 = 468.3 px`），扩增工作门控至`r_work = 420 px`并叠加`+1`级离轴`512×512`硬件ROI（`90.36 fps`，提速`8.51×`）后彻底消除零级背景耦合。
2. **提出WS-OPMPC可微物理与CITL混合模型**：在GPU端以`256×256`光瞳控制网格求解平滑相位，经`2×2`实测矩阵`J`（`RMS = 1.62 px`）直接对齐至`+1`级ROI，并通过GPU复指数插值直接合成`1200×1920`面板灰度，结合同形解析平移热启动与CITL乘性预补偿克服未知静像差与30%级照明倾斜失配。
3. **完成Stage 0–4全流程真机对比与动态实测**：
   - **Stage 0–2（全部PASS）**：`square`、`circle`、`cross`、`star`四静态形状在同曝光交错`A–B–B–A`实测中**4/4全部达标**，闭环`target_pearson_roi`达**`0.9189–0.9535`**（门限`≥0.75`），核心区均匀度`core_cv_bgsub`降至**`0.2590–0.3329`**（门限`≤0.35`），较开环物理初值下降**`48.3%–55.8%`**，`EE_window`达**`0.842–0.907`**。
   - **Stage 3–4（部分PASS，严苛全门口径记未达标）**：100轮硬件ROI连续交替压测中位周期压至**`523.6 ms (1.90 Hz)`**；Stage 4 D2六形状突发切换**6/6较开环大幅改善（CV降29.5%–64.3%）**，**5/6（83.3%）同时过质量门**（`ring`达`Pearson = 0.9660`、`CV = 0.1838`），但原型CPU插值致单次切换耗时`10.7–15.9 s`（已于集成版迁至GPU）、单帧激光散斑底约`11%`致严苛`rel_l2 ≤ 0.05`串扰门未过、且D1偏心/D3保持态`CV ≤ 0.35`占比（`27.0%`）未达`90%`。

---

## 实验目的

### 1.1 问题定义与现有深度/物理范式对比

给定任意时变目标规格`T*_t = (shape_t, Δx_t, Δy_t, w_t, h_t)`，实机光束整形的目标是在Santec SLM-200相位面板上实时求解控制相位`φ_t ∈ [0, 2π)^{1200×1920}`，使远场相机观测到的光强分布`I_meas(φ_t)`在目标核心区实现高保真度（高`Pearson`、高窗内能量`EE_window`）与高均匀度（低`Core CV`），同时满足毫秒/亚秒级在线响应。

结合截至2026-12-23对仓库内16路模型及2轮1064 nm正向传播基线的离线与实机审计，下表系统比较了四类主流范式与WS-OPMPC的本质差异：

| 模型范式 | 代表模型/实现 | 核心归纳偏置与网络结构 | 实测正向/整形表现 | 动态换形与跨光路局限 | 本工作定位 |
|---|---|---|---|---|---|
| **端到端逆向网络** | `PhasorUNet` / `TargetPhaseNet` | U-Net编码器`[2→64..1024]` + `unit_phasor (cos, sin)`双通道输出 | 12-14轴上`net_tto` `Pearson=0.535`、`EE=5.15e-4`，三指标联胜`0/10`（NO-GO） | 缺真实`(帧, 目标)→相位`训练对；强依赖固定光路与曝光 | 仅作可选10 ms热启动提议器 |
| **深度展开/条件恢复** | `FourierGSNet` / `Deep-CDI` / `SiSPRNet` | 展开GS + `ConditionUNet` + `FiLM(γ, β)`；或纯CNN相位恢复 | 仿真`FourierGSNet` MAE=`0.0246`；真机`0/6`劣于零相位，换输入MAE仅`0.0025 rad` | 对实测远场近乎不敏感；`256×256`域与实测峰均比（80.3）失配 | 不宜作为实机主闭环引擎 |
| **残差物理正向** | `HybridModel` / `PinnResidualModel` | 物理传播`ℱ` + U-Net乘性残差或Noll 4–20 `0.5·tanh`有界相位残差 | 1064 nm独立留出30图样`NRMSE=2.03–2.13`（纯物理`P=2.022`，未分辨） | 跨光路迁移（A→C）`Pearson ≈ -0.05`，无法自动补偿零级与光瞳移动 | 证明瓶颈在几何标定而非网络容量 |
| **WS-OPMPC（本文）** | `OffAxisPhysicalShaper` + `CITL-IFTA` | 实测`2×2`载波`J` + 光瞳硬门控 + 无涡旋平滑初相位 + 可微物理 + 实测负反馈 | Stage 2 **4/4**静态与Stage 4 **5/6**动态达标（`Pearson 0.919–0.966`, `CV 0.184–0.333`） | 原型CPU面板插值较慢（已迁GPU），大偏心与保持初态需多轮或预精修 | **当前真机唯一全面打通的动态主方案** |

---

## 实验条件

- **物理硬件台架**：
  - 空间光调制器：Santec SLM-200（`SLM #1`，驱动板序列号`22030108`，分辨率`1920×1200`，工作波长`1064 nm`，实读`2π`灰度`993`）。
  - 远场相机：Daheng MER2-507-23GM NIR（序列号`FJB24112232`，全幅`2592×1944`，像元`2.2 μm`，12-bit满量程`4095`，曝光范围`0.020–1000.0 ms`）。
  - 激光源：随光路1064 nm连续激光（脚本不控制激光开关与功率；未触碰DM）。
- **设备生命周期与锁记录**：
  - 前置排查（20:36–20:42）检测到SLM驱动板间歇失联（`SLMDriveBoardError / optionboardID=23020027`）即停释放；人工物理断电重启控制器后恢复。
  - **正式采集会话1（Stage 0+1）**：`20:47:53–20:50:47`持有`DeviceLock.default("bench")`，`20:50:45`恢复相机全幅`2592×1944`、归零SLM并释放锁（`lock_free=true`）。
  - **正式采集会话2（Stage 2+3+4）**：`20:53:05`获锁并持锁冷却`210 s`（严守背对背开关间隔`>200 s`纪律），`20:56:39`开设备，先后完成Stage 2/3/4采集，于`21:06:29`恢复全幅、归零SLM并释放锁（`lock_free=true`，`errors=[]`，`SHA256SUMS`共58项）。
- **计算环境**：Windows 11，Python 3.13，PyTorch CUDA（GPU加速前向与反向传播）。

---

## 实验方法

### 2.1 模型层次结构与深度基线定位（Hierarchical Architecture）

为系统阐明本文模型与既有深度神经基线的演进关系，以及 WS-OPMPC 从底层物理标定先验到顶层在环反馈的严格分层，**图 1**展示了完整的模型层次结构与张量数据流向：

![图 1 既有深度神经基线演进与 WS-OPMPC 四层可微物理闭环模型层次结构](figures/fig0_ws_opmpc_deep_architecture.png)

如图 1 所示，系统在纵向上划分为既有基线演进与 WS-OPMPC **四层（L1–L4）分层可微物理架构**：
1. **上方对比层（既有深度神经基线瓶颈）**：对比了`PhasorUNet`（U-Net编码-解码输出单位相量`(\cos\phi, \sin\phi)`）、`FourierGSNet`（展开GS迭代嵌入`ConditionUNet + FiLM`调制）以及`PinnResidualModel`（`0.98`均值图 + `0.02`有界Noll残差）。实证表明，在`N=2`个真实样本即可使纯物理模型恢复至`NRMSE=2.016`、`r=0.834`的1064 nm台架上，直接端到端网络受限于域间尺度与缺监督标签，不能替代物理传播层；而将其保留在热启动先验支路，则可在动态闭环积累真实`(I_roi, T*, φ*)`四元组后形成数据飞轮。
2. **层级 L1（物理先验与动态热启动层）**：注入 Stage 1 实测光瞳掩膜`M_p`（`R_p=420 px`）、`2×2`载波雅可比`J`与低阶静态像差先验`Z_{4..8}`；面对动态目标`T*_t`，按“同形平移”或“跨形突变”双分支解析生成无涡旋初相位`φ_0 [256×256]`。
3. **层级 L2（GPU 可微物理衍射与多目标优化层）**：执行正交可微傅里叶衍射`ℱ_θ(φ_ctrl)`并输出`[128×128]`预测强度`Î`，在四项复合损失驱动下经 Adam（`18–35` 步）回传`∂ℒ/∂φ_ctrl`。
4. **层级 L3（全板复指数合成与真实光路交互层）**：在 GPU 端完成`cos/sin`双线性插值至`[1008×1008]`、叠加闪耀载波与光瞳外严格置零，量化为`[1200×1920] uint16`下发 Santec SLM-200，并在 Daheng 相机`+1`级`512×512`硬件 ROI 扣除四边台基得到`I_meas`。
5. **层级 L4（CITL 乘性反馈与漂移守护层）**：在支撑区`S`内将`I_meas`对齐至`T*`尺度，乘性预补偿更新`T_eff^(k+1)`回馈 L2；达标后转入轻量 Hold 监测并同步留档真实闭环数据对。

### 2.2 精确离轴可微正向传播模型 `ℱ_θ(φ)`

设受照光瞳中心为`(cx_p, cy_p)`，工作门控半径为`R_p`（Stage 1B实测`(868.0, 597.6)`、`R_p = 420 px`）。在`256×256`控制网格（覆盖SLM局部区域`512×512`或`1008×1008 px`，归一化极坐标`r_norm = ||x - c_p||_2 / R_p`）上，光瞳二值掩膜`M_p(r) = 𝕀(r_norm ≤ 1)`与截断高斯入射幅值先验定义为：

> `A(r) = A_0 · exp(-1.10 · r_norm²) · M_p(r)`，且`||A||_2 = 1`

总光瞳相位叠加可控相位`φ_ctrl ∈ ℝ^{256×256}`与低阶泽尼克像差基`Z_{4..8}`（离焦、双像散、双彗差）：

> `φ_tot = (φ_ctrl + ∑_{i=4}^{8} c_i · Z_i) · M_p`

复振幅光场`U = A · exp(j·φ_tot)`经零填充至`N_fft × N_fft`（`512×512`）后执行正交归一化二维快速傅里叶变换：

> `I_spec = |fftshift(ℱ₂{ifftshift(pad(U))})|²`

**关键物理对齐（消除焦距/像元/轴交换失配）**：传统正向模型依赖未知有效焦距与`90°`旋转先验，在光路调整后极易失效。本文直接利用Stage 1C四向三周期闪耀光栅实测拟合的`2×2`载波雅可比矩阵`J`（实测`J = [[7596.9, -267.6], [279.7, 7546.3]] CCD px / (cyc/SLM px)`，`RMS = 1.62 px`），构建从`128×128`计算ROI坐标`(g_x, g_y)`到频谱网格`bin`坐标的精确仿射映射：

> `[Δf_x, Δf_y]^T = J⁻¹ · ([g_x, g_y]^T - [δx_spot, δy_spot]^T)`<br>
> `bin = N_fft / 2 + Δf / Δf_bin`，其中 `Δf_bin = 1 / (N_fft · s_slm)`

其中`[δx_spot, δy_spot]`为Stage 2A纯载波`+1`级焦点的亚像素对准残差（实测仅`(+1.06, -0.31) CCD px`）。随后通过双线性`grid_sample`采样、可分离高斯点扩散卷积`G_σ`（`σ = 1.5 px`）及总能量归一，得到可微预测强度`Î = ℱ_θ(φ_ctrl) ∈ ℝ_+^{128×128}`（`∑ Î = 1`）。

### 2.3 多目标复合损失函数与无涡旋动态热启动

**复合可微目标函数**：为同时保障形状边界保真、能量入盒与核心区平坦度，优化器最小化四项加权损失（其中`T_eff`为当前虚拟有效目标，`S = {T_eff ≥ 0.15·max(T_eff)}`为目标支撑区，`C`为内缩15%的核心区掩膜）：

> `ℒ(φ_ctrl) = 2.0 · ℒ_amp + 1.5 · ℒ_EE + 0.35 · CV_core + 2×10⁻³ · ℒ_TV`<br>
> 其中：<br>
> • `ℒ_amp = 10⁴ · mean( (√(Î + ε) - √(T_eff + ε))² )`（幅值空间L2保真项，抑制暗区梯度消失）<br>
> • `ℒ_EE = (1 - ∑_{(u,v)∈S} Î(u,v))²`（窗口内能量聚焦约束）<br>
> • `CV_core(Î) = std_{C}(Î) / (mean_{C}(Î) + ε)`（核心区均匀度正则）<br>
> • `ℒ_TV = mean((∇_x φ_ctrl)² · M_p) + mean((∇_y φ_ctrl)² · M_p)`（光瞳内平滑正则，抑制相位奇点与2π涡旋产生）

**双分支无涡旋热启动（应对形状随时变化）**：随机相位初值在迭代法中极易产生`2π`拓扑相位奇点（光学涡旋），在远场形成无法消除的暗孔洞（散斑）。本文根据目标变化类型自动分流：
1. **同形平移/微调分支（`0 ms`解析热启动）**：直接对前一帧最优相位`φ*_{t-1}`解析叠加精确倾斜相位增量：
   > `φ_init = (φ*_{t-1} + 2π · (J⁻¹ · [Δx_t - Δx_{t-1}, Δy_t - Δy_{t-1}]^T)^T · r_slm) · M_p`
2. **跨形状突发切换分支（平滑二次球面初相位）**：按目标半宽`(w_t, h_t)`与偏移`(Δx_t, Δy_t)`解析构造覆盖目标空间频带的无涡旋二次相位：
   > `φ_quad(x, y) = π · (f_x,span · x² / R_p + f_y,span · y² / R_p) + 2π · (Δf_shift · r_slm)`

### 2.4 相机在环乘性目标预补偿算法（CITL-IFTA）与在线算法流程

受未知低阶像差、入射光束非均匀倾斜及SLM像素串扰影响，纯开环物理正向预测在真机上通常产生局部热点（如Stage 2开环右下角亮点，`CV ≈ 0.59–0.66`）。WS-OPMPC在每轮实测后计算去台基ROI测量图`I_meas = max(I_raw - med_border32, 0)`，经高斯平滑（`σ = 3.0 px`）并在支撑区`S`内做能量尺度对齐`Ĩ = I_meas · (∑_S T* / ∑_S I_meas)`，随后按幅值比更新虚拟有效目标`T_eff`：

> `T_eff^(k+1) = Normalize( [ √T_eff^(k) · clip( (√T* + ε_0) / (√Ĩ + ε_0), 0.55, 1.80 )^γ ]² · 𝕀_S + 0.75²·T_eff^(k)·𝕀_{¬S} )`

其中`ε_0 = 0.12 · max(√T*)`防止暗区过放大，阻尼增益`γ`初始为`0.50`并在连续2轮无改善时自适应衰减（`γ ← max(0.20, 0.65·γ)`）。

为以 CV 论文标准规范展示动态切换分支、内/外双环耦合与 Hold 监测机制，**图 2**并置给出了完整**中文运行时序流程图**与**三线表格式中文伪代码（算法 1）**：

![图 2 WS-OPMPC 动态闭环在线算法流程与标准 CV 论文伪代码](figures/fig0b_ws_opmpc_algorithm_flow.png)

```text
算法 1：WS-OPMPC 离轴动态闭环光束整形算法（文本对照版）
--------------------------------------------------------------------------------
输入：Stage 1 物理标定 {c_p, R_p, J, f_c, ROI}；实时目标流 {T*_t}
输出：最优控制相位 φ* 与闭环实测光场 I_meas
1:  初始化 512×512 硬件 ROI；执行 Stage 2A +1 级焦点亚像素对齐
2:  当 闭环会话运行 中 循环
3:    若 收到新目标规格 T*_t 则                     // 运行中随时触发热切换
4:      在 ROI 网格构造归一化目标 T* 与内缩 15% 核心掩膜 C
5:      若 与上一目标同形 则 φ ← φ*_{t-1} + 2π·(J⁻¹Δx)^T r
6:      否则                φ ← 无涡旋二次球面初相位(T*_t)
7:      T_eff ← T*；γ ← 0.50；Hold ← 假
8:      φ ← GPU_Adam(ℱ_θ, φ, T_eff, 步数=35)
9:    否则若 Hold = 真 则                           // 达标后轻量监测抗漂移
10:     轮询采帧 I_meas 并计算实测指标 m = (P, CV, EE, SNR)
11:     若 m.P < m*.P - 0.03 或 m.CV > m*.CV + 0.04 则 Hold ← 假
12:   否则                                          // 活跃 CITL 乘性预补偿反馈轮
13:     T_eff ← CITL乘性预补偿(T_eff, T*, I_meas, γ)
14:     φ ← GPU_Adam(ℱ_θ, φ, T_eff, 步数=18)
15:   结束条件
16:   GPU全板合成(φ, f_c, M_p) → 写 SLM；采帧 I_meas 并评估 m
17:   若 m 优于 m* 则更新 (φ*, m*)；否则连续停滞衰减 γ
18:   若 m.P ≥ 0.75 且 m.CV ≤ 0.35 且 m.SNR ≥ 10 则 Hold ← 真   // 达标早停
19: 结束循环
--------------------------------------------------------------------------------
```

### 2.5 GPU 全板合成提速与控制台集成

在Stage 2原型脚本实测中，CPU端对`1200×1920`面板执行`cos/sin`双线性插值与全板载波取模单轮耗费约`160 ms`（含整帧评估），加上CPU-GPU往返传输使每轮总耗时达`1.14 s`（中位数）。在随后集成进`beam_quality`桌面控制台的生产模块（[ws_opmpc_core.py](../../../src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py) 与 [ws_opmpc_bench.py](../../../src/ao_shaping/tools/slm/ws_opmpc/bench.py)）中，已将该过程全部迁至CUDA张量端（`F.interpolate` + `torch.atan2` + `torch.where`严格光瞳外归零 + `uint16`量化），并将之注册为[shell.py](../../../src/ao_shaping/gui/ccd/beam_quality/shell.py)第5页「离轴闭环」（[ws_opmpc_page.py](../../../src/ao_shaping/gui/slm/ws_opmpc_page.py)），支持运行中点击7种形状按钮或调节`Δx/Δy/半宽/半高`零重启热切换。

---

## 判定依据

全部定量门槛严格沿用采集前冻结的预注册计划[issue000_dynamic_closed_loop_shaping_plan_20261223.md](../../beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)，无事后放宽：
- **Stage 0–1**：零丢帧零饱和、双轴半径相对差`≤10%`、载波残差`≤3 px`、零级与ROI净距`≥120 px`、平场线性度`R² ≥ 0.99`。
- **Stage 2**：`+1`级硬件ROI扣除32 px四边中位数台基后，零饱和、`target_pearson_roi ≥ 0.75`、`ROI_SNR ≥ 10`、`EE_window ≥ 0.35`、`core_cv_bgsub ≤ 0.35`且较开环下降`≥15%`（同曝光交错`A–B–B–A`中位数）。
- **Stage 3**：中位单轮耗时`≤1.0 s`、相对3帧参考基线`dP ≤ 0.02`、`dCV ≤ 0.02`、`rel_l2 ≤ 0.05`、100轮连续运行零异常。
- **Stage 4**：D1连续轨迹达标率`≥7/8`且切换`≤3.0 s`；D2六形状突变达标率`≥5/6`且切换`≤5.0 s`；D3 300 s保持达标占比`≥90%`。
- **离轴提速线（2026-12-28 离线复核/审计与独立盲测）**：沿用上述同一冻结门与独立盲测契约，无任何事后放宽；v12 离线复核证据见 `data/debug/offaxis_closed_loop_1s_20261228/dev_support_12/`（仅公开目标与合成掩膜、未触碰封存/盲测数据、未操作设备），判定见该目录 `README.md`、`diagnostics.json` 与 `tests.log`；独立盲测见 `blind_holdout_02`/`blind_holdout_03` 的 `evidence.jsonl`。
- **离轴尺寸线阶段 0–1（2026-12-28 重跑）**：沿用同一组成形门（闭环 B 帧全体零饱和、`Pearson ≥ 0.75`、核心区 `CV ≤ 0.35`、`EE ≥ 0.35`、核心信噪比 `≥ 10`）与均匀度门（闭环 CV 相对开环降幅 `≥ 15%`），任档失败即停后续档；判据与门限一字未改。
- **曝光补充归档边界（已归档）**：11:11 轮阶段 0（10 档至 `0.20 ms`）因 `0.20 ms` 档饱和自判 `all_pass=false`，其 `0.20 ms` 档与独立探针现象如实保留为历史失败记录（详见下文）；随后 11:26 轮（`0.02–0.18 ms` 九档）全通过并作为阶段 1 参考基线。上述记录不构成对任何已冻结门限的放宽；阶段 1 当前结论按冻结规则判定为未通过、已按规则停机。

---

## 实验结果

### 3.1 Stage 0–1 物理标定基础与离轴工作区建立

| 阶段/项目 | 实测值 | 冻结门限 | 判定 |
|---|---|---|---|
| Stage 0 全幅50帧健康测试 | 零丢帧、零饱和、全幅`10.62 fps`；SLM `22030108`、`2π=993` | 零丢包、零饱和、身份一致 | **PASS** |
| Stage 1A 平场与线性度 | 零级`(1373, 929)`、FWHM `12×17 px`、曝光`0.100 ms`峰`2336`、4档`R²=0.99825` | `R²≥0.99`、零饱和 | **PASS** |
| Stage 1B 双轴刀口光瞳 | `x: 867.99 px, R_16_84=219.41 px`（2遍差`10.6 px`）；`y: 597.62 px, R_16_84=233.48 px`（2遍差`4.2/18.4 px`）；两轴差`6.03%` | 两轴半径差`≤10%` | **PASS** |
| Stage 1B 同心圆光阑交叉标定 | `r50=234.0 px`、`r80=415.4 px`、`r90=468.3 px`；`r=520 px`零级残余降至`6.1%`（图6a） | 交叉校验 | **PASS**（取`r_work=420 px`） |
| Stage 1C 载波2×2 Jacobian | `J=[[7596.9,-267.6],[279.7,7546.3]]`；RMS残差`1.62 px`、最大`2.29 px`（图6b） | 残差`≤3 px` | **PASS** |
| Stage 1C `+1`硬件ROI | 中心`(1356, 1402)`、`512×512`、距零级`473.2 px`（边界外`217 px`）；实测`90.36 fps`（提速`8.51×`） | 净距`≥120 px`、零重叠 | **PASS** |

### 3.2 模型前向预测 vs 真机实测光斑与控制相位（Stage 2）

图3展示了4种静态形状（`square`、`circle`、`cross`、`star`）下：**目标模板 `T*`**、**可微物理前向模型预测 `ℱ_θ(φ*)`**、**开环物理初值实测CCD**、**WS-OPMPC闭环实测CCD**、**实测下发提取的控制相位 `φ*`** 以及**水平中心1D强度剖面**：

![图 3 模型前向预测与真机实测光斑、相位及1D剖面对比图](figures/fig1_model_vs_measured_and_phases.png)

![图 3b Stage 2 四静态形状开环 vs 闭环真实 CCD 远场对比动图](figures/ws_opmpc_stage2_hw_farfield.gif)

从图3与下表定量统计可以清晰看出：
1. **模型与实测的高度空间一致性**：从真实下发面板灰度`s2_{shape}_best_gray.npy`反解的`256×256`控制相位送入`OffAxisPhysicalShaper.forward_roi_128`，模型预测分布与真实`512×512` CCD闭环光斑的相关系数达**`0.799–0.834`**，证明经过`2×2`载波雅可比`J`与亚像素焦点对准后，无神经网络的轻量物理前向模型已精准捕获光束衍射形状与尺度。
2. **CITL有效消除真机光路热点失配**：开环实测（第3列与1D剖面橙线）在四形状下均出现右下角强热点（峰值超目标平台`1.5–2.0×`，`CV = 0.586–0.658`），而经8轮CITL乘性预补偿闭环（第4列与1D剖面深红线）后，热点被精准压平并与黑色虚线目标轮廓紧密贴合，且控制相位（第5列）保持光滑连续、无光学涡旋奇点。

| 形状 | 模型-实测相关 `r(ℱ, I)` | 开环 `Pearson` | 闭环 `Pearson` | 开环 `Core CV` | 闭环 `Core CV` | CV降幅 | 闭环 `EE_window` | 闭环 `SNR` | 成形门 & 均匀度门 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `square` | 0.803 | 0.8048 | **0.9189** | 0.6442 | **0.3329** | **-48.3%** | 0.8998 | 90.8 | **PASS / PASS** |
| `circle` | 0.799 | 0.8035 | **0.9405** | 0.6582 | **0.3030** | **-54.0%** | 0.9069 | 109.5 | **PASS / PASS** |
| `cross` | 0.802 | 0.8347 | **0.9383** | 0.5855 | **0.3015** | **-48.5%** | 0.8687 | 188.1 | **PASS / PASS** |
| `star` | 0.834 | 0.8380 | **0.9535** | 0.5857 | **0.2590** | **-55.8%** | 0.8417 | 162.5 | **PASS / PASS** |

### 3.3 优化收敛轨迹、跨范式消融与延迟拆解

![图 4 收敛曲线、跨范式对照与每轮延迟拆解](figures/fig2_convergence_and_ablation.png)

- **快速收敛特性（图4a/4b）**：所有4种形状在`k = 3 ~ 5`轮CITL反馈内即实现`Pearson`跃升至`> 0.91`且`Core CV`穿过`0.35`门限线；其中`circle`在第5轮达到`CV = 0.285`，`star`在第6轮达到`CV = 0.253`。
- **跨范式压倒性优势（图4c）**：历史轴上`Transfer v4`（`-0.038`）、轴上`TargetPhaseNet net_tto`（`0.535`）及小半径门控`r=230 px`对照（`-0.017`）均受零级与光瞳失配制约无法跨过`0.75`门线；WS-OPMPC仅凭物理初值已达均值`0.820`，叠加CITL闭环进一步跃升至均值**`0.938`**。
- **每轮耗时拆解（图4d）**：相对旧版全幅MIL流程（`~6000 ms`），Stage 2原型（CPU面板插值）将每轮中位耗时压至`1137.3 ms`（其中GPU求解`370.2 ms`、CPU插值与评估`160.3 ms`、SLM写入`353.7 ms`、等待`200.4 ms`、CCD读出`17.5 ms`）；Stage 3纯硬件ROI循环实测中位周期**`523.6 ms (1.90 Hz)`**，P95 `534.8 ms`，100轮压测零饱和零丢帧。

### 3.4 Stage 3 吞吐与零串扰扫参

| `settle_s` (s) | `discard_n` | 单轮硬件耗时中位(ms) | 相对3帧基线 `rel_l2` | 最大 `dP` | 最大 `dCV` | 严格零串扰门 |
|---:|---:|---:|---:|---:|---:|---|
| 0.30 | 2 | 674.5 | 0.1444 | 0.0181 | 0.0250 | FAIL |
| 0.20 | 1 | 562.7 | 0.1120 | 0.0088 | 0.0208 | FAIL |
| 0.12 | 1 | 485.4 | 0.1569 | 0.0160 | 0.0306 | FAIL |
| 0.08 | 1 | 442.2 | 0.2481 | 0.0118 | 0.0400 | FAIL |

### 3.5 Stage 4 真实设备动态闭环（D1 / D2 / D3）

![图 5 Stage 4 D1连续轨迹与D2六形状突发切换实测结果](figures/fig3_stage4_d1_d2_dynamic_results.png)

![图 5b Stage 4 D1 连续轨迹与 D2 六形状突发切换真实 CCD 远场动图](figures/ws_opmpc_stage4_dynamic_hw.gif)

- **D1 连续轨迹（图5顶行，8路径点）**：在`512×512` ROI内连续平移（`Δx, Δy ∈ [-50, +50] px`）与宽高缩放（`55→85 px`），8/8路径点`Pearson`保持`0.906–0.947`、`EE_window`保持`0.835–0.897`，其中`wp3 (CV=0.341)`与`wp7 (CV=0.320)`在5轮内过`CV ≤ 0.35`门（大偏心点位`CV = 0.363–0.530`，耗时`4.6–6.5 s`）。
- **D2 六形状随机突发切换（图5中下两行及右柱状图）**：`square → cross → star → ring → dual_spot → triangle`连续切换中，**6/6全部取得大幅正净改善**（CV降`29.5%–64.3%`），**5/6（83.3%）同时通过`Pearson ≥ 0.75 & CV ≤ 0.35`质量门**：

| 序号与形状 | 切换耗时(s) | 开环 `P / CV` | 闭环 `P / CV` | CV降幅 | `EE_window` | `SNR` | 质量门(`P≥0.75 & CV≤0.35`) |
|---|---:|---|---|---:|---:|---:|---|
| 0 `square` | 10.70 | 0.8375 / 0.5580 | **0.9454 / 0.2856** | -48.8% | 0.8409 | 117.8 | **PASS** |
| 1 `cross` | 15.93 | 0.8367 / 0.5909 | **0.9372 / 0.2949** | -50.1% | 0.8184 | 182.0 | **PASS** |
| 2 `star` | 12.70 | 0.8214 / 0.6099 | **0.9549 / 0.2771** | -54.6% | 0.8236 | 164.3 | **PASS** |
| 3 `ring` | 14.51 | 0.8595 / 0.5148 | **0.9660 / 0.1838** | **-64.3%** | 0.7939 | 131.9 | **PASS** |
| 4 `dual_spot` | 13.98 | 0.8274 / 0.5794 | 0.9463 / 0.3698 | -36.2% | 0.8153 | 406.7 | FAIL（CV高0.02） |
| 5 `triangle` | 14.92 | 0.8838 / 0.4495 | **0.9125 / 0.3171** | -29.5% | 0.8237 | 158.2 | **PASS** |

- **D3 300 s 抗漂移保持（图6c）**：连续285帧零饱和，`Pearson`全程稳守`0.8543–0.90+`（中位`0.8835`），系统在第145–160 s检测到漂移并自动执行6次闭环纠偏拉回稳态；因初始基线`CV = 0.3604`略超`0.35`，`CV ≤ 0.35`保持占比为`77/285 (27.0%)`。

![图 6 Stage 1物理标定基础与Stage 4 D3 300s抗漂移保持](figures/fig4_stage1_calib_and_d3_hold.png)

### 3.6 离轴提速线离线复核、独立盲测与离轴尺寸线阶段 0–1（2026-12-28）

- **离轴提速线 v12 离线复核与审计**（证据：`data/debug/offaxis_closed_loop_1s_20261228/dev_support_12/`，`README.md`、`diagnostics.json`、`tests.log`、`sha256.txt`、`ruff.log`）：仅使用公开目标与合成掩膜，未访问封存/盲测数据、未操作设备，结论只支持离线仿真。封存清单 `sha256.txt` 共 297 条哈希逐条复核全部一致（0 缺失、0 不匹配）。公开回归 13 目标共 156 次运行：快速法与默认初相重叠法各 39/39 通过（最长分别约 827 ms、819 ms）；同曝光 `A–B–B–A` 复核 26/26；基线与二次串行各 36/39 通过（孔洞与未知形状目标超时，冷运行末个评价帧均为支持域通过、质量未过）；冻结程序判定 39/39 配对等价，总耗时差中位数 `−43.7 ms`，双方均通过的对子中 36 对里有 31 对提速（差值中位数 `−43.4 ms`），双方三次均通过的 12 个目标中 11 个配对耗时差中位数为负，斜线目标慢 `19.1 ms`；合成组仅 4 对双方通过，不以其余对证明提速。孔洞泄漏修复：带孔双分量目标开环 `0.340` → 首次反馈 `0.129`（修复前首次反馈 `0.560`），单孔圆盘 `0.735` → `0.225`，两种重叠法通过次数由 `7/9, 4/9` 升至 `9/9, 9/9`，累计评价帧 `37, 37` → `25, 26`；差分反馈至少 36 步、小核心首次反馈至少 96 步，公开组与合成组快速法最晚首次反馈分别在 `704.8 ms`、`837.8 ms` 完成；定向测试 `60 passed`，`ruff` 与 `compileall` 退出码均为 0。审计同时剔除参数遮蔽的临时扫描（五组实际均 12 步）与临时替换求解器试验（日志步数不代表实际步数）。
- **独立盲测 `blind_holdout_02`（v11，14 例）**：准入 9 例（B01/B07/B09/B11/B14 未过 plan/support 准入）；9 例中仅 B10、B12 通过（`exit=0`）；B02/B03/B04/B05/B06/B08 仅相对速度失败（`exit=4`，配对质量与仿真质量/时限均通过，配对中位差 `+119.4 ~ +155.4 ms`）；B13 同时失败质量、相对速度与时限（`exit=13`，配对中位差 `+176.4 ms`；其 `fast` 与 `default_overlap` 各 3 次重复均 `failed_timeout`、`gate=False`、`support_ok=False`，`baseline` 与 `quadratic_serial` 各 3 次通过，`elapsed≈896.6 ms`）。该轮整体未通过。
- **独立盲测 `blind_holdout_03`（CUDA 离线盲测，14 例，combined 指纹 `8b11132c…`）**：准入 9 例（C02/C03/C05/C12/C14 未过 plan/support 准入）；9 例配对质量 27/27 等价、`fast` 配对 27/27 通过；9 例中 C06/C07/C08/C09/C10/C11/C13 全过（`exit=0`）；C01 与 C04 仅相对速度失败（`exit=4`，质量/配对质量/完整性/时限均通过，配对中位差分别 `+17.78 ms`、`+186.35 ms`）；该轮 9 例中 7 例全过、2 例仅相对速度未过。
- **离轴尺寸线阶段 0 重跑**（证据：`data/debug/offaxis_size_onsite_20261225/stage0_20261228T021313Z/record.json`）：退出码 0、`errors=[]`、`pass_conditions.all_pass=true`、`identity_passed=true`；9 档曝光 `0.02–0.18 ms` 严格非降（`max_adjacent_drop=-0.0759`），全程零饱和（峰值 `428→2736 ADU`）；推荐窗口 `[0.10, 0.12, 0.14, 0.16, 0.18] ms`；零级均值 `[1350.0, 920.67]`（512 ROI 中心 `[1350, 921]`）；锁干净释放（`lock.released=true`、`release_evidence.lock_free_after=true`）；阶段 0 脚本 sha256 `7a0eea59…b3332` 与阶段 1 脚本冻结常量一致。
- **离轴尺寸线阶段 1 历史失败轮（10:22，0.18 ms）**（证据：`data/debug/offaxis_size_onsite_20261225/stage1_20261228T022214Z/record.json` 与同目录 `REPORT.md`）：退出码 1、`errors=[]`；自动选中工作曝光 `0.18 ms` 且全程同曝光；仅运行 `75 px` 档（`100/125/150 px` 未运行）：8 轮闭环 `closed_cv_mean=0.3612`（门 `≤0.35`，未过）、闭环均值 `SNR=9.7576`（门 `≥10`，未过）、`Pearson=0.8741`（过）、`EE=0.6934`（过）、`saturated_px_max=0`、`zero_saturated=true`、ABBA 饱和项 6 项全 0、`cv_drop_ratio=0.37132`（均匀度门 `≥15%` 为 true）、`shaping_gate=false`、`tier_pass=false`（最佳轮 r3 `CV=0.357`、`SNR=10.6244`、`Pearson=0.8704`）；三帧 B 逐帧判定为 `B1` 全过、`B2` 未过 `CV` 与 `SNR`、`B5` 未过 `CV`，三帧未全部过门；`pass_summary.stop_reason` 为“档位 75px 门禁失败（成形门=False, 均匀度门=True）→ 停止后续档位”。**判读**：该轮在 75 px 档成形门未过，按历史失败轮保留；不得据此暗示放宽门限或改写冻结判据。
- **历史轮次保留**：阶段 0 首轮 `stage0_20261228T013518Z`（5 档 `0.02–0.10 ms`，推荐 `[0.06, 0.08, 0.10] ms`，`all_pass=true`）与阶段 1 旧轮 `stage1_20261228T014036Z`（工作曝光 `0.08 ms`，75 px 档 `closed_cv_mean=0.4147`、`SNR=5.0284`、`Pearson=0.8595`、`EE=0.6245`、`tier_pass=false`，`B1/B2/B5` 三帧均未过 `CV` 与 `SNR` 门）按历史记录保留，不回填为新轮结论。
- **阶段 0 曝光上探归档（11:11 轮，非通过基线）**（证据：`data/debug/offaxis_size_onsite_20261225/stage0_20261228T031147Z/record.json`）：`dry_run=false`、`execute=true`、`errors=[]`、`identity_passed=true`；10 档曝光 `0.02–0.20 ms` 严格非降（`max_adjacent_drop=-0.0625`），其中 `0.20 ms` 档第 5 次重复 `ladder_200ms_r4.npy` 出现 6 个饱和像素（`peak_raw=4016.8`），`ladder_analysis.saturated_steps_ms=[0.2]`、`zero_saturated=false`、`pass_conditions.all_pass=false`，其余项为 `zero_order_reproducible=true`、`roi_reproducible=true`、`ladder_monotonic=true`；推荐窗口缩为 `[0.08, 0.10, 0.12, 0.14, 0.16] ms`；零级均值 `[1356.0, 926.0]`、3 次重复散布 `0.0 px`（零级参考曝光 `0.08 ms`）；`SHA256SUMS` 57/57 逐条通过；锁干净释放（`lock.released=true`、`release_evidence.lock_free_after=true`）；记录无 `exit_code` 字段及独立 `.log`/`.exit`。该轮脚本 sha256 `c88429c4…`（较 10:13 通过轮 `7a0eea59…` 多一个 `0.20 ms` 阶梯档）；与 10:13 轮同台对照，`0.08 ms` 峰值 `1363.6→1718.8 ADU`、`0.10 ms` 峰值 `1687.8→2085.8 ADU`，零级中心 `[1350.0, 920.67]→[1356.0, 926.0]`（`+6.0/+5.33 px`，两轮零级参考曝光分别为 `0.10/0.08 ms`）。**判读**：该轮自判 `all_pass=false`，仅作历史诊断归档保留，其后 11:26 九档全通过轮覆盖为当前阶段 0 基线，不改变阶段 1 未通过/停机结论。另记独立探针 `0.2/0.5/1.0 ms` 峰值 `3927/4095/4095`（`0.2 ms` 未饱和），与阶梯 `0.20 ms` 档饱和现象并存，仅如实记录脚本与测量差异，不作门限解释或放宽。
- **阶段 0 复测通过轮（11:26，当前阶段 0 基线）**（证据：`data/debug/offaxis_size_onsite_20261225/stage0_20261228T032606Z/record.json`）：`dry_run=false`、`execute=true`、`errors=[]`、`identity_passed=true`、`pass_conditions.all_pass=true`；9 档曝光 `0.02–0.18 ms` 严格非降（`max_adjacent_drop=-0.1076`），全程未饱和（峰值 `577.8→3646.6 ADU`），`ladder_analysis.saturated_steps_ms=[]`、`zero_saturated=true`；推荐窗口 `[0.08, 0.10, 0.12, 0.14] ms`；零级均值 `[1356.33, 926.0]`、3 次重复散布 `0.471 px`（重复曝光 `[0.08, 0.10, 0.08] ms`）；独立探针 `0.2/0.5/1.0 ms` 峰值均为 `4095`（均饱和）；`SHA256SUMS` 52/52 逐条通过；锁干净释放（`lock.released=true`、`release_evidence.lock_free_after=true`）；脚本 sha256 `7a0eea59…b3332`。**判读**：该轮全项通过，覆盖 11:11 的 `all_pass=false` 归档并作为阶段 1 的 `stage0` 参考；11:11 失败事实保留为历史记录。
- **阶段 1 设备占用中止轮（11:32:09，不计有效轮次）**（证据：`data/debug/offaxis_size_onsite_20261225/stage1_20261228T033202Z/record.json` 与同目录 `REPORT.md`）：`exit_code=2`、`errors=["RuntimeError: 检测到其他进程正在占用台架设备: pids=[31940, 84160]"]`、`tiers_run=0`、`tiers=[]`、`frames=[]`、`lock={}`（未获取锁）；`SHA256SUMS` 5/5 通过；脚本 sha256 `be924bba…`。**判读**：属设备占用中止，不得作为实测失败或有效轮次，也不参与门禁统计。
- **离轴尺寸线阶段 1 最新实测轮（11:32:33，75 px，0.14 ms）**（证据：`data/debug/offaxis_size_onsite_20261225/stage1_20261228T033224Z/record.json`、同目录 `REPORT.md` 与 `frames/`；`stage0` 参考为 `stage0_20261228T032606Z/record.json`）：`exit_code=1`、`errors=[]`；自动选定工作曝光 `0.14 ms` 且全程同曝光（在窗候选 `0.10/0.12/0.14 ms`，选中峰值 `2949.0`、重复散布 `51.92`）；仅运行 `75 px` 档（`100/125/150 px` 未运行），8 轮闭环完成，`pass_summary` 为 `tiers_run=1`、`all_tiers_passed=false`、`first_failed_half_px=75.0`、`stop_reason="档位 75px 门禁失败（成形门=False, 均匀度门=True）→ 停止后续档位"`；ABBA 顺序 `["A","B","B","A","A","B"]`，6 项饱和全 `0`，`zero_saturated=true`。
  - **均值口径**（三个 A 帧 `A0/A3/A4` 与三个 B 帧 `B1/B2/B5` 的逐指标均值）：开环 `open_mean` 为 `Pearson=0.8058`、`CV=0.5889`、`SNR=14.0864`、`EE=0.6984`、`core_mean_bgsub=20.8845`、`total_excess=594987`、`peak=78`；闭环 `closed_mean` 为 `Pearson=0.8953`、`CV=0.3312`、`SNR=7.4321`、`EE=0.6241`、`core_mean_bgsub=11.0188`、`total_excess=397559.67`、`peak=43`。单次开环初始帧 `open_init` 为 `Pearson=0.7984`、`CV=0.6079`、`SNR=14.0235`、`EE=0.696`、`peak=86`，不等同于三帧均值 `open_mean`。闭环均值 `CV` 已过 `≤0.35`，但均值 `SNR=7.4321` 未过 `≥10`；`cv_drop_ratio=0.4377≥0.15`，故 `uniformity_gate=true`。
  - **逐帧 B 门禁（成形门）**：三帧 B 全部零饱和（`saturated_px=0`）、`Pearson≥0.75`、`CV≤0.35`、`EE≥0.35`，但均只差核心信噪比：`B1` `P=0.8966`、`CV=0.3270`、`SNR=7.4148`、`EE=0.6219`；`B2` `P=0.8915`、`CV=0.3356`、`SNR=7.1360`、`EE=0.6158`；`B5` `P=0.8979`、`CV=0.3309`、`SNR=7.7453`、`EE=0.6347`；三帧均失败 `SNR≥10`，因此 `shaping_gate=false`、`tier_pass=false`。
  - **最佳轮口径**：8 轮中按 `composite_score=2*Pearson-1.2*CV+0.8*EE`（不含 SNR）选出的 `closed_best` 为 `r3`（`composite=1.8720`、`P=0.8949`、`CV=0.3564`、`SNR=8.0565`、`EE=0.6374`、`sat=0`）；该轮同时未过 `CV≤0.35` 与 `SNR≥10`，且 `shaping_gate` 的判定依据是三帧 B 逐帧门而非最佳轮综合分。**阶段 1 当前结论：未通过、已按规则停机**；`SHA256SUMS` 23/23 逐条通过，锁干净释放（`release_evidence.lock_free_after=true`、哨兵清除），脚本 sha256 `be924bba…`。
  - **闭环 SNR 下降的直接度量与能量账**（原帧离线诊断复算，非冻结判定指标；冻结判定仍以 ROI 口径三帧 B 门禁为准）：`roi_snr = core_mean_bgsub / max(bg_sigma, 0.5)`；本轮 `bg_sigma` 在开环/闭环均值中恒为 `1.4826`，`core_mean_bgsub` 由 `20.8845` 降至 `11.0188`（`-47.2%`），`SNR` 由 `14.0864` 降至 `7.4321`（`-47.2%`），故直接度量原因是核心区扣台基均值下降而非背景噪声估计变化。能量账：ROI 总超额 `594987→397559.7`（`-33.2%`），全幅超额 `2710800→2602844`（`-4.0%`），ROI 外超额 `2115813→2205284`（`+4.2%`）；核心区占 ROI 能量约 `48%→38%`，ROI 内损失约 `85%` 落在目标支撑域（EE 窗口）。历史两轮同模式：`014036Z` `SNR 9.8654→5.0284`（`-49.0%`，`core_mean 14.6265→7.4551`，ROI `-29.6%`，全幅 `-3.0%`）；`022214Z` `SNR 22.3867→9.7576`（`-56.4%`，`core_mean 33.1906→14.4666`，ROI `-44.1%`，全幅 `-7.4%`）。共同直接特征是闭环提高 `Pearson`、降低 `CV` 的同时核心/ROI 能量下降，更多能量出现在 ROI 外/其他空间成分，全幅总能量仅小幅下降。**证据边界**：现有 ROI 指标、记录日志与相位文件只能定位到能量从核心/ROI 移出或被重新分布，不能唯一区分高阶衍射、散射、零级分量或 SLM 调制效率变化等物理根因；CITL 相关性只作观测关联，不写成已证因果。
- **失败运行记录**：`stage0_20261228T021125Z` 因进程环境缺少 `gxipy` 相机 SDK 记录 `CameraError`，0 帧、`EXIT=2`，仅保留为失败运行记录，不构成测量证据。

---

## 讨论

1. **为什么轻量可微物理 + 实测负反馈胜过纯黑箱深度学习**：本台架`1064 nm`物理传播在受照光瞳内高度遵循标量衍射规律，仅需实测`2×2`载波矩阵`J`与`r_work=420 px`光瞳即可实现`r ≈ 0.80–0.83`的前向保真预测，从而把困难的「逆向相位求解」转化为有物理保证的局域凸化问题；剩余15%–20%的非理想照明与静像差残余则由CITL实测负反馈在3–5轮内精准消除，彻底避开了纯黑箱网络因缺乏真实监督标签而导致的泛化崩溃。
2. **未通过严苛门的工程局限与直接解法**：
   - **D2切换耗时10.7–15.9 s**：采集脚本原型的CPU面板插值与固定5轮运行无早停造成冗余时间；集成进`beam_quality`控制台的[ws_opmpc_core.py](../../../src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py)已实现全GPU面板合成（省~150 ms/轮）与达标早停（约3轮收口），预期可将切换压向`2–4 s`（待下一轮实机复测确认）。
   - **Stage 3单帧`rel_l2 = 0.11–0.14`**：即使在`0.30 s`参考档位仍存在`14.4%`波动，源自1064 nm激光短期散斑/功率波动，液晶真实未翻转拐点处于`0.08 s`（跳升至`0.248`）与`0.12 s`之间。
   - **D1大偏心与D3保持态CV**：后续需在目标偏心时引入闪耀效率斜坡预补偿，并在进入保持态前强制收敛至`CV ≤ 0.30`以留足`0.05`稳定余量。
   - **盲测遗留失败模式与离线边界**：`blind_holdout_02` 的 B13 同时失败质量、相对速度与时限；`blind_holdout_03` 未复发，但“未复发≠已修复”，仍待针对质量门失败的定向复验；v12 离线复核（仅公开目标与合成掩膜）与盲测结论均只支持离线仿真，不构成实机结论。
   - **离轴尺寸线阶段 1 停机边界**：最新实测轮在 75 px 档成形门未过（三帧 B 逐帧仅核心信噪比未过 `10`；均值 `CV=0.3312` 已过、`SNR=7.4321` 未过；最佳轮 `r3` 的 `CV=0.3564` 与 `SNR=8.0565` 两项未过）、均匀度门已过（`cv_drop_ratio=0.4377`），已按“任档失败即停后续档”停机；`100/125/150 px` 档未运行。以上为冻结判据下的当前结论，不构成判据放宽。
3. **口径边界声明**：本报告主指标全部在离轴`+1`级`512×512`硬件ROI扣除四边台基口径下测量；历史轴上全幅未扣减冻结三指标保持不变，本实验不构成对任何历史轴上报告的翻案。
4. **与 Transfer Shaping 及经典文献/开源算法的横向对比**：
   - **对比对象与证据分层**：将本工作主算法 **WS-OPMPC**（实测确认）与同日落地的神经网络探索 **ResidualFourierGSNet**（`src/ml/gsnet/model.py`，纯离线模型空间仿真、未上机）以及既有 **Transfer Shaping**（`src/ao_shaping/tools/slm/transfer/workflow.py` + `PhysicalForwardFit` + `DifferentiableUniformityOptimizer`，10-23 离焦实测与 12-22 `Transfer v4` 离线审计）和领域内五大经典/开源流派并列比较（详见[现状综合评估](../dynamic_closed_loop_shaping_review_20261223/README.md)、[文献调研](../../papers/beam_shaping_papers_20260925/literature_survey.md)、[两级方法论文手稿](../../papers/paper_gs_refine_experiment.md)、[PINN-shaper 复现](../pinn_upstream_repro_20261216/README.md)与[三形状离焦复现](../multishape_capability/physical_multishape_reproduction_20261023.md)）：

| 对比维度 | Transfer Shaping（旧基线） | WS-OPMPC（本文新主算法） | ResidualFourierGSNet（并行离线分支） |
|---|---|---|---|
| **工作区与零级隔离** | 轴上/近轴窗口，未调制零级与~15 counts 台基留存视场（`Transfer v4` 空场 `CV=0.00277`, `EE=7.40e-5`, `Pearson=-0.0384`） | **+1 级离轴 `512×512` 硬件 ROI**（距零级 `473.2 px`）+ `r_work=420 px` 硬门控置零 + 扣 32 px 四边台基 | 仅 64×64 仿真标量远场，未建零级直射泄漏与硬件 ROI |
| **前向标定成本** | 拟合 14 物理标量 + NNLS 增益/背景 + 离散展宽；每次换路需 24+ 探针与数十秒拟合 | Stage 1 实测 `2×2` 载波矩阵 `J`（RMS `1.62 px`）+ `BilinearFFTIndex`，无需 24 探针重拟合即达 `r=0.799–0.834`；闭环内 7 维无 Autograd 在线微调 | 纯 CNN 策略（无第二次 FFT 与在线物理参数辨识） |
| **初值与闭环反馈律** | GS(80步)或 `--seed-run` 迁移；加性局部代理 `I_A1/t + F(φ)-F(φ_A)` 受 `step_rms_cap≤0.2 rad` 与 `A–B–B–A` 限制 | 同形解析平移热启动 / 跨形无涡旋二次球面初相位 + CUDA Graph 解析 Wirtinger 优化 + **CITL 乘性目标预补偿** | 输入 `(T_norm, I_norm - T_norm)` 直接输出 `δφ`，5 步包裹更新（无在线梯度） |
| **硬件周期与实测/离线表现** | 全幅 `~5.1–6.0 s/轮`（总会话 `~209 s`）；10-23 离焦闭环三形状 CV 降 `22.3%–42.8%`（`0.333–0.475`），12-22 审计 `NO-GO` | ROI `90.36 fps`，Stage 3 周期中位 **`523.6 ms (1.90 Hz)`**；Stage 2 **4/4** 达标（`Pearson 0.919–0.954`, `CV 0.259–0.333`），D2 **5/6** 达标（`ring CV 0.184`） | 推理毫秒级；离线留出五步终点 `EE=0.3774, CV=1.2861, Pearson=0.2712`（未见三角形 `EE=0.0166, Pearson=-0.0590`），暂未上机 |
| **核心优势与短板** | **优**：显式拟合大离焦与 Noll 5–11；**劣**：易陷零级/空场死锁、I/O 与拟合极慢、难实时换形 | **优**：隔离零级、抗照明斜坡、无涡旋且支持热切换；**劣**：受 `+1` 级闪耀滚降约束、尚需压低切换耗时与单帧散斑 `rel_l2` | **优**：单步前向无在线迭代、闭环增量形式潜力；**劣**：跨未见形状族泛化弱，缺真机配对监督数据 |

   - **与经典文献及开源项目五大流派优劣对比**：
     1. **经典 GS / 反馈 GSW / 最优传输初值**（Gerchberg–Saxton 1972、Fienup HIO、Pang 2019、Kim 2019、Wang 2024、Swan 2025 `Opt. Express`）：纯 GS 免训练且建立大尺度轮廓快，但随机初值易引光学涡旋、且本台架实测加权/HIO/自适应 GS 均劣于普通 GS；WS-OPMPC 吸收了 Pang 2019 球面无涡旋初相与 Kim 2019 / Wang 2024 乘性 CCD 反馈思想，并用 GPU 可微物理与 TV 正则联合优化均匀度，后续可引入 Swan 2025 最优传输初值改善 `dual_spot` 等多斑拓扑。
     2. **无模型 SPGD 与两级 GS+SPGD**（Vorontsov 1998、Yang 2020 M-SPGD、Cheng 2022 NES、`paper_gs_refine_experiment.md`）：SPGD 完全免前向模型，但 576 自由度实测接受率仅 `0.487`、能量跌至 `16%`，两级 12×12 细化实测仅稳态提升 `+0.0043`；WS-OPMPC 将搜索留在 GPU 解析 Wirtinger 端，每轮仅耗 1 帧采图，效率显著更高，低维 SPGD 保留作前向失效兜底。
     3. **开源可微光学框架**（TorchOptics `arXiv:2411.18591`、DeepLens、DFlat、Odak、SVETlANNa、LightPipes、Zhang 2025 `PRApplied`、Haim 2025 `Nat. Photon.`）：开源库物理器件覆盖全面、适合通用离线协同设计，但缺乏针对真实 LCOS SLM 台架的实测 `2×2` 载波雅可比对齐、硬件 ROI 扣台基、CUDA Graph 原地优化与 CITL 在环负反馈；WS-OPMPC 属于面向真实 SLM 闭环的工程特化实现。
     4. **PINN / 深度展开 / 端到端逆向网络**（`pinn-shaper` `arXiv:2607.18012`、`FourierGSNet` `Adv. Photonics Nexus 2026`、DeepCGH、SiSPRNet、Deep-CDI）：`PINN-shaper` 在理想仿真下效率达 `0.9998`、相位极光滑，但单目标训练耗时长（DT `354.5 s`、星形 `85.6 s`）难实时换形；深度网络推理仅 `~10 ms`，但因缺真实 `(帧, 目标)→相位` 配对数据与域偏移，在真机 16 路审计中普遍未过门（`FourierGSNet` `0/6` 劣于零相位、`TargetPhaseNet` `0/10` 联胜失败）。WS-OPMPC 先以物理闭环在真机积累 `(I_roi, T*, φ*)` 四元组，未来可反哺神经网络作 10 ms 热启动提议器。
     5. **无波前传感器强化学习**（Parvizi 2023、Durech 2021、Gutierrez 2024、Li 2025 `Light Sci. Appl.`、本仓库 SAC 44 runs）：RL 擅长连续时序湍流抑制与黑箱在线适应，但在高维 SLM 像素空间探索代价高（`ResidualFourierGSNet` PPO 微调仅 `+0.0167` EE 且 `CV` 略升 `+0.0729`），不如物理梯度与低维解析热启动适配有寿命/冷却约束的 1064 nm 台架。

---

## 结论

1. **架构与物理路线验证成立**：WS-OPMPC（实测`2×2`载波`J` + 扩至`420 px`受照光瞳门控 + 无涡旋平滑初相位 + 可微物理正向 + CITL乘性预补偿 + `512×512`硬件ROI）在真实1064 nm台架上全面打通，Stage 0–2 **4/4**静态形状与Stage 4 D2 **5/6**动态突变形状达到高相关（`0.91–0.97`）与高均匀度（`CV 0.18–0.33`）。
2. **严苛全门总结论**：因Stage 3单帧串扰`rel_l2`未过`0.05`、D2原型切换耗时未过`5.0 s`及D1/D3严苛`CV ≤ 0.35`占比未全过，按预注册严苛全门口径记为**未达标**。
3. **软件集成落地**：GPU加速全板合成与热切换会话引擎已集成至`beam_quality`控制台第5页「离轴闭环」，并全部通过25项离线与离屏Qt测试，可直接用于下一轮提速复测与真实动态配对数据采集飞轮。
4. **离轴提速与尺寸扩展线现状（2026-12-28）**：v12 离线复核通过公开回归与定向测试，但仅支持离线仿真结论；独立盲测 `blind_holdout_03` 准入 9 例中 7 例全过、2 例仅相对速度未过；离轴尺寸线阶段 0 复测九档（`0.02–0.18 ms`）全通过（`all_pass=true`）；阶段 1 最新实测轮（11:32，`0.14 ms`，75 px）成形门未过、均匀度门已过，三帧 B 逐帧仅核心信噪比未过 `10`（均值 `closed_cv_mean=0.3312`、`SNR=7.4321`、`Pearson=0.8953`、`EE=0.6241`，`shaping_gate=false`），已按规则停机；11:32:09 设备占用中止轮 0 帧不计有效轮，11:11 阶段 0 的 `0.20 ms` 饱和失败归档作为历史保留。按严苛全门口径仍记为**未达标**，需继续优化后复测。

---

## 复现

```powershell
# 1) 离线自检（不触碰硬件）
.venv\Scripts\python.exe scripts\slm\dynamic_closed_loop_stage01_20261223.py
.venv\Scripts\python.exe scripts\slm\dynamic_closed_loop_ws_opmpc_20261223.py

# 2) 重新生成本报告全部 CV 论文级对比图（只读 data/debug 归档数据）
.venv\Scripts\python.exe scripts\slm\generate_ws_opmpc_20261223_figures.py

# 3) 启动集成控制台（含第 5 页「离轴闭环」）
.venv\Scripts\python.exe -m ao_shaping.gui.ccd.beam_quality.shell

# 4) 实机复跑命令（需人工授权与设备空闲；两次会话间隔须遵守 >200s 纪律）
.venv\Scripts\python.exe -u scripts\slm\dynamic_closed_loop_stage01_20261223.py --execute --wait-until-idle 3600 --post-acquire-delay-s 210
.venv\Scripts\python.exe -u scripts\slm\dynamic_closed_loop_ws_opmpc_20261223.py --execute --stage1-record data\debug\dynamic_closed_loop_20261223\stage01_20261223T124749Z\record.json --wait-until-idle 3600 --post-acquire-delay-s 210 --hold-seconds 300

# 5) 离轴尺寸线阶段 0/1 实机命令（需人工授权与设备空闲；当前阶段 1 门禁未过已按规则停机，下列为 11:26 基线与 11:32 最新实测轮的实际命令）
.venv\Scripts\python.exe scripts\slm\offaxis_stage0_calib_20261225.py --execute --out data/debug/offaxis_size_onsite_20261225/stage0_20261228T032606Z --wait-until-idle 3600 --post-acquire-delay-s 210
.venv\Scripts\python.exe scripts\slm\offaxis_stage1_verify_20261225.py --execute --stage0-record data/debug/offaxis_size_onsite_20261225/stage0_20261228T032606Z/record.json --stage1-record data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json --out data/debug/offaxis_size_onsite_20261225/stage1_20261228T033224Z --wait-until-idle 3600 --post-acquire-delay-s 210 --slm-number 1
```

- **原始证据**：`data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/`与`data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z/`（均含`record.json`、`device_release.json`、原始`.npy`与`SHA256SUMS`）；离轴提速线证据：`data/debug/offaxis_closed_loop_1s_20261228/dev_support_12/`；离轴尺寸线证据：`data/debug/offaxis_size_onsite_20261225/`（阶段 0 通过基线 `stage0_20261228T032606Z/`、阶段 1 最新实测轮 `stage1_20261228T033224Z/`；阶段 1 设备占用中止轮 `stage1_20261228T033202Z/`（0帧）；保留的历史轮 `stage0_20261228T013518Z/`、`stage0_20261228T021313Z/`、`stage1_20261228T014036Z/`、`stage1_20261228T022214Z/`；11:11 曝光上探失败归档 `stage0_20261228T031147Z/`（`all_pass=false`）；失败运行记录 `stage0_20261228T021125Z/`（缺相机SDK、0帧））；两轮独立盲测证据：`blind_holdout_02/runner/cuda_offline_once/evidence.jsonl` 与 `blind_holdout_03/runner/cuda_offline_once/evidence.jsonl`（仓库外 `AO-private` 私密目录保存，不入库）。
