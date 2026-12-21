# 闭环光束整形：文献检索 × 实验结果 × 优化建议（2026-10-14）

> **本文件性质**：人工撰写，**不含任何新测量**。§1 的全部数字来自本仓库已归档的
> 实验/离线报告（相对链接见各节），§2 文献数字经 CrossRef DOI 逐条核实（文末附验证
> 链接），§3 为**提案**（按收益/成本排序，未在本实验系统逐条验证）。
> **本文档不改任何代码**；§5 的改进清单以 GitHub issue 形式单独立项（见文末 issue 号）。

## 0. 一句话

闭环整形当前的瓶颈**不是 GS/SPGD 搜索本身**（GS 金标已逼近纯相位 SLM 的理论上限，
SPGD 增量可忽略且被慢漂移污染），而是**物理预测模型的保真度**（freeform 验证集比 Zernike 验证集
低 0.05–0.09、freeform 残差 NRMSE 0.677–0.800）与**几何/像差的静默耦合**（几何误差被
Zernike 拟合吸收后由 Step B 固化）。提效的正确顺序是：先把已有 LUT/串扰标定接进物理预测模型
（P0-1），再上几何哨兵 + 一致性校验（P0-2/3），然后才谈加迭代/加模型自由度。

## 1. 现状与瓶颈诊断（全部数字取自本仓库报告）

实验系统：Santec SLM #1 + Daheng CCD，λ=1064 nm，100 px 均匀方形目标。关键报告：
[model_in_loop_live_20261014.md](../../../../report/shape_trials/model_in_loop/model_in_loop_live_20261014.md)、
[gs_refine_live_20261012.md](../../../../report/shape_trials/gs_refine/gs_refine_live_20261012.md)、
[online_recal_efficiency.md](../../../../report/shape_trials/online_recal_efficiency/online_recal_efficiency.md)、
[gs_golden_reference.md](../../../../report/shape_trials/gs_golden_reference/gs_golden_reference.md)、
[gs_refine_fwdmodel_calibration.md](../../../../report/shape_trials/gs_refine_fwdmodel/gs_refine_fwdmodel_calibration.md)。

| 项 | 数值 | 来源报告 | 含义 |
|---|---|---|---|
| model-in-loop 验证集相关性（smooth/Zernike） | 0.81–0.84 | model_in_loop_live_20261014 | 物理 Zernike 物理预测模型在低阶族上可用 |
| model-in-loop 验证集相关性（freeform） | 0.75–0.78 | 同上 | **freeform 比 Zernike 低 0.05–0.09**，Zernike 子空间表达不了 freeform 残差 |
| freeform 残差 NRMSE | 0.677–0.800（smooth/Zernike 0.458–0.524） | model_in_loop_next_steps_20261013 | 残差集中在全频随机相位族 |
| 五形状实测 CV / EE | 0.577–0.863 / 0.622–0.830 | model_in_loop_live_20261014（五形状表） | 仍为散斑团，未达均匀实心；五角星仅比平场高 0.0228 |
| U-Net 冻结/2 探针微调（真实帧验证集相关性） | −0.04…+0.04（≈0.030±0.041） | model_in_loop_live_20261014 / next_steps | **U-Net 不能替代物理预测模型进闭环** |
| GS 金标（仿真上界，n_iters=200） | 质量分 0.8543，CV 0.4276，EE 0.9137 | gs_golden_reference | 仿真里 GS 已逼近纯相位 SLM 上限；硬件 GS 输给平场 |
| plain GS 12 轮 + SPGD（实验，0.05 ms） | GS 0.7743 → SPGD 12 轮 0.7783 | gs_refine_live_20261012 | SPGD 增量仅 ~0.004，30 轮分布双峰 |
| weighted / hio-weighted / adaptive-feedback GS | 0.7167 / 0.7618 / 0.6567 | gs_refine_live_20261012 | 均**低于 plain GS**，当前保留 plain |
| 400 步 Step B vs 80 步 | 400 步模型内损失更低、实验 CCD 更差 | model_in_loop_next_steps_20261013 | **过拟合，加步数不可靠** |
| 物理预测模型标定后相关性 | +0.867（平场 0.944 / GS 0.789） | gs_refine_fwdmodel_calibration | 残差为杂散光 + 真实相位分辨率，**非简单低通可解释** |
| 几何 42 点 sweep vs 3 写入门哨兵 | 43 写入 / 哨兵 3 写入（便宜 14×） | online_recal_efficiency §4 | 光路未动时不该触发全量重标定 |
| TILT_SHIFT_SCALE=7400 赋值副本 | 4 处（已修：下沉 `utils/slm/bench_constants.py`，余 1 处） | online_recal_efficiency §3 | 曾「光路一动只改一处，另 3 处静默过期」；现单点定义 [#122](https://github.com/ywzhang909/AO-shaping/issues/122) |
| 14 低阶 Zernike 在线适配（仿真） | 低阶漂移 Δcorr +0.402（4 帧饱和）；高阶漂移无净增益 | fast_recal_adapter §3 | 是「低阶」赌注，非通用回退 |

**三个根因（按影响排序）**：

1. **几何/像差静默耦合**（[online_recal_efficiency §1](../../../../report/shape_trials/online_recal_efficiency/online_recal_efficiency.md)）：
   Step A 把几何误差"解释"成 Zernike，Step B 再冻结成相位——全程不报错。
2. **freeform 表达力缺口**：Zernike 基（哪怕 n_max=15）填不满 100 px 方形
   （[shape_trials README](../../../../report/shape_trials/README.md)：最佳 CV 2.46、仅 164/10000 超半峰）；
   全频随机相位验证集相关性系统性更低。
3. **SPGD 梯度被慢漂移污染**：delta 1000× 全扫描 8 档无一收敛，瓶颈是慢漂移而非 delta
   （[H-14]，[slm_pib_bench delta_scan](../../../../report/slm_pib_bench/explore_delta/delta_scan.md)）；
   夜间热稳后噪声底改善 ~20×。

## 2. 文献证据（CrossRef DOI 已逐条核实，验证链接见 §6）

| # | 文献 | 与本项目的相关点 |
|---|---|---|
| L1 | Generation of flat-top beam with phase-only LC-SLM, *J. Optics* 12:045704 (2010) | 纯相位 SLM 出方斑的基准做法：迭代 Fourier + 相位掩模，正是 GS 路线 |
| L2 | Review of iterative Fourier-transform algorithms for beam shaping, *Opt. Eng.* 43:093316 (2004) | GS 家族综述：收敛性、局部极小、相位发散；解释为何 GS 到 0.85 即停 |
| L3 | Collimated flat-top metasurface doublet (complex-amplitude GS), *Nanophotonics* (2024) | **复振幅约束 GS** 比纯相位 GS 均匀度更好——纯相位 SLM 的理论天花板低于复振幅 |
| L4 | Speckle-reduced holographic beam shaping (modified GS), *Opt. Commun.* (2019) | 改 GS 的随机化/加权降散斑，对应你散斑团问题 |
| L5 | Multi-stage adaptive weighted GS for flat-top metasurface, *SSRN* (2026) | **多阶段自适应加权 GS**（低阶先验→自由形），与你 GSNet hybrid + 升级阶梯同构 |
| L6 | Flat-top via CNN + GS, *Physica Scripta* (2024) | 网络只出**初相位**、GS 精修——与你 GS 开环预整形 + SPGD 细化结构一致 |
| L7 | Rapid stochastic SLM calibration + **pixel crosstalk** optimization, *Opt. Express* (2024) | 串扰优化式 SLM 标定，直接针对 freeform 残差来源（像素串扰） |
| L8 | Compensation of phase nonlinearity of LC-SLM, *JEOS* (2015) | 灰度↔相位非线性补偿，与你已有 `slm-lut` 同源，需接入闭环 |
| L9 | SLM phase calibration by spatial mode projection, *Appl. Opt.* 58:05624 (2019) | 模式投影式标定，可作为 LUT 之外的交叉验证 |
| L10 | Hyperbolic phase function for flat-top focus on SLM, *Opt. Lett.* 44:2169 (2019) | 解析/半解析初相位（双曲相位）替代纯 GS 搜索，省迭代 |
| L11 | Wavefront sensorless flat-top shaping with **multi-stage ASPGD**, *Opt. Lasers Eng.* (2026) | 无波前传感 + 多阶段自适应 SPGD：先低阶后高阶，与你的两档参数切分同构 |
| L12 | Beaconless SPGD beam control: numerical experiments, *Appl. Opt.* 46:6831 (2007) | SPGD 的数值实验：步长/扰动幅度与慢漂移的关系 |
| L13 | Rapid wavefront shaping using optical gradient acquisition, *AO&WC* (2026) | 光学梯度采集加速无传感整形，对应你 Step B 步数效率 |
| L14 | Intra-cavity flat-top beam generation, *Opt. Express* 17:15891 (2009) | 腔内方斑（能量效率高），说明纯相位外腔整形的能量代价 |
| L15 | Thermal stability of wavefront shaping with DMD as SLM, *Opt. Express* (2021) | DMD 热稳定性好；你 LCOS 的"液晶变懒/热漂移"可用 DMD 路径规避（换器件路线） |
| L16 | Spatial laser beam shaping using DMD, *Chin. J. Lasers* 38:0502008 (2011) | DMD 出方斑，与 LCOS 互为对照 |
| L17 | Rethinking data-driven PSF modeling with a **differentiable** optical model, *Inverse Problems* (2023) | 数据驱动 PSF 必须配可微光学模型——解释你"纯 U-Net 相关性≈0"为何必然 |
| L18 | Simultaneous inverse design via back-propagation, *Opt. Commun.* (2021) | 可微反向传播做逆设计，与你 ml.shaping 的可微仿真同范式 |
| L19 | Phase-only flat-top via complex amplitude modulation, *SPIE* (2004) | 纯相位逼近复振幅目标的能量/均匀度权衡，解释你的 CV/EE 权衡 |
| L20 | Intra-/off-axis 方斑 + 4f SLM 方/平顶整形, *SPIE* (2017) | SLM+4f 出方/平顶，与你 4f 光路一致，可对照参数 |
| L21 | Adaptive beam shaping via phase grating overlap, *Appl. Phys. A* (2020) | 相位光栅叠加热仿真，对你"相位带宽受限"建模有参考价值 |
| L22 | Phase-only stereoscopic hologram (GS), *Chin. Phys. B* 25:094204 (2016) | GS 相位恢复的多视角推广，参考其相位正则化 |
| L23 | Adaptive weighted GS for phase-only hologram artifact suppression, *Opt. Express* (2021) | 自适应加权 GS 压伪影，对应你 weighted/hio 未优于 plain 的反例 |
| L24 | Characterization of beam quality by Power-in-the-Bucket, *Frontiers in Opt.* (2011) | PIB 指标定义，你 shape_score 的 PIB 分量溯源 |

**文献给出的三条硬结论**：
- **纯相位 SLM 方斑的天花板低于复振幅**（L3/L19）：你仿真 GS 金标 0.8543 已接近该天花板，
  继续堆 GS 迭代收益递减（与你 400 步更差的实测一致）。
- **数据驱动（U-Net）必须配物理/可微模型监督**（L17/L18）：纯网络在真实帧相关性≈0
  是结构必然，不是数据量问题——要改成"物理预测模型 + 残差网络"。
- **无传感整形应分阶段（低阶→高阶）并做串扰/非线性标定**（L11/L7/L8）：与你"两档参数
  切分 + LUT"的直觉一致，但当前 LUT **未接进** Step B。

## 3. 优化建议（按 P0→P3 排序，每条含依据与验收）

> 全部为**提案**。优先级原则：先消除"静默失效"（几何/标定），再谈"提性能"（迭代/自由度）。
> 每条标注"是否改变默认行为"，与仓库 model_free_ao_survey 的"加法优先"原则一致。

### P0（消除静默失效，低-中风险）

**P0-1 把 LUT + 串扰标定接进物理预测模型与 Step B**（改变默认行为）
- 现状：`src/ao_shaping/tools/slm/calibration/lut_runner.py`、`calibration.py`、
  `cartographer/phase_grayscale_lut.py` 已实现灰度↔相位 LUT，但 `ForwardBank`
  （`src/ml/shaping/physics.py`）与 `slm_gs_refine` / `slm_model_in_loop` 的相位写入
  **未走 LUT 补偿**，也未建模像素串扰。
- 文献：L7（串扰优化标定）、L8（相位非线性补偿）、L9（模式投影交叉验证）。
- 动作：Step B 下发相位前先经 `lut_inverse`（phase→gray），物理预测模型加入 crosstalk 低通项；
  用 L7 的随机串扰优化式标定替代纯解析 LUT。
- 验收：**独立运行** freeform 验证集 NRMSE 从 0.677–0.800 降到 Zernike 族水平（<0.524），
  且总相关性不掉。

**P0-2 几何 3 写入门哨兵，驱动已有升级阶梯**（中风险，改运行时）
- 现状：42 点几何 sweep（43 写入）每次全跑；3 写入门哨兵（1 平场 + 2 tilt）便宜 14×。
- 文献：L7（10 图案 ~5 min 标定的量级参照）、[online_recal_efficiency §5.2](../../../../report/shape_trials/online_recal_efficiency/online_recal_efficiency.md)。
- 动作：复用 `SlmModelInLoopConfig` 已有的升级阶梯（probe_count 8 / escalate 2 / max 16 /
  连拒 3 中止），**把触发源从 Step A 像差 loss 换成几何哨兵**。
- 验收：光路未动时省 ~14 帧；光路真动时升级阶梯能触发（不"该升不升"）。

**P0-3 Step A 加几何一致性校验，拒绝"几何被当像差"**（中风险）
- 现状：Step A 的 Zernike 拟合会把几何误差吸收进系数，Step B 再冻结（静默失效）。
- 动作：Step A 后检查倾斜/离焦残差的尺度偏差，超阈**拒绝该轮**（不进 Step B）。
- 验收：构造"几何故意错"的对照，确认校验能拦截（对应 online_recal_efficiency §8 的待办）。

**P0-4 加"形状相似度"验收指标**（低风险，纯加法）
- 现状：`accepted` 只表示复合分数高于自身平场，**不代表形状达标**；五角星仅比平场高 0.0228
  也算 accepted。
- 文献：L24（PIB）、L19（CV/EE 权衡）。
- 动作：加 Hausdorff 距离（实测强度轮廓 vs 目标掩模轮廓）或轮廓重合度作为**独立**验收，
  与 CV/EE 并列。
- 验收：五角星/三角形在 Hausdorff 上应显著差于方形（暴露"分数达标但形状不达标"）。

### P1（提性能，中风险）

**P1-1 两档参数切分 + 升级阶梯**（改默认）
- 依据：[fast_recal_adapter §7](../../../../report/shape_trials/fast_recal_adapter/fast_recal_adapter.md)（14 低阶 Zernike
  是低阶赌注）、[online_recal_efficiency §5](../../../../report/shape_trials/online_recal_efficiency/online_recal_efficiency.md)。
- 文献：L11（多阶段 ASPGD）、L5（多阶段加权 GS）。
- 动作：默认 14 低阶 Zernike；几何 2 标量由哨兵（P0-2）触发；加**高阶哨兵**——低阶适配后
  EE90/CV 仍不达标则升 14+2 或更强先验（低阶适配在高阶漂移下会帮倒忙）。
- 验收：低阶漂移 4 帧饱和（Δcorr +0.4）；高阶漂移不误判为"已适配"。

**P1-2 模型候选选择改用独立 freeform 验证集**（改默认）
- 现状：用训练 loss 选模型会选错（[next_steps §2](../../../../report/shape_trials/model_in_loop/model_in_loop_next_steps_20261013.md)）。
- 文献：L17（数据驱动需独立验证集）、L18（可微模型监督）。
- 动作：保留零系数/旧系数/短拟合三候选；用**未参与选择**的 freeform 验证集选择，
  再用另一张新 freeform + 成形相位做最终验收。
- 验收：所选模型在"未参与选择的运行"上 freeform 相关性同时改善（不看训练损失）。

**P1-3 freeform 相位带宽受限 + 残差正则**（改默认）
- 现状：逐像素全频随机相位名不副实（[H-12]），full-per-pixel 自由度过大导致 freeform 验证集系统性低。
- 文献：L3/L19（相位带宽受限是纯相位 SLM 的物理约束）、L21（相位光栅叠加热仿真）。
- 动作：逆设计相位带宽受限（低通 freeform 基）；反馈从纯 Zernike 改 "Zernike + 受限残差"。
- 验收：freeform 验证集相关性从 0.75–0.78 抬到接近 Zernike 族（0.81–0.84），CV 不升。

### P2（仿真保真 + 数据集，中-高风险）

**P2-1 物理预测模型闭环准入判据**（改验收标准）
- 现状：物理预测模型 freeform 相关性 0.7965、NRMSE 0.677–0.800，**未达**全频随机相位准入。
- 文献：L17（可微模型是数据驱动的兜底）。
- 动作：物理预测模型只在"独立运行 freeform 验证集相关性 ≥0.8 **且** NRMSE 低于 Zernike 族"时才
  允许驱动闭环；否则物理预测模型继续主导。
- 验收：跨运行验证集一致性（不是单次 0.8 就放行）。

**P2-2 ml 仿真注入结构物理，补仿真-硬件差距**（改仿真，不改硬件）
- 现状：物理预测模型标定到 +0.867，残差为杂散光 + 真实相位分辨率，**非低通可解释**
  （[gs_refine_fwdmodel_calibration §3.2](../../../../report/shape_trials/gs_refine_fwdmodel/gs_refine_fwdmodel_calibration.md)）。
- 文献：L7/L8（串扰/非线性）、L21（相位光栅叠加热）、L17/L18（可微仿真范式）。
- 动作：在 `ml/shaping/physics.py::ForwardBank` 注入：相位非线性/串扰（接 P0-1 的 LUT）、
  相位低通（带宽受限）、零级泄漏、CCD PSF；**用逐运行 freeform 验证集 NRMSE + 形状 CV/EE
  验收**，不用相关性（相关性对尺度/PSF 不敏感，见 fast_recal_adapter §4）。
- 验收：独立运行 freeform 验证集 NRMSE 下降，且方斑 CV/EE 在独立运行上改善。

**P2-3 U-Net 数据集扩容 + 残差/混合架构**（改 ML，暂不进闭环）
- 现状：U-Net 真实帧相关性 ≈0.03，训练集仅 47 历史相位、与 13 测试相位无重合。
- 文献：L17（数据驱动 PSF 需物理监督）、L6（CNN 出初相位 + GS 精修）、L5（hybrid）。
- 动作：扩容跨日、跨相位族训练集 + 独立验证集验证；架构改"物理预测模型 + 残差 U-Net"
  （网络只学残差，不学整图）；**先不进 Step B**。
- 验收：独立验证集 freeform 相关性显著 >0.03，且 CV/EE 在独立运行上改善，才谈实验门槛测试。

## 4. 结合 ao-shaping 的 ml 仿真：补充内容

仓库已有可微/仿真栈（`src/ml/shaping/`、`src/ml/zernike/`、`src/ml/gsnet/`、
`src/ml/hwdataset/`），与文献对位后，**仿真侧最该补的 4 件**：

| 仿真模块 | 现状 | 应补（对应 issue） | 文献依据 |
|---|---|---|---|
| `ml/shaping/physics.py::ForwardBank` | 已支持 phasor + padding | 注入 crosstalk/相位低通/零级泄漏/CCD PSF | L7/L8/L21 |
| `ml/shaping/gs_reference.py::gs_golden_phase` | GS 金标（上界 0.8543） | 加**复振幅约束**对照，量化纯相位天花板 | L3 |
| `ml/zernike/forward_model.py` | Zernike 前向 CNN | 加 freeform 基 + 带宽受限项，补 freeform 表达 | L5/L11 |
| `ml/hwdataset/zernike_dataset.py` | 136 维 Zernike→远场 | 扩跨日/跨相位族样本 + 独立验证集切分 | L17 |

**核心判断**：你的 GS 金标（仿真 0.8543）已逼近纯相位 SLM 上限，**继续堆 GS/SPGD 迭代
收益递减**（实测 400 步更差）。仿真侧的杠杆不在"更多迭代"，而在**让仿真更贴近硬件**
（注入串扰/非线性/带宽），从而让 freeform 验证集 NRMSE 降下来——这才是 100 px 均匀方形
能否实现的关键。

## 5. 代码改进（只立 issue，不改代码）

以下 10 条**以 GitHub issue 单独立项**（本文档不修改任何 `.py`；issue 号 2026-10-14 创建）：

| issue | 标题 | 涉及代码 | 对应建议 |
|---|---|---|---|
| [#112](https://github.com/ywzhang909/AO-shaping/issues/112) (R-71, P0) | LUT + 串扰标定接入物理预测模型与 Step B | `tools/slm/calibration/*`、`ml/shaping/physics.py` | P0-1 |
| [#113](https://github.com/ywzhang909/AO-shaping/issues/113) (R-72, P0) | 几何 3 写入门哨兵驱动升级阶梯 | `slm_model_in_loop.py`、`runner_common.py` | P0-2 |
| [#114](https://github.com/ywzhang909/AO-shaping/issues/114) (R-73, P0) | Step A 几何一致性校验（拒绝几何被当像差） | `slm_model_in_loop.py` | P0-3 |
| [#115](https://github.com/ywzhang909/AO-shaping/issues/115) (R-74, P0) | 加形状相似度验收（Hausdorff/轮廓重合） | `utils/image/beam_metrics.py` | P0-4 |
| [#116](https://github.com/ywzhang909/AO-shaping/issues/116) (R-75, P1) | 两档参数切分 + 高阶哨兵 | `slm_model_in_loop.py`、`fast_recal` | P1-1 |
| [#117](https://github.com/ywzhang909/AO-shaping/issues/117) (R-76, P1) | 模型候选选择改用独立 freeform 验证集 | `model_in_loop_runner.py` | P1-2 |
| [#118](https://github.com/ywzhang909/AO-shaping/issues/118) (R-77, P1) | 逆设计相位带宽受限 + 残差正则 | `ml/zernike/inverse_design.py` | P1-3 |
| [#119](https://github.com/ywzhang909/AO-shaping/issues/119) (R-78, P2) | 物理预测模型闭环准入判据（独立验证集 ≥0.8 + NRMSE<Zernike） | `slm_model_in_loop.py` | P2-1 |
| [#120](https://github.com/ywzhang909/AO-shaping/issues/120) (R-79, P2) | ml 仿真注入串扰/非线性/带宽/PSF | `ml/shaping/physics.py` | P2-2 |
| [#121](https://github.com/ywzhang909/AO-shaping/issues/121) (R-80, P2) | U-Net 数据集扩容 + 残差/混合架构 | `ml/hwdataset/*`、`ml/phase/*` | P2-3 |

> 另有 1 条纯清理（与上面 10 条正交）：**TILT_SHIFT_SCALE=7400 的 4 处赋值副本**下沉到
> 零导入叶子模块（`utils/cli/params.py` 先例 + AST 守卫），**不能直接 import**（会引入
> `ctypes` 副作用）→ [#122](https://github.com/ywzhang909/AO-shaping/issues/122) (R-81, P2)，
> 见 [online_recal_efficiency §3.1](../../../../report/shape_trials/online_recal_efficiency/online_recal_efficiency.md)。
> ✅ 已实施（2026-10-14）：单一来源落在 `utils/slm/bench_constants.py`（零导入叶子 +
> `tests/ao_shaping/utils/slm/test_bench_constants_leaf.py` AST 守卫），4 处赋值副本全部
> 改为 import 别名，源码中 `TILT_SHIFT_SCALE = 7400` 赋值副本由 4 降为 1。

## 6. 参考文献（DOI 已逐条 CrossRef 核实）

验证方式：`curl https://api.crossref.org/works/<DOI>`（2026-10-14，全部返回有效 title/年份）。

1. 10.1088/2040-8978/12/4/045704 — Generation of flat-top beam with phase-only LC-SLM, J. Optics (2010)
2. 10.1117/1.1804543 — Review of iterative Fourier-transform algorithms for beam shaping, Opt. Eng. (2004)
3. 10.1515/nanoph-2023-0719 — Collimated flat-top metasurface doublet (complex-amplitude GS), Nanophotonics (2024)
4. 10.1016/j.optcom.2018.09.076 — Speckle-reduced holographic beam shaping (modified GS), Opt. Commun. (2019)
5. 10.2139/ssrn.7155808 — Multi-stage adaptive weighted GS for flat-top, SSRN (2026)
6. 10.1088/1402-4896/ad8d21 — Flat-top via CNN + GS, Physica Scripta (2024)
7. 10.1364/oe.539548 — Rapid stochastic SLM calibration + pixel crosstalk, Opt. Express (2024)
8. 10.2971/jeos.2015.15036 — Compensation of phase nonlinearity of LC-SLM, JEOS (2015)
9. 10.1364/ao.58.005624 — SLM phase calibration by spatial mode projection, Appl. Opt. (2019)
10. 10.1364/ol.44.002169 — Hyperbolic phase function for flat-top focus, Opt. Lett. (2019)
11. 10.1016/j.optlaseng.2026.109704 — Wavefront sensorless flat-top with multi-stage ASPGD, Opt. Lasers Eng. (2026)
12. 10.1364/ao.46.006831 — Beaconless SPGD beam control, Appl. Opt. (2007)
13. 10.1117/12.3084079 — Rapid wavefront shaping using optical gradient acquisition, AO&WC (2026)
14. 10.1364/oe.17.015891 — Intra-cavity flat-top beam generation, Opt. Express (2009)
15. 10.1364/oe.442284 — Thermal stability of wavefront shaping with DMD, Opt. Express (2021)
16. 10.3788/cjl201138.0502008 — Spatial laser beam shaping using DMD, Chin. J. Lasers (2011)
17. 10.1088/1361-6420/acb664 — Data-driven PSF modeling with differentiable optical model, Inverse Problems (2023)
18. 10.1016/j.optcom.2020.126641 — Simultaneous inverse design via back-propagation, Opt. Commun. (2021)
19. 10.1117/12.932224 — Phase-only flat-top via complex amplitude modulation, SPIE (2004)
20. 10.1117/12.2253983 — Beam shaping by SLM + 4f to square/top-flat, SPIE (2017)
21. 10.1007/s00339-020-03496-4 — Adaptive beam shaping via phase grating overlap, Appl. Phys. A (2020)
22. 10.1088/1674-1056/25/9/094204 — Phase-only stereoscopic hologram (GS), Chin. Phys. B (2016)
23. 10.1364/oe.413723 — Adaptive weighted GS for artifact suppression, Opt. Express (2021)
24. 10.1364/fio.2011.fwd7 — Beam quality by Power-in-the-Bucket, Frontiers in Opt. (2011)

> **诚实声明**：§2 的"与本项目相关点"是基于标题/摘要/期刊的判断，部分条目（L5 SSRN 预印本、
> L13 会议论文）未能独立复核全文，引用时请以其 DOI 原链为准。本文档不声称任何新测量，
> 所有硬件数字的权威来源是 §1 列出的各份报告。
