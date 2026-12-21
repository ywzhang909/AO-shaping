---
类型: 实验报告
领域: shape_trials
证据类型: 离线分析
复现状态: 已验证
实验结论: 证据不足
实验日期: 2026-12-22
代码版本: 本轮入口脚本与离线测试随报告提交；冻结恢复门依赖的浮点前向改动属另一车道，复现前须确认在位
原始数据: data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13；data/debug/gsnet_bench_full_20261221/20261221T070008Z/results.json；data/debug/target_phase_offzero_20261211/live/
冻结判据: 整形唯一口径为EE_ROI增大、核心区CV减小、目标Pearson增大三者联合同向；相位恢复冻结门MAE≤0.050、SSIM≥0.900、FRCM≤0.200
文档状态: 正式
---
# FourierGSNet相位反演离线审计、冻结证据复核与下一轮单模型上机前置门禁（2026-12-22）
<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/phase_retrieval/gsnet_single_model_entry_20261222.py`](../../../scripts/phase_retrieval/gsnet_single_model_entry_20261222.py)、[`tests/ao_shaping/ml/phase_retrieval/test_gsnet_single_model_entry_20261222.py`](../../../tests/ao_shaping/ml/phase_retrieval/test_gsnet_single_model_entry_20261222.py)、[`scripts/phase_retrieval/gsnet_bench_fixes_20261221.py`](../../../scripts/phase_retrieval/gsnet_bench_fixes_20261221.py)
> **复现命令**: 见正文「复现」一节；本轮全程离线，未打开SLM、相机，未枚举设备，未申请采集锁，未导入设备驱动。
> **运行环境**: Python 3.12虚拟环境，离线；只读已落盘实测帧、冻结检查点与结果表。
> **说明**: 本报告对FourierGSNet（含PhaseGAN六算法基线对照）做独立离线审计，并给出下一轮单模型上机入口与GO/NO_GO准入判定。全部整形与准入结论均为离线复核，不是机上结论；扣台基、扣零级口径只作诊断并列，不参与判定。待登记条目列于报告末尾，由主车道同步到共享索引与溯源登记。
<!-- provenance:end -->
- 日期：2026-12-22
- 审计对象：FourierGSNet的`recover_phase`能力（冻结认证能力）；`design_phase`已于2026-12-18判负并冻结，本轮不复审、不重测。
- 对照基线：PhaseGAN六算法离线复现表；真实transfer整形终稿相位盘；零相位零假设；同采样仿真控制。
- 产物目录：`data/debug/gsnet_single_model_entry_20261222/`（配置、相位盘清单、前置门禁报告、模拟复算报告、dry-run报告）。
- 设备纪律：设备停机，本轮无设备会话、无设备锁、无物理采集；未来上机命令仅为模板，未执行。

## 摘要
本轮对FourierGSNet做纯离线审计，并交付可复现的离线测试、下一轮单模型上机入口与准入判定。核心结论如下。

1. **冻结恢复门数值核对通过，但不代表整形可用**。冻结恢复门MAE=0.024557、SSIM=0.969208、FRCM=0.132284，三项均过门；该门只约束相位恢复诊断，不能外推为整形质量结论。
2. **冻结实测结论为负且未被推翻**。在冻结的傅里叶远场几何上，两种源强度乘三种探针共六组，FourierGSNet均不优于零相位零假设，记为0/6；同一探针换输入输出的相位MAE仅0.0025rad，模型对远场输入几乎不敏感。自监督微调损失可下降四个数量级，但九帧有真值相位上的MAE恶化到3.16rad与3.22rad，远差于域内阳性对照0.0259rad，其权重不得用于替代冻结模型或改写任何判据。
3. **主导物理缺口已定位**。相位铺满1920×1200面板，受照光瞳仅占9.36%面积，其余90.64%未调制光留在零级。补光瞳门控后泽尼克探针地板残差由74.08降到33.27（R=262）或30.04（R=235），这是唯一量级性缺陷；灰阶编码、探测器采样与传播尺度均为次要项。
4. **口径与采集质量存在未决问题**。冻结三指标口径此前未统一：台基实测占比65.5%，EE分子采样间距2px未乘4，零相位平场帧EE反而最高；A-B-B-A采集文件名碰撞致7帧覆盖，20帧哈希门禁失败（退出码1）。扣减口径不得翻案。
5. **下一轮单模型上机前置门禁判定为NO_GO**。12项门禁中4项阻塞失败：候选代理相位盘目标是合成方形，与冻结十字、星形不一致；光瞳半径R=262与刀口R≈235冲突未裁决；相机尺度0.923与7.2531、7.594口径冲突未裁决；光路六项与曝光窗口属现场项，离线不可判定。无用户显式冻结协议与人工放行，禁止执行上机。
6. **离线代码与测试全部通过**。定向测试70项全部通过（退出码0）；入口子命令prepare、self-test、dry-run退出码0，preflight退出码1（NO_GO，符合预期）。模拟复算以已落盘帧重放冻结三指标，最大绝对差0，且正确复现transfer相对零相位在核心区CV上不占优的负结果。入口支持单探针与多探针两种A-B-B-A模式，单探针14帧、多探针20帧，文件名各自唯一。

最终准入判定：**NO_GO**。理由不是模型实现缺陷，而是目标形状不匹配、光瞳几何与相机尺度两项前置事实未裁决，且无人工放行。设备停机期间不执行任何采集。

## 实验目的
本轮目的有四：其一，独立复核FourierGSNet冻结证据链，区分实测确认与离线推断，确认冻结负结论未被新证据推翻；其二，审计实现、冻结证据、失败根因与覆盖缺口，厘清三项口径与采集质量门的问题边界；其三，交付下一轮单模型上机入口与配置，要求默认免设备dry-run、支持模拟设备、写明前置门禁与自动停止条件，且本轮不采集；其四，给出可离线验证的测试与GO/NO_GO准入判定，并把待登记条目交给主车道同步。

## 实验条件
- 设备：无。未打开SLM、USB、相机，未枚举设备，未改网卡，未申请采集锁，未导入设备驱动。
- 数据：只读已落盘实测帧、冻结检查点、结果表与冻结三指标分母，原始数据不改动；派生配置与产物隔离在`data/debug/gsnet_single_model_entry_20261222/`。
- 软件：Python 3.12虚拟环境；离线测试使用pytest。
- 代码：本轮入口脚本与离线测试随报告提交；冻结恢复门数值依赖的浮点前向贯通改动属另一车道，复现前须确认该改动在位，否则改用float64重跑。

## 实验方法
审计分三层展开。

第一层是冻结证据复核。核对冻结恢复门数值、0/6冻结信封证伪、十三帧实测分析、输入域消融与自监督过拟合证据，把每一项标注为实测确认或离线推断。

第二层是物理根因与口径审计。逐项复核灰阶编码、光瞳几何、探测器采样、传播尺度四个台面物理项，核对冻结三指标的分母与积分口径，并复核采集质量门失败原因。

第三层是下一轮单模型入口与门禁。设计离线入口，准备真实transfer整形终稿相位盘与FourierGSNet代理相位盘清单，逐门复核冻结模型资格、真实基线角色、冻结三指标口径、采集命名、光瞳几何与相机尺度冲突，并以已落盘帧模拟采集输出复算冻结三指标；默认不接设备，显式放行才构造上机命令。

对照设计遵循冻结协议：真实transfer整形终稿相位盘取自`data/debug/target_phase_offzero_20261211/phases/`的`{cross,star}_final_phase_rad.npy`，历史`_transfer`采集帧实为32周期blaze几何对照，不作基线；零相位零假设与同采样仿真控制分别用于区分模型是否用到测量与采样是否失配。

## 判定依据
- 整形与准入唯一口径：EE_ROI增大、核心区CV减小、目标Pearson增大，三者联合同向才算赢；缺项或非法数值一律不算赢。扣台基、扣零级后的EE、CV、β、cosine、diff_snr只作诊断并列，不构成翻案。
- 相位恢复冻结门：MAE≤0.050、SSIM≥0.900、FRCM≤0.200；只用于恢复诊断，不用于整形口径翻案。
- 冻结权威实现：冻结三指标以`scripts/slm/target_phase_inversion_bench_capture_20261211.py`的`_group_metrics`为准，CV分母固定为对应形状的平场核心均值。
- 坐标语义：目标中心与尺寸按CCD坐标处理，不把CCD的+x当作SLM的+x。
- 上机前置：光瞳几何与相机尺度冲突须裁决、候选目标须与冻结形状一致、须有用户显式冻结协议与人工放行，否则禁止上机。

## 实验结果
### 1. 冻结恢复门与基线对照
冻结恢复门MAE=0.024557、SSIM=0.969208、FRCM=0.132284，三项均过门。PhaseGAN六算法离线对照见下表，均为相位恢复诊断，不是整形指标。

| 算法 | MAE | SSIM | FRCM | 备注 |
|---|---|---|---|---|
| FourierGSNet | 0.024557 | 0.9692 | 0.132284 | 唯一仿真有效 |
| GS direct unrolling | 0.027098 | 0.9652 | 0.310220 | 无效 |
| SiSPRNet | 0.121235 | 0.6845 | 0.864429 | — |
| deep-CDI | 0.040061 | 0.8789 | 0.183728 | — |
| 梯度下降 | 0.078049 | 0.8693 | 0.222099 | — |
| 牛顿法 | 0.076309 | 0.8695 | 0.095792 | — |

PhaseGAN缩减协议为训练240、测试100；RAF-CDI与InShaPe数据获取受限，未伪造、未实机验证。

### 2. 冻结实测结论复核（实测确认）
- 0/6冻结信封证伪：两种源强度乘三种探针共六组，FourierGSNet均不优于零相位零假设。
- 输入敏感性：同一探针不同输入输出，相位MAE仅0.0025rad，模型对远场输入几乎不敏感。
- 自监督过拟合：损失下降四个数量级，但九帧有真值相位MAE恶化到3.16rad与3.22rad，域内阳性对照为0.0259rad。
- 采集质量：A-B-B-A文件名碰撞致7帧覆盖，20帧哈希门禁失败（退出码1）；13帧留存measured与simulated control差值小于0.006rad，信号低于噪声。
- 原点配准：检查点原点(1224.57,1102.68)与平场峰(1234,1107)相差约(9.4,4.3)px。

### 3. 物理根因与口径审计（离线推断）
- 输入域消融中仅尺度映射与现状逐位相同；扣台基、加光瞳门控后相位MAE均未压过零相位零假设。
- 光瞳占面板面积9.36%，补门控后泽尼克探针地板残差74.08降到33.27（R=262）或30.04（R=235）。
- 冻结三指标口径未统一：台基实测占比65.5%，EE分子采样间距2px未乘4，零相位平场帧EE反而最高。
- 实测平场FWHM为16×13CCD像素，即35.2×28.6µm；传播尺度锚比值0.29，前向FWHM为0.5537网格像素。以实测平场FWHM为整形尺度判据，不用假设焦距反推。

### 4. 下一轮单模型入口子命令实跑
入口脚本`gsnet_single_model_entry_20261222.py`各子命令实跑结果如下，均未接触设备。`prepare`分别以`--probe-mode single --probe zern`与`--probe-mode multi`各执行一次，两种模式均写出配置与相位盘清单。

| 子命令 | 退出码 | 结果 |
|---|---|---|
| prepare --probe-mode single --probe zern | 0 | 写出5份相位盘与目标掩膜记录，含SHA256与角色标注 |
| prepare --probe-mode multi | 0 | 同上，恢复多探针默认配置 |
| preflight | 1 | verdict=NO_GO，符合预期（存在阻塞失败） |
| self-test | 0 | 冻结三指标模拟复算最大绝对差0，method链可重现 |
| dry-run（single） | 0 | verdict=NO_GO，device_access=none，frame_plan=14帧，未碰设备 |
| dry-run（multi） | 0 | verdict=NO_GO，device_access=none，frame_plan=20帧，未碰设备 |

preflight共12项门禁，阻塞失败4项：

| 门禁 | 状态 | 证据 |
|---|---|---|
| candidate_target_matches_frozen_shapes | 失败 | 现有代理盘目标是合成方形，与冻结十字、星形不一致 |
| pupil_geometry_unresolved | 失败 | 冻结R=262与刀口R≈235冲突，未裁决 |
| ccd_scale_unresolved | 失败 | 相机尺度0.923与7.2531、7.594口径冲突未裁决 |
| bench_preconditions_verified | 失败 | 光路六项与曝光窗口为现场项，离线不可判定；须现场复验并写入`optical_path_record.json`后才可放行 |

其余8项通过，包括真实transfer终稿基线角色、代理盘不声明整形质量、冻结恢复门证据可读、三指标唯一口径、单探针与多探针各自文件名唯一、CCD坐标语义，以及非阻塞的设备未放行确认。

模拟复算以已落盘transfer帧重放冻结三指标：cross的EE_ROI为0.0024209、核心CV为0.2687346、目标Pearson为0.6320822；star的EE_ROI为0.0064737、核心CV为0.1297665、目标Pearson为0.6362266。相对零相位零假设，两者联合胜判定均为否，因为核心CV变大；这与冻结负结果一致，也再次说明扣减口径不能翻案。

### 5. 离线测试
定向离线测试全部通过，退出码0。

| 测试范围 | 结果 |
|---|---|
| 台面物理与冻结恢复两组 | 36通过，67.44秒 |
| 浮点前向 | 6通过，8.13秒 |
| 输入对齐 | 16通过，15.07秒 |
| 本轮单模型入口 | 12通过，3.37秒 |
| 五组汇总复跑 | 70通过，41.39秒 |

本机偶发`Windows fatal exception: code 0xc0000139`转储，栈顶在`_cublas_preload.py`，属进程退出阶段告警；判定只看pytest汇总行与退出码，不把该告警当失败。本轮汇总行干净，无该告警混入。

## 讨论
本轮最重要的边界是把恢复诊断与整形准入分开。冻结恢复门三项过门且PhaseGAN对照里FourierGSNet唯一仿真有效，容易被误读为整形可用；但冻结实测0/6、输入不敏感与自监督过拟合三条证据共同说明，这些数字只刻画相位恢复，不支撑整形结论。真正限制整形的是光瞳几何：相位铺满面板而受照光瞳仅占9.36%，未调制光留在零级；补门控虽显著压低地板残差，却仍未在冻结实测上压过零相位。

三项口径未统一与采集质量门失败是解释历史负结果的关键，但它们属于诊断与数据质量范畴，不能用来翻案冻结判据。报告在引用扣台基、扣零级口径时一律并列标注，并明确扣减口径不构成翻案。

下一轮上机入口的设计刻意把门禁与设备解耦：门禁失败时即使显式放行也拒绝构造采集命令；prepare与self-test只读已落盘数据；dry-run即使NO_GO也返回0，因为它没碰设备；device子命令必须同时给出设备放行与确认标记，且门禁全通过才写出委托命令计划；计划标注未执行，本入口不导入设备驱动、不枚举设备、不申请采集锁。文件名按块序号生成，单探针与多探针两种模式各自保持A-B-B-A对称顺序；自动停止条件覆盖饱和、峰位漂移、清单不一致、SLM静默回落选板、设备错误码与门禁未过六类情形。入口另将光路六项与曝光窗口列为现场前置条件，要求写入`optical_path_record.json`后才可放行。

剩余缺口有四：候选代理相位盘目前是合成方形，与冻结十字、星形目标不匹配，须用冻结目标形状重新生成候选盘；光瞳半径与相机尺度两项前置事实须裁决后才能设定门禁阈值；现场光路六项与曝光窗口须按规范复验并写入`optical_path_record.json`；须有用户显式冻结协议与人工放行。四项未决之前，任何target到phase模型都无法在机上证明优于transfer基线。

## 结论
本轮完成FourierGSNet独立离线审计与下一轮单模型上机入口交付。冻结恢复门与六算法对照数值核对通过，冻结实测负结论未被推翻，物理根因与三项口径问题已定位，离线测试70项全部通过，入口子命令行为符合预期。

**GO/NO_GO判定：NO_GO。** 阻塞理由为候选目标与冻结形状不一致、光瞳几何与相机尺度两项前置事实未裁决、光路与曝光现场项离线不可判定，且无人工放行。本轮不执行任何设备采集；未来上机须先解决四项缺口、由用户显式冻结协议并人工放行，再按入口命令执行。

## 复现
仓库根目录下执行，需Python 3.12虚拟环境。

```bash
.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/phase_retrieval/test_bench_physics_20261221.py tests/ao_shaping/ml/phase_retrieval/test_bench_recover_20261220.py tests/ao_shaping/ml/phase_retrieval/test_diff_forward_20261221.py tests/ao_shaping/ml/phase_retrieval/test_input_alignment_20261221.py tests/ao_shaping/ml/phase_retrieval/test_gsnet_single_model_entry_20261222.py -q -p no:cacheprovider
```

```bash
.venv\Scripts\python.exe scripts\phase_retrieval\gsnet_single_model_entry_20261222.py prepare --probe-mode single --probe zern
.venv\Scripts\python.exe scripts\phase_retrieval\gsnet_single_model_entry_20261222.py prepare --probe-mode multi
.venv\Scripts\python.exe scripts\phase_retrieval\gsnet_single_model_entry_20261222.py preflight
.venv\Scripts\python.exe scripts\phase_retrieval\gsnet_single_model_entry_20261222.py self-test
.venv\Scripts\python.exe scripts\phase_retrieval\gsnet_single_model_entry_20261222.py dry-run
```

未验证项：实机整形质量，须在四项缺口解决并人工放行后用既有采集程序验证，本轮不涉及；冻结恢复门浮点前向贯通改动属另一车道，复现前须确认在位或改用float64。

## 待登记条目（由主车道同步）
本车道按约束不修改`report/README.md`、`docs/dev/report_provenance.md`与生成脚本。以下条目请主车道在同步索引与溯源登记时纳入：

- 新增正式报告：`report/shape_trials/fouriergsnet_offline_audit_20261222/README.md`，实验报告，离线分析，复现状态已验证，实验结论证据不足，日期2026-12-22。
- 新增入口脚本：`scripts/phase_retrieval/gsnet_single_model_entry_20261222.py`，离线单模型上机入口与前置门禁。
- 新增离线测试：`tests/ao_shaping/ml/phase_retrieval/test_gsnet_single_model_entry_20261222.py`，12项，全部通过。
- 结论要点：FourierGSNet离线审计完成，冻结恢复门三项过门但冻结实测0/6为负，下一轮单模型上机准入NO_GO，阻塞项为候选目标形状不匹配、光瞳几何与相机尺度未裁决、现场光路与曝光项离线不可判定、无人工放行。
- 同步前已知守卫失败：`test_every_report_carries_a_provenance_block`对本报告报`has no entry in scripts/_common/provenance.py::REPORTS`（单测1失败、退出码1）。这是本车道按约束不修改溯源登记的直接后果；登记条目补齐并同步索引后该守卫应恢复通过。本轮定向测试70项全部通过，与该守卫失败互不覆盖。
