# 形状目标试验（2026-10-09）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 硬件
> **说明**: 方斑整形实验对比试验索引；各次试验的目录与结论由此汇总
<!-- provenance:end -->

**先读 2026-11-08 的[本周总结报告（2026-11-02 ~ 2026-11-08）](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)**：第一节给出当前现状与最优路线；本周重点转向**动态整形**——瓶颈在 FrozenDefocusForward 表征误差（模型核心 CV 0.099 vs 实测 0.529），anchored 闭环当前不可用；最优路线为先修物理预测模型 → 过单模屏方向门禁（≥0.50）→ 再上随机起步 + cap≥0.3 的动态闭环。

**先读 2026-11-03 的[整形经验报告](experience_review/shaping_experience_20261103.md)**：按证据等级列出有效方法及其成立条件、反复出现的问题和就绪门禁；本次收尾不再操作设备。
来源清单见 [169 份报告索引](experience_review/artifacts/source_inventory.md)。

2026-11-03 三日报告根因复核、连续环形起点与实测局部响应预测模型可微优化见
[独立复测实验结果](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)：三轮更新和最终五组 ABBA 均通过，
目标内能量由约 52.6% 提高到 60.0%；保留历史起点负结果，圆环仍不均匀，不外推任意形状能力。

2026-11-02 测量传递层与有界相干零级的顺序标定、生产会话离线分析及下一次实验准备见
[离线结果](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)：验证集 NCC/L1 小幅改善；名义孪生干跑 2/2 轮接受且实测与预测一致，但设备下线，未执行物理 `sequential_ccd`，不作整形成功结论。

2026-11-01 小视场相机下的超视场开环预测、D 最优主动探测与物理约束残差拟合（纯仿真）见
[视场泛化仿真](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)：
64×64 窗口（6.25% 覆盖）辨识像差后把窗外误差压到标称模型的 1/2–1/5，96×96 窗口拟合分支符号翻转、验收门全部回退；
主动选模在同预算下反而差 17–42% 且重复选已测模式；窗内残差拟合把 held_out 窗外误差压到 1/13.6，但本报告的 support 项权重 1.0 时损害泛化。

2026-10-31 任意位图形状（mask_target）迭代闭环整形离线验证见
[标定孪生离线验证](mask_closed_loop/mask_closed_loop_20261031.md)：
session_hw 录制会话标定孪生 + 0.30 rad 漂移代理，标定模型 4/4 形状 12/12 轮全部实测验收通过，
裸模型 11/12 轮被验收门拦截；网络开环相位对掩模形状无增益，闭环 finetune 为生效路径。

2026-10-29 黑盒路径两轮现场（平面起始相位 / GS 起始相位）与离线诊断见
[规划](blackbox_path/planning_20261029.md)、
[现场记录](blackbox_path/live_20261029.md)、
[同曝光重放记录](blackbox_path/artifacts/live_acquisition_20261029.md)、
[离线诊断](blackbox_path/analysis_20261029.md)与
[无设备复现](blackbox_path/sim_units_20261029.md)：
逐形状报告（不跨形状平均）；D1 归一化单位缺陷与 D2 `fit.valid` 位深门限已修，
H1（模型-实测相关）与 H2（CV 降且 EE 不降）均未通过，模板块在模型补齐残余结构前不作验收路径。

2026-10-29 SLM 沿光轴移动的模型代价与再辨识边界（纯仿真）见
[轴向移动仿真](axial_move_sim/axial_move_sim_20261029.md)：
S1 标称几何只作灵敏度上界，S2 取当日现场读数，两档几何差 35 倍。

2026-10-27 CCD 移动后的无 GS 冷启动实测见
[实验中记录](no_gs_ccd_moved/live_20261027.md)与
[实验后分析](no_gs_ccd_moved/analysis_20261027.md)：
物理预测误差、同曝光可微更新、低光计数偏置、非线性位置及下一轮多形状/多尺寸响应区间。

2026-10-27 基于历史证据的设计阶段见
[无 GS 起点的物理预测模型与可微整形方案](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)：
明确模型来源与初相位来源，优先校正目标核心和局部响应方向，设计同曝光 CCD 验收与缓漂适配；规划阶段不包含后续实验数值。

2026-10-28 多形状 × 三尺度同载波闭环整形（Session A，1200 原生 CCD 像元）见
[规划](multishape_scale/multishape_scale_planning_20261028.md)、
[实验中记录](multishape_scale/multishape_scale_live_20261028.md)、
[实验后分析](multishape_scale/multishape_scale_analysis_20261028.md)、
[设备会话](multishape_scale/live_20261029_device_session.md)与
[下一轮方案](multishape_scale/next_round_20261029.md)：
16 个形状×阶段组合、112 个验收块全部实测；仅 Session A 完成，H1/H2/H3 暂不能判定；
新增硬约束：CV 随曝光单调上升并饱和，跨曝光档 CV 不可比。

2026-10-27 三角形与五角星 1.5 倍窗口 shaping + 平面相位起始对比见
[三角形与五角星 1.5 倍窗口 shaping](tri_plane_20261027/tri_plane_20261027.md)：
窗口开到边长 1.5 倍使目标外光可见；平面起始 3/4 块接受、CV 0.6632→0.5967，优于 GS 起始的 2/4 块。

2026-10-27 迁移学习 + model-in-loop 双优化流程实验方案见
[双优化实验方案](dual_optimization/experiment_plan_20261027.md)（G0 前置门禁，不含新测量）。

2026-10-24 仿真预训练与无 GS 迁移复现见
[仿真预训练与无 GS 迁移复现](sim_pretrain_transfer/sim_pretrain_transfer_20261024.md)。

2026-10-26 无历史权重的物理预测模型从零拟合与 CCD 配对验收见
[冷启动（从零拟合）](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)（与 [CV 诊断](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) 配套）。

2026-10-26 SLM 偏离前焦面的 ABCD 校正、当前光路双曝光采集及距离可辨识性检查见
[SLM 轴向平面校正](axial_plane/axial_plane_20261026.md)。

2026-10-26 的严格 CV 验收与允许暂时恶化的同预算实验见
[1200 像元方形探索策略对照](square1200_exploration/exploration_20261026.md)。

2026-10-26 的 1200 CCD 像元方形、Mono12 和原生像元尺寸验证见
[大方形物理预测模型可微匀化实验](square1200/square1200_20261026.md)。

2026-10-26 冷启动模型的 CV 误差诊断见
[曝光偏置、目标核心泛化与采样收敛检查](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)。
曝光偏置修正改善整体窗口预测，但最终整形核心预测仍有偏差，尚不能据此认定物理匀化效果提高。

2026-10-27 的从零训练物理预测模型 + 正方形/三角形/五角星/圆形同尺寸整形见
[多形状物理预测模型闭环整形](multishape1200/multishape1200_20261027.md)。

2026-10-27 光路被手动干扰后的迁移适配与 1200 像元方形整形见
[迁移学习适配预训练物理预测模型](transfer_square1200/transfer_square1200_20261027.md)。
干扰把零级移动 76 px，`alignment` 的验证相关只有 0.34、自动升级到 `full` 后 0.84；
纯模型提议的两块被实测否决，CCD 锚定段接受 2/4 块，核心 CV 0.594 → 0.573。
同轮修掉了「几何被继承 ⇒ 增益截断为 0 ⇒ 适配永久卡死」这一机制。

2026-10-15 的 GS 方法实验对照、形状 IoU 预检与曝光探测记录见
[GS issue 实验报告](gs_refine/gs_issue_live_20261015.md)。
同日从已有 GS 相位出发的相位平滑、剔零级 CV 和纯均匀度闭环对照见
[GS 匀化实验报告](gs_refine/gs_uniformity_live_20261015.md)。

**本轮结论**（100 像素均匀方形目标，Santec SLM #1 + Daheng CCD 在线）：平/blaze/平重放证实光斑位置移动**可逆**，光路状态可信；但 100 像素均匀方形**未实现**——最佳交替重放仅将箱内 CV 改善至约 2.46，远未达均匀。已覆盖《SLM远程光斑整形》文档八项改进中的得分变更与噪声校准两类；背景/注册与自适应搜索仍需用同一调试与重放协议孤立测试。注意该文档示例为 44×33 矩形/八阶模式，其数值设置不直接适用于本 100 像素方形/n_max=8 实验系统。

以下所有完整的优化运行均使用 `--debug`，并在各自命名的目录下保存有 PNG/PKL/JSON 记录集。
轮次 0 为初始相位；后续行记录搜索过程中的测量值。这些短期运行仅为诊断性测试，不会建立
一个均匀的方形光束。

2026-10-10 的设备在线复测、CCD/SLM 动画与最佳帧见[在线复测报告](gs_refine/online_20261010.md)。

## 后续实验报告索引（2026-10-12 起）

本 README 的正文叙事截至 2026-10-10 的在线复测。其后 20 余份实验记录由
[形状目标整形实验总结报告（2026-10-09 ~ 2026-10-19）](experiment_summary_20261016.md)
统一汇总（完整时间线、公式体系、最优实践与悬而未决问题见该报告），主要记录如下：

| 日期       | 报告                                                                                                                                  | 主题                                                                                                                                                                                                                           |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 2026-10-28 | [多形状 × 三尺度同载波闭环整形 — 规划/实验中记录/实验后分析/设备会话/下一轮](multishape_scale/multishape_scale_planning_20261028.md) | Session A（1200 原生 px）16 段×112 块全部实测；H1/H2/H3 暂不能判定；CV 随曝光单调上升并饱和（硬约束）                                                                                                                         |
| 2026-10-27 | [三角形与五角星 1.5 倍窗口 shaping + 平面相位起始对比](tri_plane_20261027/tri_plane_20261027.md)                                       | 平面起始 3/4 块接受、CV 0.6632→0.5967，优于 GS 起始                                                                                                                                                                           |
| 2026-10-27 | [迁移学习 + model-in-loop 双优化流程实验方案](dual_optimization/experiment_plan_20261027.md)                                           | G0 前置门禁、逐轮交替判决口径；不含新测量                                                                                                                                                                                      |
| 2026-10-24 | [仿真预训练与无 GS 迁移复现](sim_pretrain_transfer/sim_pretrain_transfer_20261024.md)                                                  | 仿真预训练分组 CV 与无 GS 逐位复现                                                                                                                                                                                             |
| 2026-10-26 | [冷启动（从零拟合）](forward_model_synthesis_20261209/forward_model_synthesis_20261209.md)                                                                                | 无历史权重的物理预测模型从零拟合与 CCD 配对验收                                                                                                                                                                                |
| 2026-10-23 | [正方形、长方形、三角形：探测与物理预测模型闭环复现](multishape_capability/physical_multishape_reproduction_20261023.md)               | 从零初始化与已有模型迁移的完整命令、模型结构、参数柱状图、逐块 CCD 演变、配对验收及 FAQ                                                                                                                                        |
| 2026-10-23 | [GS 方形光斑三段扫描：边长 / Zernike 阶数 / 闪耀光栅](hw_gs_square_scans/hw_gs_square_scans_20261023.md)                               | 纯 GS（无 SPGD）三段扫描 + 功率变化后的原子化复测；PIB 与 CV 互相抵消决定 score 峰、低阶 Zernike 只解释 3.25% 相位方差、`predicted_shift_px` 方向可用但标度与 1/P 形状不可用；两处基线「异常」经复测判定为整帧全黑的失败采集 |
| 2026-10-23 | [离焦光路下的可微整形测试方案](defocus_differentiable_test_plan_20261023.md)                                                           | 对照可微实验负结果；GS 初值、固定 ROI CV、梯度方向配对探测与短块 CCD 验收；仅制定方案                                                                                                                                          |
| 2026-10-22 | [跨系列联合分析与下一步实验计划](experiment_summary_20261022.md)                                                                       | MIL 损失审计 + 离焦/泽尼克测试 + 当天四轮 campaign 失败的联合分析；规律清单、脚本盘点与阶段 0–6 计划                                                                                                                          |
| 2026-10-22 | [物理预测采样与响应诊断](model_in_loop/physical_forward_sampling_20261022_r2.md)                                                       | 传播采样、CCD 像素积分、曝光偏置和剩余峰宽；逐步数据保留                                                                                                                                                                       |
| 2026-10-22 | [主动离焦下的物理预测模型实验](model_in_loop/physical_forward_defocus_live_20261022.md)                                                | 当前功率曝光响应、U/C 配对探针、9–16 参数物理预测与独立验证                                                                                                                                                                   |
| 2026-10-12 | [GS 重构后真实设备调试](gs_refine/gs_refine_live_20261012.md)                                                                          | GS+SPGD 半径对照                                                                                                                                                                                                               |
| 2026-10-13 | [物理预测模型闭环实验记录](model_in_loop/model_in_loop_live_20261013.md)                                                               | Step A 校准 + Step B 优化，800 iter                                                                                                                                                                                            |
| 2026-10-13 | [物理预测模型闭环：暂停实验交接](model_in_loop/model_in_loop_pause_handoff_20261013.md)                                                | 暂停期间状态、证据、工程变更摘要                                                                                                                                                                                               |
| 2026-10-13 | [物理预测模型闭环整形：暂停期间工作与恢复实验条件](model_in_loop/model_in_loop_next_steps_20261013.md)                                 | 暂停后续步骤与恢复条件                                                                                                                                                                                                         |
| 2026-10-13 | [GSNet 混合瞳面相位离线验证](gs_refine/gsnet_hybrid_offline_20261013.md)                                                               | 8 阶 Zernike + 可训练残差参数化                                                                                                                                                                                                |
| 2026-10-14 | [Model-in-loop 实验复核](model_in_loop/model_in_loop_live_20261014.md)                                                                 | 7 轮多形状 + 交错重放                                                                                                                                                                                                          |
| 2026-10-14 | [GUI 闭环整形功能实验验证](gui_closed_loop_shaping/gui_closed_loop_shaping_20261014.md)                                                | 三次会话交错重放                                                                                                                                                                                                               |
| 2026-10-15 | [GS 方法实验对照与形状验收预检](gs_refine/gs_issue_live_20261015.md)                                                                   | plain/weighted/adaptive-feedback 五轮对照                                                                                                                                                                                      |
| 2026-10-15 | [GS 相位匀化与剔零级均匀度实验](gs_refine/gs_uniformity_live_20261015.md)                                                              | 相位平滑 + 纯 CV 闭环                                                                                                                                                                                                          |
| 2026-10-15 | [Model-in-loop 实验预检](model_in_loop/model_in_loop_live_20261015.md)                                                                 | 面板宽扫作废，光路调整中                                                                                                                                                                                                       |
| 2026-10-15 | [SLM 整形的实测离轴载波](gs_refine/zero_order_blaze_20261015.md)                                                                       | blaze carrier，位移标度约 7400/P px                                                                                                                                                                                            |
| 2026-10-16 | [Model-in-loop 匀化权重与重拟合实验对照](model_in_loop/model_in_loop_live_20261016.md)                                                 | CV/EE 权重消融                                                                                                                                                                                                                 |
| 2026-10-16 | [Model-in-loop 方斑均匀度实验](model_in_loop/model_in_loop_uniformity_live_20261016.md)                                                | 软边缘 CV + 两轮热启动，CV −20.8%                                                                                                                                                                                             |
| 2026-10-16 | [不确定性采样探针验收](model_in_loop/uncertainty_probe_hw_20261016.md)                                                                 | #134 带限约束才是关键                                                                                                                                                                                                          |
| 2026-10-16 | [GS-refine Zernike 阶数扫描](gs_refine_zernike/gs_refine_zernike_uniformity.md)                                                        | 仿真 8 阶扫描，仅残差单调降                                                                                                                                                                                                    |
| 2026-10-19 | [相机位置调整后的物理预测模型校正与多形状整形](model_in_loop/model_in_loop_live_20261019.md)                                           | FWHM 47.23→13.75 px，多形状门槛                                                                                                                                                                                               |
| 2026-10-19 | [CCD 焦后离焦下的 GS 匀化仿真](gs_defocus_sim/gs_defocus_sim_20261019.md)                                                              | 离焦五组因果链，纯仿真                                                                                                                                                                                                         |
| 2026-10-19 | [GS → Zernike → SPGD 匀化实验计划](gs_refine/gs_refine_zernike_hardware_plan.md)                                                     | H0–H12 硬件计划，P0 硬门                                                                                                                                                                                                      |

其余支撑文档（[GS 金标参照](gs_golden_reference/gs_golden_reference.md)、[GS 物理预测模型标定](gs_refine_fwdmodel/gs_refine_fwdmodel_calibration.md)、
[在线重标定效率](online_recal_efficiency/online_recal_efficiency.md)、[少参数在线适配](fast_recal_adapter/fast_recal_adapter.md)、[MIL 验证集 K 折](model_in_loop_cv/model_in_loop_cv.md)、
[仿真指标五波交付](gs_refine/sim_metrics_waves.md)）见总结报告 §8 完整索引。

## 确认的结论与悬而未决的问题

Santec SLM #1 和 Daheng CCD 在这些试验中在线，平/64像素blaze/平的重放显示光斑位置移动
可逆。但 100 像素均匀方形 **未能实现**。本组试验中最好的交替重放将箱内 CV 改善到约 2.46
（从约 3.0 的低阶对比开始），但仅有 164/10,000 个目标像素超过半峰，光斑 FWHM 约
20×11 像素，仍保持为一个紧凑的峰值。设备于 2026-10-10 重新上线完成上述复测；后续状态不由这些记录推断。

已确认的测量缺陷与修复：

- Daheng 的 `OldestFirst` 缓冲流在 SLM 相位改变后会返回过期帧。一次相位步进重放表明，
  变化后最初的四帧仍可能代表前一相位。驱动程序现在在流式传输前设置并验证
  `NewestOnly`，附带离线 SDK-mock 测试。
- 初始 SLM-PIB 图像使用单帧，而 SPGD 评估使用 `--n-eval-frames`。现已统一使用请求的帧数，
  由一次生产引擎仿真测试覆盖。
- 多帧相机平均被量化回整数计数。这导致低计数背景像素消失，使固定平相位的箱内能量从约
  0.665（单帧）变为 0.805（三帧截断均值）。Daheng、MiiCam 和 FFmpeg 现均保留分数平均值；
  固定帧数的测试将批量均值与单独读取的相同帧进行比较。这些测试建立的是算术等价性，
  而非实时光学稳定性。
- 自动曝光探测可能观察到前一轮遗留的相位。运行器现会在探测前显示一个平的 SLM 相位；
  一个 mock 测试检查设备与探测顺序。调试记录现包含初始完整相机帧以及解释每个试验所需的
  形状权重。

来自受控重放的形状方法结果：

- 添加 Pearson 权重 1 轻微改善了 CV，但损失约 1 个百分点箱内能量；其在常用默认指标下的
  分数更低于未加权基线。它仍保持为可选（`--w-pearson`）。
- 分段形状调度在配对的 24 轮重放中未显示出明显优势。阶段权重现于每个符号对内保持固定，
  且最佳相位选择在各阶段使用固定分数尺度。
- `--log-uniformity` 在短的配对运行中略微改善 CV 与 Pearson，代价是少量能量损失。
  将该配置扩展到 100 轮进一步改善 CV（约 2.69），同时保持约 0.808 的箱内能量。
- 将 `--n-max` 从 8 提升到 15，在一次短期运行中给出了最明显的形状变化，能量代价约
  0.017。将 n_max=15 运行扩展到 100 轮未能超越其 24 轮结果。

剩余的约束在控制基和光学设置：低阶 Zernike 模式主要移动并展宽紧凑的光斑，未能填充
100 像素方形。下一轮硬件测试应在固定曝光与帧数下，用交替平/候选重放及现有的调试
PNG/PKL/JSON 记录格式，比较 freeform/GS 正方形相位与 Zernike 基线。完成分数平均修复后，
需在现场重新检查 N 帧与 N 单帧测量之间的关系，再将新指标与本表进行比较。

本表中的硬件试验早于 2026-10-09 的相机平均修复。此前，`get_numpy_image(n_sample=N)`
将每个像素平均量化回整数，而 N 次单帧读取保留了各自的原始计数。这尤其抑制了低计数
背景像素。因此，本表旧记录中不同 `n_eval_frames` 设置下的指标并非直接可比。
新的多帧读取保留分数计数，为 float32。

| 试验                                                                                                   | 变更因素                                                                             | 观察                                                                                                  |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `baseline_rmse/`                                                                                     | `rmse`，模拟器，3 轮                                                               | 初始 CLI 基线。                                                                                       |
| `hardware_shape_baseline/`                                                                           | `shape`，Daheng，8 轮                                                              | 每帧保存的峰值均为 255/255；箱内 CV 约 3.16；Pearson 约 0.265。无明显改善。                           |
| `hardware_device_verification/`                                                                      | 曝光探测前平的 SLM，Daheng，3 轮                                                     | SLM 和 CCD 均能打开并完成运行，但整帧峰值始终为 1/255。这验证了设备通信，而非光学整形。               |
| `device_modulate_diagnosis/`                                                                         | 实时全帧相机与 SLM 图案/灰度检查，10 ms                                              | 2026-10-09，SLM #1 (`22030108`) 和 Daheng CCD (`FJB24112232`) 均能打开。一帧 2592×1944 的峰值    |
| 为 93/255 位于 (674,1027)，因此更早的暗裁剪帧并不代表失光。平/光栅/平的峰值分别为                      |                                                                                      |                                                                                                       |
| 93/94/94；平到光栅的平均绝对差（0.168）不大于平到平（0.170）。                                         |                                                                                      |                                                                                                       |
| `slm-diagnose --step modulate` 的灰度扫描正确读取 0..1023，但桶宽展开仅 9.4%，低于                   |                                                                                      |                                                                                                       |
| 其 15% 的响应门限。`diagnose_modulate.npz` 记录了其指标。诊断后 SLM 已恢复为平相。光学调制           |                                                                                      |                                                                                                       |
| 未确立，因此这些帧不支持有效的硬件形状比较。                                                           |                                                                                      |                                                                                                       |
| `device_freeze_diagnosis/`                                                                           | 10 ms 下的光栅自检                                                                   | 报告为 PASS，但平帧饱和为 255/255。单凭不同帧判断无法区分图案响应与照明变化。                         |
| `device_abba_diagnosis/`                                                                             | 3 ms 平/光栅交替，原始全帧                                                           | 峰值在 y=793、909 和 1029 之间移动；相邻平帧也不同。保存全帧 PNG/NPZ/JSON。切换瞬态使                 |
| 此比较无法确定。                                                                                       |                                                                                      |                                                                                                       |
| `device_flat_stability/`                                                                             | 单一平 SLM 相位，20 帧全帧于 1 ms                                                    | 峰值在 x=672-673、y=1027-1029 保持 153-157/255。相同相位下短期相机采集稳定。保存原始 NPZ 和 JSON。    |
| `device_settled_modulation/`                                                                         | 1 ms 下平/64-像素blaze/平，2 s 静 settling 与 8 帧丢弃                               | 光栅下峰值从 (672,1028) 移动到 (672,909)，随后在平相下返回到 (672,1027)。无饱和。全帧                 |
| PNG/NPZ/JSON 确立了 SLM 对 CCD 光斑的可逆影响；更早的 10 ms 空结果不足。                               |                                                                                      |                                                                                                       |
| `device_phase_step_newest/`                                                                          | Daheng 流模式从 `OldestFirst` 改为 `NewestOnly`，随后 1 ms 相位步进              | 驱动修复前，相位切换后最初的 4 帧仍显示旧相位；使用 `NewestOnly` 后，第一帧即可响应。               |
| 保存原始相位步进 PNG 与 JSON。这消除了直接导致错误 SPGD 梯度的一个来源。                               |                                                                                      |                                                                                                       |
| `hardware_shape_newest_baseline/`                                                                    | `main.py slm-pib spgd`、`shape`，固定 1 ms，3 帧评估，24 轮（`NewestOnly` 后） | 完整 `--debug` PNG/PKL/JSON。记录的初始帧 CV 3.144，Pearson 0.253，箱内能量 0.661。第 24 轮         |
| 最佳记录为 CV 2.939，Pearson 0.283，能量 0.794。异常低的轮次 0 能量在下文受控重放中未重现，不          |                                                                                      |                                                                                                       |
| 应计为优化改进。                                                                                       |                                                                                      |                                                                                                       |
| `device_phase_replay_newest/`                                                                        | 固定 1 ms 与 0.5 s 相位静 settling 下交替播放相位 0/1/0/24/0                         | 标准调试 PNG/PKL/JSON 包含原始全帧。平相能量为 0.803/0.805/0.807，CV 3.247/3.258/3.257，              |
| Pearson 0.259/0.258/0.259。轮次 1 小于相邻平相（形状分数 -1.2004 对应约 -1.1985）。轮次 24             |                                                                                      |                                                                                                       |
| 可再现地改善 CV 到 3.041，Pearson 到 0.275，能量 0.796，无饱和像素。这是一个 modest 的因果改进，       |                                                                                      |                                                                                                       |
| 而非均匀的方形光斑。                                                                                   |                                                                                      |                                                                                                       |
| `device_flat_fast_replay/`                                                                           | 1 ms 下 6 帧平相，每次读取单帧，无额外 settling                                      | 标准调试 PNG/PKL/JSON。首次采集后，箱内能量稳定在 0.665–0.666，裁剪中位数为 1，匹配旧的轮次 0        |
| 记录。三帧平均时，同一平相能量约 0.805，中位数 0。旧初始采集使用 `CAM_SAMPLE_ITER=1`                 |                                                                                      |                                                                                                       |
| 而每次 SPGD 评估使用 `--n-eval-frames 3`；整数平均改变了低计数背景与指标分母。首次快速采集           |                                                                                      |                                                                                                       |
| （能量 0.582）是一次独立的启动瞬态。                                                                   |                                                                                      |                                                                                                       |
| `hardware_shape_initial_sampling_fixed/`                                                             | `main.py slm-pib spgd`，1 轮，固定 1 ms，3 帧评估（初始采集修复后）                | 完整 `--debug` PNG/PKL/JSON。轮次 0 能量 0.800，中位数 0，总和 58,873；轮次 1 能量 0.785，          |
| 中位数 0，总和 56,928。虚假的 0.66→0.79 跳跃已消失；候选未能战胜平相，SLM 已恢复为平相。              |                                                                                      |                                                                                                       |
| `hardware_shape_pearson1_newest/`                                                                    | 与 `hardware_shape_newest_baseline/` 仅增加 `--w-pearson 1`                      | 完整 `--debug` PNG/PKL/JSON。本次运行早于初始采集修复，因此记录的轮次 0 具有相同的有偏单帧能量      |
| (0.660)。因增加 Pearson 项，最终运行内形状分数处于不同尺度；请比较重放指标。                           |                                                                                      |                                                                                                       |
| `device_phase_replay_pearson1/`                                                                      | Pearson 加权相位 0/1/0/24/0 用 3 帧平均与 0.5 s settling 重放                        | 标准调试 PNG/PKL/JSON。交替平相 CV 3.223–3.246，Pearson 0.259–0.261，能量 0.804–0.806。轮次 24     |
| CV 2.937，Pearson 0.284，能量 0.797。略优于独立零 Pearson 的最佳相位重放，但仍需在完成初始采集         |                                                                                      |                                                                                                       |
| 修复后进行配对比较，以归因于 `w-pearson`。                                                           |                                                                                      |                                                                                                       |
| `hardware_shape_sampling_fixed_baseline/`                                                            | 修正的 3 帧基线，固定 1 ms，24 轮                                                    | 完整 `--debug` PNG/PKL/JSON。轮次 0 能量 0.809，背景中位数 0；最佳 canon `shape` 为轮次 19 的     |
| -1.156。                                                                                               |                                                                                      |                                                                                                       |
| `hardware_shape_sampling_fixed_pearson1/`                                                            | 仅改变 `--w-pearson 1` 的匹配运行                                                  | 完整 `--debug` PNG/PKL/JSON。轮次 0 能量 0.803，背景中位数 0；自身最佳分数在轮次 14。由于目标分     |
| 使用不同权重，需在配对重放中比较物理指标。                                                             |                                                                                      |                                                                                                       |
| `device_phase_replay_paired/`                                                                        | 交替播放 平/基线轮次 19/平/Pearson轮次 14/平，反向重复一次                           | 标准调试 PNG/PKL/JSON。基线最佳 CV 3.011/3.016，Pearson 0.2766/0.2764，能量 0.789/0.791。             |
| Pearson 加权最佳 CV 2.984/2.984，Pearson 0.2780/0.2782，能量 0.779/0.781。Pearson 加权略微压扁光斑，   |                                                                                      |                                                                                                       |
| 但损失约 1 个百分点箱内能量；其在常用默认指标下的分数低于未加权基线。                                  |                                                                                      |                                                                                                       |
| `hardware_shape_sampling_fixed_schedule/`                                                            | 仅改变 `--shape-schedule` 的匹配运行                                               | 完整 `--debug` PNG/PKL/JSON。最佳 canon `shape` 为轮次 8 的 -1.175。阶段相关的 `J` 在轮次间     |
| 及与固定权重试验间不可比。                                                                             |                                                                                      |                                                                                                       |
| `device_phase_replay_schedule/`                                                                      | 交替播放 平/基线轮次 19/平/调度轮次 8/平，反向重复一次                               | 标准调试 PNG/PKL/JSON。两个候选 CV 约 3.00–3.02，Pearson 约 0.278；调度候选箱内能量约 0.802，        |
| 固定权重基线约 0.811。24 轮未见明显调度收益。                                                          |                                                                                      |                                                                                                       |
| `device_shape_noise_floor/`                                                                          | 10 次固定平读取，每次 3 帧，1 ms 曝光                                                | 标准调试 PNG/PKL/JSON。样本标准差：CV 0.0089，Pearson 0.00072，箱内能量 0.00144，                     |
| 默认 `shape` 分数 0.00230。这代表会话内噪声底，再会话间的光学漂移尚不足为据。                        |                                                                                      |                                                                                                       |
| `hardware_shape_sampling_fixed_log_uniformity/`                                                      | 仅改变 `--log-uniformity` 的匹配 24 轮运行                                         | 完整 `--debug` PNG/PKL/JSON。最佳对数加权分数在轮次 18。分数尺度不同于有界 CV 基线；参考下文重放。  |
| `device_phase_replay_log_uniformity/`                                                                | 交替播放有界 CV 基线轮次 19 与对数均匀轮次 18                                        | 标准调试 PNG/PKL/JSON。对数均匀 CV 2.955–2.966，Pearson 0.281–0.282；有界 CV 基线 CV 3.031–3.038， |
| Pearson 0.276。箱内能量下降约 0.005；通用默认形状分数上升约 0.005。                                    |                                                                                      |                                                                                                       |
| `hardware_shape_log_uniformity_100ep/`                                                               | 对数均匀设置从 24 轮扩展到 100 轮                                                    | 完整 `--debug` PNG/PKL/JSON。最佳在轮次 68；内运行能量 0.799，峰值 115。                            |
| `device_phase_replay_log_100ep/`                                                                     | 交替播放 100 轮对数最佳（轮次 68）与 24 轮有界 CV 基线最佳（轮次 19）                | 标准调试 PNG/PKL/JSON。长对数运行 CV 2.689–2.690，Pearson 0.3083，能量 0.8083–0.8087；              |
| 短基线 CV 3.043–3.050，Pearson 0.275，能量 0.8070–0.8086。长运行改善形状同时保持基本相同的箱内能量。 |                                                                                      |                                                                                                       |
| 保存的 PNG 中光斑仍居中峰值。                                                                          |                                                                                      |                                                                                                       |
| `hardware_shape_log_nmax15_24ep/`                                                                    | 同一 24 轮对数均匀设置，将 `--n-max` 从 8 提升到 15                                | 完整 `--debug` PNG/PKL/JSON。最佳在轮次 22；内运行能量 0.792，峰值 100。这同时改变了基覆盖          |
| 范围与随机扰动范数。                                                                                   |                                                                                      |                                                                                                       |
| `device_phase_replay_nmax15/`                                                                        | 交替播放 n_max=8 对数最佳（轮次 18）与 n_max=15 对数最佳（轮次 22）                  | 标准调试 PNG/PKL/JSON。n_max=15 CV 2.471–2.472，Pearson 0.331，能量 0.792–0.794；                   |
| n_max=8 CV 2.981–2.983，Pearson 0.281，能量 0.809–0.811。在这个短期运行中，更高阶明显                |                                                                                      |                                                                                                       |
| 改善形状，代价约 0.017 箱内能量。                                                                      |                                                                                      |                                                                                                       |
| `hardware_shape_log_nmax15_100ep/`                                                                   | 同一 n_max=15 对数均匀设置扩展到 100 轮                                              | 完整 `--debug` PNG/PKL/JSON。最佳在轮次 59，内运行能量 0.776，峰值 104。内运行最佳分数低于          |
| 24 轮高阶运行；单靠延长轮次未持续改进。                                                                |                                                                                      |                                                                                                       |
| `device_phase_replay_nmax15_100ep/`                                                                  | 交替播放 n_max=15 短期最佳（轮次 22）与长期最佳（轮次 59）                           | 标准调试 PNG/PKL/JSON。短期最佳 CV 2.461–2.467，Pearson 0.331–0.332；长期最佳 CV 2.483–2.494，     |
| Pearson 0.328–0.330。两者均保持约 0.79–0.80 箱内能量。在 100×100 目标框内，短期最佳仅有 164/10,000  |                                                                                      |                                                                                                       |
| 个像素超过半峰；FWHM 约 20×11 像素。仍为紧凑光斑，非方形光束。                                        |                                                                                      |                                                                                                       |
| `hardware_rmse_1ms/`                                                                                 | `main.py slm-pib spgd`，`rmse`，固定 1 ms，3 帧读取，8 轮                        | 完整 `--debug` PNG/PKL/JSON。ROI CV 从 3.10 升至 3.26；相比初始相位，最佳目标分数无改进。           |
| `hardware_shape_1ms/`                                                                                | 同一运行设置，目标改为 `shape`                                                     | 完整 `--debug` PNG/PKL/JSON，含初始全帧。内运行 CV 从 3.11 降至轮次 8 的 1.71，但峰值从 156         |
| 降至 49，且系数范数仅为 0.0058 rad。这尚非因果性整形改进的证据。                                       |                                                                                      |                                                                                                       |
| `hardware_shape_best_replay/`                                                                        | 固定 1 ms 下交替播放记录的最佳轮次 4 相位与平相                                      | 五份全帧 PNG/NPZ/JSON。平相 CV 自身漂移为 3.29 → 2.98 → 2.84；最佳相位 CV 在相邻平相间              |
| 为 3.06 和 3.11。内运行的改进无法经受这次因果性重放。恒定背景减除未能消除平相趋势。                    |                                                                                      |                                                                                                       |
| `sim_shape_before_pearson/`                                                                          | `shape`，模拟器 seed 42，8 轮                                                      | 轮次 8：CV 14.00，Pearson 0.0623。模拟器的有符号读噪声会使报告的能量比超过 1。                        |
| `sim_shape_clipped/`                                                                                 | 仅在指标中裁剪负像素                                                                 | 已拒绝：正读噪声随后提升了分母；报告能量降至约 0.3。代码变更已移除，保留原始记录。                    |
| `sim_shape_pearson_1/`                                                                               | 与前述未修改的 `shape` 运行相同的模拟器 seed 与参数，增加 `--w-pearson 1`        | 轮次 8：CV 13.87，Pearson 0.0626。方向有利，但幅度过小，无法确立有用的整形效果。新增权重默认为 0。    |
| `sim_shape_size7_fixed/`                                                                             | 7 像素目标，固定权重，seed 42，8 轮                                                  | 最佳 canon 形状分数停留在平相值 -0.2746。                                                             |
| `sim_shape_size7_scheduled/`                                                                         | 增加 `--shape-schedule` 的同一 7 像素试验                                          | 最佳 canon 形状分数亦停留在 -0.2746。`J` 随阶段权重变化，而 `shape` 列在轮次间仍可比。            |
| 未确立整形收益。                                                                                       |                                                                                      |                                                                                                       |

这两个 Pearson 模拟器运行使用 `--cam-type sim --seed 42 -c max --objective shape --target-shape square --target-size 100 --delta 0.05 --lr 1 --n-max 8 --epochs 8`。每次调用前共享模拟器以 seed 42 重置。早期硬件基线
使用 `--auto-exposure` 及相同的整形/搜索设置。当前现场检查确认了光学响应，且后续
硬件运行使用非饱和固定 1 ms 曝光。初始能量差异源于基线使用 1 帧而 SPGD 评估使用 3 帧；
优化器现两处均使用 `config.n_eval_frames`。上述配对比较覆盖了测试过的形状权重与调度。
一个均匀的 100 像素方形仍需更宽的控制基与新硬件比较，一旦双设备在线。

## 文档想法与后续比较

`D:\Projects\TIFO\AO-shaping\docs\SLM远程光斑整形.docx` 提出了独立的 Pearson/CV/
箱外能量项、阶段权重、重复帧噪声校准、归一化前角背景减除、几何注册、梯度尺度平衡、
自适应扰动、信赖域与回溯接受策略。上述试验覆盖了前两类得分变更与噪声校准。100 像素
目标仍远非均匀：最佳重放 CV 约 2.46。背景/注册与自适应搜索想法仍需用相同的调试与重放
协议予以孤立测试。该文档的例子是 44×33 矩形使用八阶模式，因此其数值设置不直接适用于
本 100 像素方形 / n_max=8 实验系统。

![1791968052647](image/README/1791968052647.png)

![1793269054501](image/README/1793269054501.png)![1791968216537](image/README/1791968216537.png)

## 当前实验方案

- 2026-10-28：[多形状 × 三尺度同载波闭环整形（Session A 1200 原生 px）](multishape_scale/multishape_scale_planning_20261028.md)；规划/实验中记录/实验后分析/设备会话/下一轮方案见 `multishape_scale/`。Session A 全部完成，Session B（600）/C（200）未开始；CV 随曝光单调上升并饱和为新增硬约束。
- 2026-10-22：[相机主动离焦下的物理预测模型调优与可微优化方案](physical_forward_defocus_plan_20261022.md)。保持当前相机位置，先做离焦/转向及几何探测，以未补偿与 SLM 聚焦补偿两分支配对验证，再进入可微整形；本文没有新增实验数据。
