# 整形经验报告来源清单

<!-- provenance:start -->
> **生成脚本**: [`scripts/ml/shaping_experience_inventory.py`](../../../../scripts/ml/shaping_experience_inventory.py)
> **复现命令**: `python scripts/ml/shaping_experience_inventory.py`
> **运行环境**: 离线只读扫描 report/ 下整形相关 Markdown；无设备
> **说明**: 169 份报告的标题、行数、SHA-256 与逐行证据摘录；正文主报告为人工撰写。
<!-- provenance:end -->

由脚本自动生成；哈希与逐行证据见 `source_inventory.json`。

| 报告 | 行数 | SHA-256 前 12 位 |
|---|---:|---|
| [Beam-Shaping Benchmark (simulation)](../../../benchmarks/device_less_full/beam_shaping_benchmark_metrics.md) | 32 | `978cf189f1d8` |
| [基准测试: gs × circle](../../../benchmarks/device_less_full/gif/gs_circle/gs_circle_metrics.md) | 16 | `d22271215bae` |
| [Benchmark: gs × gaussian](../../../benchmarks/device_less_full/gif/gs_gaussian/gs_gaussian_metrics.md) | 16 | `55d070b41dba` |
| [Benchmark: gs × square](../../../benchmarks/device_less_full/gif/gs_square/gs_square_metrics.md) | 16 | `c5d968ad4d61` |
| [Benchmark: spgd-sim × circle](../../../benchmarks/device_less_full/gif/spgd-sim_circle/spgd-sim_circle_metrics.md) | 16 | `af1f83f46cb6` |
| [Benchmark: spgd-sim × gaussian](../../../benchmarks/device_less_full/gif/spgd-sim_gaussian/spgd-sim_gaussian_metrics.md) | 16 | `511ea3a98edd` |
| [Benchmark: spgd-sim × square](../../../benchmarks/device_less_full/gif/spgd-sim_square/spgd-sim_square_metrics.md) | 16 | `ce74e824eb4e` |
| [diff-beam 固定边长方形整形 — 硬件经验记录 (Santec SLM200 + 大恒 CCD)](../../../diff_beam/diff_beam_frame_analysis/README.md) | 258 | `2c8df1f84bf9` |
| [FourierGSNet 管线集成测试报告](../../../fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md) | 135 | `4d7ef536d527` |
| [slm-gsnet 实验方形整形运行报告 (2026-10-01)](../../../fouriergsnet_pipeline/hardware_run_20261001.md) | 227 | `9e5875b0b440` |
| [GS 家族整形下一步尝试方案（slm-gs-refine × FourierGSNet）](../../../fouriergsnet_pipeline/next_attempt_plan.md) | 146 | `0855667b9504` |
| [FourierGSNet 离线训练报告](../../../fouriergsnet_pipeline/offline_training/report.md) | 164 | `27b212217656` |
| [FourierGSNet 硬件验证 TODO](../../../fouriergsnet_pipeline/TODO.md) | 143 | `7b590f7e8808` |
| [FourierGSNet 湍流仿真矩阵报告](../../../fouriergsnet_sim/fouriergsnet_sim_report/report.md) | 450 | `5b7edd204620` |
| [hwdataset 语料分布与特征分析](../../../hwdataset_corpus/hwdataset_corpus_report/report.md) | 414 | `a6382e14b354` |
| [逆向光束整形模型详解 (PhasorUNet)](../../../inverse_shaping_unet/inverse_shaping_model_report/model.md) | 287 | `9680e53bdc68` |
| [逆向光束整形 U-Net —— 首个真实语料结果](../../../inverse_shaping_unet/inverse_shaping_report/report.md) | 145 | `58af812e1aa6` |
| [Loss x algorithm comparison (offline sim bench)](../../../loss_algorithms_smoke/loss_algorithms/report.md) | 46 | `60f1c13be1c4` |
| [物理预测模型改进尝试：逐项贡献、术语与图解读](../../../loss_defects/forward_search_report/forward_search_report.md) | 340 | `06d3523e598a` |
| [逆向整形研究报告（正向 + 反向 pred vs true）](../../../loss_defects/inverse_design_report/inverse_design_report.md) | 345 | `d5cd38d26429` |
| [Process log — forward model & inverse shaping optimisation](../../../loss_defects/PROCESS.md) | 1376 | `3009a250cedf` |
| [Forward-model / loss defect investigation](../../../loss_defects/README.md) | 373 | `c84a51dc6119` |
| [MiiCam 自动曝光算法实验报告](../../../miicam_auto_exposure/miicam_auto_exposure_probe/report.md) | 296 | `63891cd4a6c9` |
| [SAC / Robust-RL 训练运行分析报告](../../../models_analysis/models_report/report.md) | 191 | `37edb3027a2b` |
| tmp_sac_run — 临时调试家族最佳 run 成果展示（`report/models_analysis/models_report/tmp_sac_run_showcase.md`，gitignored 产物不可入库） | 99 | `ae89931e5244` |
| [传统AO仿真环境Reward问题分析与解决](../../../models_analysis/reward_analysis.md) | 170 | `0f6669ecdaa4` |
| [闭环整形目标函数：物理误差感知 Loss 的取舍记录](../../../pib_loss_terms/README.md) | 155 | `62ef810aa5c1` |
| [PIB 优化器功能报告（完整增强版）](../../../pib_optimizer_functional_report.md) | 208 | `8ca957406fb7` |
| [艾里斑尺度标定与自动探测（理想衍射极限光斑）](../../../shape_trials/airy_scale_20261201/airy_scale.md) | 115 | `afc947652ba1` |
| [理想衍射极限光斑（Airy）：形状入库、尺度换算与实验系统自动标定（2026-12-01）](../../../shape_trials/airy_scale_20261201/airy_shape_20261201.md) | 151 | `de457b0ae62a` |
| [M3 锚定闭环验收：方向门禁通过但实测核心 CV 未达 ≤0.10（anchored_m3 20261116）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 118 | `06d772090c50` |
| [光阑关闭状态 side=1200 整形复现与可微优化效率（2026-11-09）](../../../shape_trials/aperture_closed_20261109/aperture_closed_shaping_20261109.md) | 202 | `fc27d0616958` |
| [SLM 轴向移动的模型代价与再辨识（仿真，2026-10-29）](../../../shape_trials/axial_move_sim/axial_move_sim_20261029.md) | 233 | `44ed6e7a5584` |
| [SLM 偏离前焦面的物理预测模型校正（2026-10-26）](../../../shape_trials/axial_plane/axial_plane_20261026.md) | 95 | `7d99cfc17127` |
| [黑盒路径：离线诊断与修复（2026-10-29）](../../../shape_trials/blackbox_path/analysis_20261029.md) | 211 | `923e0b89b92a` |
| [黑盒路径重放：同曝光物理采集结果（2026-10-29）](../../../shape_trials/blackbox_path/artifacts/live_acquisition_20261029.md) | 165 | `5b7fd16a4997` |
| [黑盒路径：两次会话的现场记录与验收复核（2026-10-29）](../../../shape_trials/blackbox_path/live_20261029.md) | 137 | `5daada3220ed` |
| [新光路黑盒适配：实验规划（2026-10-29）](../../../shape_trials/blackbox_path/planning_20261029.md) | 23 | `3e4969677d8c` |
| [Transfer-chain radiometric units: device-free reproduction (2026-10-29)](../../../shape_trials/blackbox_path/sim_units_20261029.md) | 78 | `7d28f7c2bb36` |
| [C0 配对对照重跑（P0-2）：ABBA 窗口 × MDE margin](../../../shape_trials/c0_paired_baseline_20261130/c0_paired_baseline.md) | 37 | `e04e023ffd69` |
| [可微整形默认 8 候选并行：改动、验证与代价 2026-11-17](../../../shape_trials/candidate_parallelism_20261117.md) | 116 | `328aca8a0fc9` |
| [模型-实测增益兑现率标定（A3）与实测兑现率门禁重放（A2/A5）](../../../shape_trials/closed_loop_gain_calibration_20261130/gain_calibration.md) | 47 | `a209d61ae088` |
| [闭环整形流程与速度分析（2026-11-25）](../../../shape_trials/closed_loop_speed_tsne_20261125/closed_loop_speed_analysis_20261125.md) | 115 | `4094727402e0` |
| [无历史权重与无 GS 的冷启动整形实验（2026-10-26）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 228 | `37156ebd4d02` |
| [冷启动物理预测模型 CV 误差的曝光偏置诊断（2026-10-26）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 87 | `1a83f8027d98` |
| [持续整形（矩形过渡）功能实施报告](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md) | 837 | `7475060c6b96` |
| [issue #238 串扰核探针：理想前向离线对照（2026-11-28）](../../../shape_trials/crosstalk_20261128/summary.md) | 67 | `fcf319d75b1a` |
| [同曝光暗场采集与归档记录（2026-11-19）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 99 | `61aa0c7ac812` |
| [`--debug-weights` 实验系统验证报告（2026-11-21）](../../../shape_trials/debug_weights_real_verification_20261121.md) | 242 | `13a9cc1ac656` |
| [离焦光路下的可微整形（2026-10-23）](../../../shape_trials/defocus_differentiable/defocus_differentiable_20261023.md) | 150 | `79524d5bf52b` |
| [光路变化后的重标定（2026-10-23，第二轮）](../../../shape_trials/defocus_differentiable/defocus_differentiable_20261023_r2.md) | 106 | `204e91f0e5aa` |
| [可微优化的效率拆解（2026-11-08）](../../../shape_trials/defocus_differentiable/diffopt_efficiency_20261108.md) | 388 | `6cbd39f3276f` |
| [下一轮器件响应矫正与多形状可微整形方案（2026-10-23）](../../../shape_trials/defocus_differentiable/multishape_forward_plan_20261023.md) | 237 | `f13c8c5f4524` |
| [离焦光路下的可微整形测试方案（2026-10-23）](../../../shape_trials/defocus_differentiable_test_plan_20261023.md) | 26 | `1ad2168f6356` |
| [可微优化逐轮 SLM 相位回放与逐像素单调性诊断](../../../shape_trials/diff_phase_monotonicity_replay_20261121.md) | 133 | `8a435b38150a` |
| [方向自适应 ABBA 离线判读（自动生成）](../../../shape_trials/direction_abba_20261201/direction_abba_analysis_r2.md) | 57 | `45cb9a102b3b` |
| [方向自适应 ABBA 智能采样复核（2026-12-01）](../../../shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md) | 164 | `441747207778` |
| [同方向多幅值 ABBA 判读报告（2026-12-01）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 192 | `4256449649d6` |
| [同方向多幅值 ABBA 判读](../../../shape_trials/direction_amplitude_abba_20261201/run1/amplitude_abba_analysis.md) | 167 | `426201783c6e` |
| [同方向多幅值 ABBA 判读](../../../shape_trials/direction_amplitude_abba_20261201/run2/amplitude_abba_analysis.md) | 158 | `4dfc166a7aa5` |
| [同方向多幅值 ABBA 判读](../../../shape_trials/direction_amplitude_abba_20261201/run3/amplitude_abba_analysis.md) | 136 | `b70d8b40b15d` |
| [同方向多幅值 ABBA 判读](../../../shape_trials/direction_amplitude_abba_20261201/run4/amplitude_abba_analysis.md) | 138 | `d86147e55521` |
| [可微整形物理预测模型 Jacobian 方向诊断（合并报告，20261112）](../../../shape_trials/direction_diagnosis_20261112/direction_diagnosis_20261112.md) | 151 | `1c2071001f80` |
| [Experiment Plan: Transfer Learning + Closed-Loop Dual Optimization on Physical Hardware](../../../shape_trials/dual_optimization/experiment_plan_20261027.md) | 492 | `5323593c9e97` |
| [效率匹配两份旧结果的统一窗口口径复算](../../../shape_trials/efficiency_match_overlap_recompute_20261130/window_table.md) | 69 | `6f2a51c922c8` |
| [形状目标整形实验总结报告（2026-10-09 ~ 2026-10-19）](../../../shape_trials/experiment_summary_20261016.md) | 439 | `bd9cb07285fb` |
| [跨系列联合分析与下一步实验计划（2026-10-22）](../../../shape_trials/experiment_summary_20261022.md) | 338 | `88b51e98f2b4` |
| [形状整形周度总结报告（2026-11-02 ~ 2026-11-08）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 342 | `3b0212f5830a` |
| [光路变化后如何最快适配：少参数在线微调 (2026-10-13)](../../../shape_trials/fast_recal_adapter/fast_recal_adapter.md) | 322 | `b35b6f32877d` |
| [物理预测模型极性核查与单模屏方向门禁（20261107）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 147 | `332c04886657` |
| [E2/E3 设备实验预注册清单与执行步骤（2026-12-02）](../../../shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md) | 76 | `dbbb3ca16bcb` |
| [F08 局部残差模型离线比较（2026-12-02）](../../../shape_trials/forward_model_review_20261201/artifacts/e3_model_compare_offline_20261202.md) | 21 | `14fbcea981a1` |
| [物理预测模型十日复盘：拟合不足、修复清单与神经网络验证计划](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 308 | `f9dd443aaec8` |
| [超视场开环预测、D 最优主动探测与物理约束残差拟合（仿真，2026-11-01）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 451 | `8c27f53147cf` |
| [新 checkpoint 方向门与混合参数离线判读（2026-11-18）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 100 | `7cf936431c54` |
| [G3 `cv_phase` / `cv_intensity` 插值对比审计（2026-11-28）](../../../shape_trials/g3_interpolation_20261128/summary.md) | 51 | `ccc4f1cdaf55` |
| [门控循环残差头对比：gated / attention vs memoryless（#239 groundwork）](../../../shape_trials/gated_recurrent_20261107/gated_recurrent_20261107.md) | 122 | `bfa276438033` |
| [CCD 焦后离焦下的 GS 匀化仿真（2026-10-19）](../../../shape_trials/gs_defocus_sim/gs_defocus_sim_20261019.md) | 455 | `cc83e89df4a9` |
| [GS 金标参照：模拟上界与平相位对照](../../../shape_trials/gs_golden_reference/gs_golden_reference.md) | 70 | `a8ef4eae5a0a` |
| [GS 方法实验对照与形状验收预检（2026-10-15）](../../../shape_trials/gs_refine/gs_issue_live_20261015.md) | 225 | `78bb05316271` |
| [GS 重构后真实设备调试（2026-10-12）](../../../shape_trials/gs_refine/gs_refine_live_20261012.md) | 118 | `685701da9a32` |
| [GS → Zernike → SPGD 匀化实验：阶数扫描已就绪，请求实验执行](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.issue.md) | 98 | `54955ea74b54` |
| [GS → Zernike → SPGD 匀化实验：实验测试计划](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md) | 339 | `b8765e130143` |
| [GS 相位匀化与剔零级均匀度实验试验（2026-10-15）](../../../shape_trials/gs_refine/gs_uniformity_live_20261015.md) | 106 | `f57cfa62f77f` |
| [GSNet 混合瞳面相位离线验证（2026-10-13）](../../../shape_trials/gs_refine/gsnet_hybrid_offline_20261013.md) | 112 | `4e1ae8f3f5bd` |
| [2026-10-10 在线方斑整形复测](../../../shape_trials/gs_refine/online_20261010.md) | 229 | `3852e01a8dab` |
| [仿真指标与守卫五波交付（`feat/sim-metrics-waves`）](../../../shape_trials/gs_refine/sim_metrics_waves.md) | 137 | `cfa2377a2c5e` |
| [SLM 整形的实测离轴载波（2026-10-15）](../../../shape_trials/gs_refine/zero_order_blaze_20261015.md) | 42 | `e51481d568d6` |
| [slm-gs-refine 物理预测模型标定 (2026-10-13)](../../../shape_trials/gs_refine_fwdmodel/gs_refine_fwdmodel_calibration.md) | 260 | `4c2670f89dd4` |
| [GS-refine Zernike 阶数扫描 (uniformity)](../../../shape_trials/gs_refine_zernike/gs_refine_zernike_uniformity.md) | 167 | `8057c671b5a2` |
| [GUI 闭环整形「完成整形后」能量利用率 vs SLM 衍射效率 (2026-11-25，2026-11-26 修订)](../../../shape_trials/gui_closed_loop_energy_efficiency_20261125.md) | 291 | `2e24f18c8ca6` |
| [GUI 闭环整形功能实验验证（2026-10-14）](../../../shape_trials/gui_closed_loop_shaping/gui_closed_loop_shaping_20261014.md) | 317 | `38520401a891` |
| [HMWS 五点 Zernike 探测实验系统验证：焦面扫描与五帧采集（8-bit 首采 + 12-bit 重采）](../../../shape_trials/hmws_zernike_probe/hmws_zernike_probe_20261124.md) | 221 | `801708b1a91e` |
| [`hw_defocus_zernike/` 的输入契约（按轮归档）](../../../shape_trials/hw_defocus_zernike/artifacts/README.md) | 119 | `1bc3fbc5df8b` |
| [硬件离焦扫描 + 多阶泽尼克匀化测试报告（2026-10-20）](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md) | 812 | `a320b0c303c9` |
| [硬件离焦扫描 + 多阶泽尼克匀化测试报告（2026-10-21）](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md) | 869 | `54a4168beda4` |
| [硬件离焦扫描 + 多阶泽尼克匀化测试报告（2026-10-22）](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261022.md) | 915 | `785358bf4c98` |
| [硬件深度匹配复测与全口径仿真：主动探针样本效率终判（2026-11-05）](../../../shape_trials/hw_depth_matched/hw_depth_matched_20261105.md) | 88 | `ae8aecbc086c` |
| [GS 方形光斑三段扫描：边长 / Zernike 阶数 / 闪耀光栅（2026-10-23）](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md) | 935 | `588daf43d1cd` |
| [W1130 #247 采集前轴路由断言](../../../shape_trials/hw_window_20261130_direction_freeze/route/axis_route_assert.md) | 89 | `7563d95d620a` |
| [W1130 #247 方向判据判读（自动生成）](../../../shape_trials/hw_window_20261130_direction_freeze/verdict/direction_verdict.md) | 150 | `4f0bd454a065` |
| [理想光路静态整形实验测试报告 (2026-11-17)](../../../shape_trials/ideal_path_static_test_20261117/README.md) | 109 | `f38cbb06a85a` |
| [在线回灌是否提升验证集 NRMSE——issue230（2026-11-05）](../../../shape_trials/issue230_refeed/issue230_refeed_20261105.md) | 139 | `4fead1e39484` |
| [Issue #235：冻结模型全幅形态诊断（Q1–Q3，整幅面，离线 2026-11-17）](../../../shape_trials/issue235_model_fill_diagnostic_20261117/issue235_model_fill_diagnostic_20261117.md) | 73 | `7ac8bc88836e` |
| [Issue #235 model-fill diagnostic (2026-11-17)](../../../shape_trials/issue235_model_fill_diagnostic_20261117/summary.md) | 67 | `3919b1b76430` |
| [Issue #235 P1：零级中心四口径离线对账（2026-11-20）](../../../shape_trials/issue235_zero_order_four_method_20261120/issue235_zero_order_four_method_20261120.md) | 93 | `8fcef03dd62e` |
| [Issue #247：波形族归因窗口 v2 实测报告（2026-11-23 / 采集于 2026-11-24）](../../../shape_trials/issue247_waveform_attribution_20261123/issue247_waveform_attribution_20261123.md) | 160 | `c57344a1b89f` |
| [Issue #247：tilt / 离焦下零级与目标级的分离实测（2026-11-17）](../../../shape_trials/issue247_zero_order_20261117/issue247_zero_order_20261117.md) | 100 | `b498b8dad2b6` |
| [§6.1 方向门 + 强度门联合重拟合（issue #234 / #236）](../../../shape_trials/joint_refit_20261128/summary.md) | 77 | `2b61489e61a6` |
| [三日报告诊断与局部物理预测模型可微整形（2026-11-03）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 87 | `e445aa54310e` |
| [离线损失函数比较（20261107，[issue #236](https://github.com/ywzhang909/AO-shaping/issues/236)）：方向中位 + 核心61 Pearson](../../../shape_trials/loss_compare_20261107/loss_compare_20261107.md) | 85 | `06bf11593b06` |
| [catA / catB / C06 倍率与归一化对齐审计（2026-11-28）](../../../shape_trials/magnification_alignment_20261128/summary.md) | 53 | `8b705f777dcf` |
| [任意形状掩模闭环整形: 标定孪生离线验证 (2026-10-31)](../../../shape_trials/mask_closed_loop/mask_closed_loop_20261031.md) | 194 | `42dddf9b1f2e` |
| [measured_forward_refine_20261107 规划报告](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 230 | `25f5bf1c0eb4` |
| [MIL transfer 模型在环闭环 2026-11-30：曝光前处理、refit 加速与实验 10 轮验收](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 356 | `cda63f9d4bbd` |
| [冻结模型方向实测诊断（2026-11-17，14 帧）](../../../shape_trials/model_direction_hw_20261117/model_direction_hw_20261117.md) | 139 | `1d5f4c4461ea` |
| [model-in-loop 实验系统 A/B campaign 报告 (20261021)](../../../shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md) | 310 | `574208abd5c7` |
| [物理预测模型闭环整形实验记录（2026-10-13）](../../../shape_trials/model_in_loop/model_in_loop_live_20261013.md) | 765 | `7523a946d819` |
| [Model-in-loop 实验复核（2026-10-14）](../../../shape_trials/model_in_loop/model_in_loop_live_20261014.md) | 191 | `7d4670af36c9` |
| [Model-in-loop 实验预检（2026-10-15）](../../../shape_trials/model_in_loop/model_in_loop_live_20261015.md) | 48 | `80a2305120a9` |
| [Model-in-loop 匀化权重与重拟合实验对照（2026-10-16）](../../../shape_trials/model_in_loop/model_in_loop_live_20261016.md) | 178 | `322866ed1e77` |
| [相机位置调整后的物理预测模型校正与多形状整形（2026-10-19）](../../../shape_trials/model_in_loop/model_in_loop_live_20261019.md) | 589 | `1c68d5c5e087` |
| [物理预测模型闭环整形：暂停期间工作与恢复实验条件](../../../shape_trials/model_in_loop/model_in_loop_next_steps_20261013.md) | 104 | `e3deb4c0ec3c` |
| [物理预测模型闭环：暂停实验交接（2026-10-13）](../../../shape_trials/model_in_loop/model_in_loop_pause_handoff_20261013.md) | 49 | `1dc76f1c23ba` |
| [MIL (model-in-loop) 单次运行记录报告 — 20261021_172309](../../../shape_trials/model_in_loop/model_in_loop_record_20261021_172309.md) | 264 | `5bb87949e4bc` |
| [Model-in-loop 方斑均匀度实验（2026-10-16 下午）](../../../shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md) | 451 | `acbfd67b613d` |
| [当前功率与主动离焦条件下的物理预测模型实验（2026-10-22）](../../../shape_trials/model_in_loop/physical_forward_defocus_live_20261022.md) | 352 | `b6318e46c95f` |
| [物理预测的采样、像素积分、曝光偏置与峰宽诊断（2026-10-22，第二阶段）](../../../shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md) | 259 | `126a4e589065` |
| [不确定性采样探针 (R-82/R-86) 验收：带限约束才是关键（2026-10-16）](../../../shape_trials/model_in_loop/uncertainty_probe_hw_20261016.md) | 173 | `f8d2c93e6ec2` |
| [model-in-loop 验证集探针的 K 折交叉验证](../../../shape_trials/model_in_loop_cv/model_in_loop_cv.md) | 125 | `9bbf5c5bca2e` |
| [物理预测模型闭环整形：优化效果与效率（model_optim_efficiency 20261116）](../../../shape_trials/model_optim_efficiency_20261116/model_optim_efficiency_20261116.md) | 174 | `a2cd8e2dae93` |
| [1200 CCD 像元多形状的物理预测模型可微整形（从零训练，2026-10-27）](../../../shape_trials/multishape1200/multishape1200_20261027.md) | 166 | `7053d426899b` |
| [#213 墙钟成本分解 — repro1200_20261109 会话（2026-11-11 离线分析）](../../../shape_trials/multishape1200/wall_clock_budget_20261111.md) | 134 | `c84c26b4081e` |
| [当前配置下的可微整形能力测试（长方形目标 + 末尾叠加倾斜）](../../../shape_trials/multishape_capability/capability_rectangle_20261023_191444.md) | 87 | `726beeda98a0` |
| [当前配置下的可微整形能力测试（正方形目标 + 末尾叠加倾斜）](../../../shape_trials/multishape_capability/capability_square_20261023_182153.md) | 87 | `0569b861a1ce` |
| [当前配置下的可微整形能力测试（五角星目标 + 末尾叠加倾斜）](../../../shape_trials/multishape_capability/capability_star_20261023_191213.md) | 87 | `30ed33bdf1c7` |
| [当前配置下的可微整形能力测试（三角形目标 + 末尾叠加倾斜）](../../../shape_trials/multishape_capability/capability_triangle_20261023_191105.md) | 87 | `a5e8153da074` |
| [2026-10-23 多形状整形诊断与当前光路迁移记录](../../../shape_trials/multishape_capability/diagnosis_and_transfer_20261023.md) | 319 | `501337384dd6` |
| [离焦光路下正方形、长方形、三角形整形：从零探测、物理预测模型微调与实验复现](../../../shape_trials/multishape_capability/physical_multishape_reproduction_20261023.md) | 723 | `85dce8968196` |
| [不同形状的可微整形能力对比（2f 实验系统，0.80 ms）](../../../shape_trials/multishape_capability/shape_comparison_20261023.md) | 105 | `59241a0b0b50` |
| [2026-10-29 设备在线多尺度整形：实验中记录](../../../shape_trials/multishape_scale/live_20261029_device_session.md) | 908 | `1b5c2848a50e` |
| [多形状 × 三尺度同载波闭环整形：实验后分析（2026-10-28）](../../../shape_trials/multishape_scale/multishape_scale_analysis_20261028.md) | 209 | `f2afeafa6d80` |
| [多形状 × 三尺度同载波闭环整形：实验中记录（2026-10-28）](../../../shape_trials/multishape_scale/multishape_scale_live_20261028.md) | 647 | `497a09542ba9` |
| [多形状 × 三尺度同载波闭环整形：规划（2026-10-28）](../../../shape_trials/multishape_scale/multishape_scale_planning_20261028.md) | 248 | `e79c1523ce86` |
| [多形状物理预测模型闭环整形 campaign 的耗时剖析与写放大治理（2026-10-28）](../../../shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md) | 465 | `8b0f4d0211c0` |
| [2026-10-29 之后的下一步：质量改善实施方案](../../../shape_trials/multishape_scale/next_round_20261029.md) | 555 | `cfcc6a74ca9b` |
| [1000 px 正方形：展宽后可微优化的归档与实验协议（2026-10-30）](../../../shape_trials/multishape_scale/square_1000_diff_abba_20261030.md) | 938 | `2bba4f236762` |
| [可微光束整形：B=2 多起点批量并行与 CPU→GPU 整合分析](../../../shape_trials/multistart_batch_and_cpu_gpu_analysis_20261121.md) | 148 | `0ceb5d885ac7` |
| [无 GS 冷启动、曝光偏置与非线性修正：实验后分析（2026-10-27）](../../../shape_trials/no_gs_ccd_moved/analysis_20261027.md) | 155 | `75eca60f3464` |
| [CCD 移动后无 GS 冷启动：实验中记录（2026-10-27）](../../../shape_trials/no_gs_ccd_moved/live_20261027.md) | 90 | `6dadd777b195` |
| [当前 epoch fresh 单模屏离线双门评估（2026-11-18）](../../../shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md) | 189 | `1d91e4843375` |
| [光路变化后的在线重标定：效率分析 (2026-10-13)](../../../shape_trials/online_recal_efficiency/online_recal_efficiency.md) | 344 | `ceae6da43578` |
| [两套光路现状描述（截至 2026-11-09，历史判断已过期）](../../../shape_trials/optical_path_status_20261109.md) | 59 | `14e9d67ea878` |
| [光路状态日志 — 2026-11-10 下线前诊断](../../../shape_trials/optical_path_status_20261110.md) | 134 | `341dd9f77722` |
| [phase_sign 作用域实验（issue #235）— 离线结果](../../../shape_trials/phase_scope_20261107/phase_scope_20261107.md) | 51 | `ccbc40ee009b` |
| [相机主动离焦条件下的物理预测模型调优与可微整形实验方案](../../../shape_trials/physical_forward_defocus_plan_20261022.md) | 204 | `d2dbff177bab` |
| [无 GS 起点的物理预测模型与可微整形方案（2026-10-27）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 317 | `57535a0d176c` |
| [闭环 refit A/B–ABBA 主实验计划（默认 vs refit）](../../../shape_trials/physical_refine/closed_loop_refit_abba_plan_20261124.md) | 54 | `ae4f0d0313f9` |
| [采集脚本单会话复用（方案 A）实施报告](../../../shape_trials/physical_refine/device_session_reuse_20261124.md) | 110 | `c7608c4cd938` |
| [Transfer fit 运行对照（offline）](../../../shape_trials/physical_refine/fit_compare_m3_20261118.md) | 166 | `b9b15199d499` |
| [Transfer fit 运行对照（offline）](../../../shape_trials/physical_refine/fit_compare_m3_z11_vs_z21_20261118.md) | 208 | `5ac7ec801238` |
| [Transfer fit 运行对照（offline）](../../../shape_trials/physical_refine/fit_compare_m3_z21_20261118.md) | 167 | `128f25b88be5` |
| [物理预测模型迁移实施报告：三档 zernike_block 微调、结构化探针与在线回灌（2026-11-07）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 266 | `531ab23f314a` |
| [物理预测模型结构·微调·光路探测·可微优化技术报告（含 issue #229 迁移学习整合方案）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 549 | `9b8019fefd1d` |
| [物理会话闭环相位微调与相差拟合：规划（2026-11-02）](../../../shape_trials/physical_refine/physical_refine_plan_20261102.md) | 89 | `0ebf2e22aaa1` |
| [测量传递层、对齐评分与有界零级：离线结果和下一次实验准备（2026-11-02）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 249 | `b5991c7dd138` |
| [测量传递层、对齐评分与有界零级：离线结果 2026-11-03](../../../shape_trials/physical_refine/physical_refine_results_20261103.md) | 126 | `69ff9127b709` |
| [下一轮目标形状 CCD 验收准备（离线计划，2026-11-18）](../../../shape_trials/physical_refine/target_shape_ccd_acceptance_plan_20261118.md) | 144 | `f7fa235e6a7b` |
| [Transfer 初始化 + MIL 式参数更新：实验采集准备（2026-11-18）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 425 | `70c4a413907b` |
| [pilot 多形状 run 图文复盘（4 形状 × 2 块 × 5 步，2026-11-28）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 268 | `24f1f43cabc6` |
| [受照光瞳实测与边缘判据修正（2026-12-02）](../../../shape_trials/pupil_extent_20261202/pupil_extent_20261202.md) | 162 | `d40de0f9da0f` |
| [形状目标试验（2026-10-09）](../../../shape_trials/README.md) | 296 | `c88bcdfd7a2a` |
| [§12.11.5 S1 判据②–⑥ 离线判读（2026-11-27）](../../../shape_trials/s1_offline_judge_20261127/judgment.md) | 68 | `5eb79a54a1bc` |
| [S1e 修复后重采·正式判读报告（2026-11-27）](../../../shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127.md) | 159 | `d61c8be3b4f6` |
| [s1e_postfix_official_20261127_tables](../../../shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127_tables.md) | 21 | `ffbb212ca7ae` |
| [S1e 修复后重采·离线准备报告（2026-11-26）](../../../shape_trials/s1e_postfix_20261126/s1e_postfix_offline_prep_20261126.md) | 87 | `61e440c9fea1` |
| [S1e 同字节探针判读报告 —— 变体 P（物理断电重启，2026-11-26）](../../../shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126.md) | 200 | `2f528169f38a` |
| [s1e_arm_p_20261126_tables](../../../shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126_tables.md) | 21 | `52375a3eee43` |
| [S1e arm P D5 同序位跨变体对比](../../../shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_d5_20261126_tables.md) | 30 | `da118830f447` |
| [S1e 同字节探针判读报告（2026-11-26）](../../../shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126.md) | 191 | `e3ead0edeaf6` |
| [s1e_same_bytes_probe_20261126_tables](../../../shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126_tables.md) | 21 | `8f10c287d75d` |
| [run_01 作废：全场无有效光强](../../../shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/CAPTURE_INVALID_evidence.md) | 29 | `fe5859ba2ece` |
| [作废判读产物（run_01 无光）](../../../shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/README.md) | 19 | `b03bbfe93fc7` |
| [S1f 随机抖动归因判读 (issue247-s1f-jitter-attribution-judgment/v1)](../../../shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/s1f_jitter_attribution_judgment_tables.md) | 25 | `63039be7a0ad` |
| [S1f 随机抖动归因判读 (issue247-s1f-jitter-attribution-judgment/v1)](../../../shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_judgment_tables.md) | 63 | `41f1f5499c97` |
| [S1f 随机抖动归因正式判读报告（2026-11-27）](../../../shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_official_20261127.md) | 117 | `7d457f408a98` |
| [S1f 随机抖动归因探针 · 离线准备报告](../../../shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_prep_20261127.md) | 204 | `906bb5e69f2b` |
| [实验系统可微整形速度计时：随机起步 square（shape_transition 20261107）](../../../shape_trials/shape_transition/shape_transition_timing_20261107.md) | 118 | `2c360ea250fb` |
| [光束整形报告综述：光路失配、物理设备限制与算法缺陷（2026-11-03）](../../../shape_trials/shaping_issues_review/shaping_issues_review_20261103.md) | 287 | `71fb2303df9c` |
| [Issue #238：1×1 共享响应 LUT 与像素串扰核规划](../../../shape_trials/shared_lut_crosstalk_20261107/shared_lut_crosstalk_20261107.md) | 203 | `7ae68e3b1e6a` |
| [仿真预训练与无 GS 迁移复现（2026-10-24）](../../../shape_trials/sim_pretrain_transfer/sim_pretrain_transfer_20261024.md) | 215 | `57742c49077f` |
| [仿真 vs 实测 对照尺 (2026-10-22)](../../../shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261022.md) | 243 | `1bc0c9bf94ab` |
| [仿真 vs 实测 对照尺 (2026-10-22)](../../../shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261023.md) | 249 | `d4637999703c` |
| [V1.0 ↔ V2.0 数字孪生 逐项对照对比 (2026-10-23)](../../../shape_trials/sim_vs_hw/compare_v1_v2_20261023.md) | 193 | `54c3b9523737` |
| [数字孪生 vs 第三轮硬件实测: 逐项对照 (2026-10-22)](../../../shape_trials/sim_vs_hw/sim_vs_hw_20261022.md) | 193 | `7b16d2de2642` |
| [数字孪生 vs 第三轮硬件实测: 逐项对照 (2026-10-22)](../../../shape_trials/sim_vs_hw/sim_vs_hw_20261023.md) | 190 | `e653c95aab64` |
| [B-1 单模 ABBA 标定、GIF 与智能采样复核（2026-11-30）](../../../shape_trials/single_mode_abba_20261130/single_mode_abba_20261130.md) | 187 | `ba9e9789ae99` |
| [相位→场响应比值标定（A7 离线首版，`response_ratio`）](../../../shape_trials/single_mode_response_ratio_20261130/response_ratio.md) | 79 | `f32316a43412` |
| [动态整形速度解耦采集报告（2026-11-20）](../../../shape_trials/speed_decouple_capture_20261120.md) | 127 | `6e99b3be477c` |
| [SPGD 闭环照明漂移对消 A/B (数字孪生, #144 第 1 项 / #36 判据)](../../../shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md) | 83 | `e3b078cc12aa` |
| [1200 CCD 像元正方形的物理预测模型可微匀化（2026-10-26）](../../../shape_trials/square1200/square1200_20261026.md) | 195 | `6ba15ec33503` |
| [1200 CCD 像元方形：严格验收与非单调探索对照（2026-10-26）](../../../shape_trials/square1200_exploration/exploration_20261026.md) | 118 | `0dc5193e1775` |
| [star 块 CCD 实测远场对照：弥散圆斑（非星非方）（2026-11-07）](../../../shape_trials/star_farfield/star_farfield_20261107.md) | 68 | `658e40c74582` |
| [冻结目标与相位矩阵离线生成报告](../../../shape_trials/target_phase_matrix_20261120.md) | 82 | `6c1362407e7e` |
| [B 线：冻结物理预测模型重拟合与独立验证计划（2026-11-27）](../../../shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md) | 336 | `acf840569115` |
| [闭环整形重采实验清单（origin 修复后 · 2026-11-27）](../../../shape_trials/time_to_target_20261127/recapture_checklist_originfix_20261127.md) | 113 | `19cc0a668085` |
| [闭环整形到目标时间实测报告（2026-11-27）](../../../shape_trials/time_to_target_20261127/time_to_target_report_20261127.md) | 413 | `bcbde28c5bab` |
| [Transfer 优化器 K 候选并行：离线 GPU 微基准与实验口径（2026-11-17）](../../../shape_trials/transfer_candidates_timing_20261117/transfer_candidates_timing_20261117.md) | 90 | `3bd357322144` |
| Transfer 效率提升与闭环数据复用并行优化实验计划（2026-11-21）（2026-12-04 仓库清理时删除，保留条目与哈希以便追溯） | 211 | `fb6137159ba3` |
| [Transfer 物理预测模型几何残差适配验证报告](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 197 | `6d9516e6877a` |
| [transfer 模型在线训练参数变化可视化（2026-11-21）](../../../shape_trials/transfer_online_params/transfer_online_params_20261121.md) | 43 | `dd8d7286f351` |
| [Transfer 物理预测模型静态 CCD PSF 适配验证报告](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 151 | `557c8b32e803` |
| [Transfer shaping 算法计算流程与加速点分析（2026-12-02）](../../../shape_trials/transfer_speedup_analysis_20261202/transfer_speedup_analysis_20261202.md) | 130 | `6febbdc4d677` |
| [1200 像元方形：迁移学习适配预训练物理预测模型（手动干扰后，2026-10-27）](../../../shape_trials/transfer_square1200/transfer_square1200_20261027.md) | 175 | `93305579cc94` |
| [传输模型三层防泄漏快照与四分支预训练 —— 数字孪生首验 (#254 T3/T4)](../../../shape_trials/transfer_twin_snapshot_demo_20261127/report.md) | 30 | `0a189e5f2fda` |
| [slm-transfer-shapes 不确定性选样与少样本迁移实验（2026-11-04）](../../forward_model_synthesis_20261209/forward_model_synthesis_20261209.md) | 139 | `dac90d9ea469` |
| [三角形与五角星：1.5 倍窗口 shaping 与平面相位起始对比（2026-10-27）](../../../shape_trials/tri_plane_20261027/tri_plane_20261027.md) | 80 | `494af3fa79e6` |
| [探测相位与 CCD 画面解析 Zernike 相差：2f 光路仿真验证报告](../../../shape_trials/zernike_probe_sim/zernike_probe_sim_20261105.md) | 190 | `2462e1f3aaf4` |
| [2f 实验系统孪生-硬件对齐结论 (Gate 0 归因汇总)](../../../sim2f_bench/alignment_20261027/report.md) | 143 | `66e7e531181a` |
| [2f 实验系统数字孪生的远场尺度 / 离焦标定是否已失效 (纯离线诊断)](../../../sim2f_bench/optical_scale_20261027/report.md) | 248 | `64b3f0e80211` |
| [G0-4 未通过归因: 瞳面中心偏移扫描 (纯离线)](../../../sim2f_bench/twin_vs_hw_corpus/20261027/pupil_center_sweep.md) | 292 | `d23ba293b095` |
| [孪生 `ml.sim2f` 与 2f 实验语料的一致性 (纯离线, 只读 `data/debug/`)](../../../sim2f_bench/twin_vs_hw_corpus/20261027/report.md) | 271 | `c70c62fc9f52` |
| [2f 孪生上的整形闭环：摊销、闭环估计与静态光学的归因（2026-10-25）](../../../sim2f_shaping/closed_loop_20261025/report.md) | 386 | `f2abd60da1fa` |
| [TU/e 可微仿真四能力：本仓库 ML 仿真复现 + 实验对照（issue #149）](../../../sim_tue_methods/README.md) | 132 | `97c1f1281df2` |
| [数字孪生保真度验证: 理想孪生 vs 误差参数反演后的孪生 (20261021)](../../../simulation/bench_twin/bench_twin_fidelity_20261021.md) | 186 | `1b4cedfabe00` |
| [2f 数字孪生的可信度边界: 绝对画面像、变化方向不像, 以及可微整形在仿真里今天到底做了什么 (20261030)](../../../simulation/sim_credibility/sim_credibility_20261030.md) | 422 | `eaea790b96db` |
| [SLM #1 + Daheng 2f 实验系统实测标定报告 (2026-10-01)](../../../slm/bench/bench_calibration_20261001.md) | 246 | `78be171c8b2f` |
| [SLM 实验系统探针离线报告](../../../slm/bench_probe/report.md) | 281 | `741a26464a5c` |
| [SLM 硬件调试日报 (2026-09-08)](../../../slm/daily/daily_2026-09-08.md) | 155 | `6cc0e6172084` |
| [SLM 硬件实验日报 (2026-09-15)](../../../slm/daily/daily_2026-09-15.md) | 338 | `7cd005031a77` |
| [SLM 硬件实验日报 (2026-09-16)](../../../slm/daily/daily_2026-09-16.md) | 119 | `40f87de4ba7a` |
| [物理预测模型保真度阶梯 (execute)](../../../slm/differentiable_opt/artifacts/fidelity_ladder_20261116/ladder_summary.md) | 59 | `d246d73865cf` |
| [物理预测模型保真度阶梯 · 产物占位 (等待下一次设备会话)](../../../slm/differentiable_opt/artifacts/fidelity_ladder_20261116/README.md) | 83 | `d05b17b91230` |
| [物理预测模型缺陷拟合分析 (M3 绝对保真度数据)](../../../slm/differentiable_opt/artifacts/fwdmodel_fit_20261116/fwdmodel_fit.md) | 218 | `74da31aabe5c` |
| [物理预测模型参数拟合与可微共同优化离线验证 (2026-11-17)](../../../slm/differentiable_opt/artifacts/fwdmodel_fit_20261117/fwdmodel_fit_20261117.md) | 93 | `bdc971f8dc0d` |
| [可微分光束整形: Adam 学习率与动态调度扫描 (纯离线, 2026-11-16)](../../../slm/differentiable_opt/artifacts/lr_sweep_20261116/lr_sweep.md) | 77 | `7b942fb2a3f3` |
| [模型预测 vs 上屏实测: 离线一致性核对](../../../slm/differentiable_opt/artifacts/model_hw_fidelity_20261116/model_hw_fidelity.md) | 460 | `fe8af3f2958b` |
| [Step B 优化器 / 学习率 / 调度扫描（MIL Step B, 纯离线仿真）](../../../slm/differentiable_opt/artifacts/stepb_optimizer_lr_20261116/stepb_optimizer_lr.md) | 67 | `f473099585ea` |
| [可微相位优化 (20261022_213000) — 过程动画配套报告](../../../slm/differentiable_opt/differentiable_opt_animation_20261022.md) | 237 | `8525d996d9b5` |
| [可微分相位优化 (物理预测模型 + 反向传播) 硬件验证报告](../../../slm/differentiable_opt/differentiable_opt_report.md) | 359 | `d31dfa87afc6` |
| [焦点门禁的硬件验证 (2026-10-22)](../../../slm/differentiable_opt/focus_gate_verification_20261022.md) | 69 | `c80bdc58e916` |
| [冻结问题 `phys_20261116_01` 可微整形加速方案速度/质量公平筛选](../../../slm/differentiable_opt/kaxis_screening_20261123.md) | 133 | `a3d01f48d465` |
| [整形提速前后对比报告（2026-11-16）](../../../slm/differentiable_opt/speedup_before_after_20261116.md) | 333 | `17a6b97d0a88` |
| [可微整形现状总结（2026-11-17）](../../../slm/differentiable_opt/status_20261117.md) | 240 | `d2086d1aa7a5` |
| [闪耀光栅衍射效率: 平面态 0 级能转移走多少能量](../../../slm/diffraction_efficiency/hw_blaze_20261023/report.md) | 227 | `ddbc5306b651` |
| [衍射效率标定工具的非理想因素仿真（2026-10-22）](../../../slm/diffraction_efficiency/sim_nonideality_20261022.md) | 582 | `c95a894904c4` |
| [焦面补偿：相机离开 2f 焦面后的菲涅尔焦距实测](../../../slm/focus_plane_report/focus_plane_20261019.md) | 216 | `5dfe64423f45` |
| [纯 GS 方斑控制组 — 1000 px 目标 / 2f 实验系统](../../../slm/gs_control_1000px/report.md) | 588 | `ff579226593e` |
| [棋盘格 LUT 标定探测: 0 级谷值偏高与"未调制静态分量"假设](../../../slm/lut_checker_20261111/report.md) | 212 | `ca018e3d2661` |
| [Model-in-the-loop bench calibration (SLM-200 + Daheng)](../../../slm/model_in_loop_hw_runbook/model_in_loop_bench_calibration.md) | 691 | `bb94f2ea51c4` |
| [R-8 安全退出态的硬件验收（issue #145 / H-28）](../../../slm/pib_exit_safety/pib_exit_safety_20261025.md) | 340 | `41de7e2f4ce9` |
| [Report 2 — SLM 相位生成链路审计 + 矫正效果根因分析](../../../slm/report2.md) | 481 | `286368b0ed14` |
| [厂配波前矫正与 SPGD 优化实验记录（0516）](../../../slm/slm_rms_spgd/0516.md) | 16 | `ed9ae6af15a3` |
| [diff-shaping 直连本机硬件使用指南 (Santec SLM200 + MiiCam)](../../../slm/slm_shaping_diff/readme.md) | 163 | `d1332bf39540` |
| [SLM 方形光斑 SPGD 整形 (`spgd-square`) — 经验总结与故障分析](../../../slm/slm_square_spgd/README.md) | 228 | `19ff90293b5a` |
| [linearity](../../../slm/zernike_linearity/linearity.md) | 102 | `be18b12eb575` |
| [Zernike 响应矩阵 — 采集现场截图](../../../slm/zernike_response_matrix_report/capture.md) | 13 | `dce21ea31a7e` |
| [Zernike 响应矩阵报告 (创建 / 分析 / 检测)](../../../slm/zernike_response_matrix_report/report.md) | 213 | `fb4e625d8ed0` |
| [Zernike 响应矩阵重标 — 完整测试报告 (2026-09-16)](../../../slm/zernike_response_matrix_report/report3.md) | 151 | `695e1d729de6` |
| [Zernike 相位 → WFS 读数分布报告](../../../slm/zernike_wfs_report/report.md) | 321 | `c44a984af9d9` |
| [SPGD delta 扫描 (实验)](../../../slm_pib_bench/explore_delta/delta_scan.md) | 31 | `a5b94ed36ea0` |
| [SPGD delta 扫描 (实验)](../../../slm_pib_bench/explore_delta/delta_scan_large.md) | 26 | `9df10bcd67b3` |
| [SPGD delta 扫描（小 delta 档，已并入全扫描）](../../../slm_pib_bench/explore_delta/delta_scan_small.md) | 31 | `7c8dbe6ab16a` |
| [SLM 整形目标函数实验报告 —— Pearson 迁移与参数标定](../../../slm_pib_bench/pib_bench_report/EXPERIMENT_REPORT.md) | 262 | `8582401be319` |
| [SLM PIB 整形实验系统验收报告 (离线分析)](../../../slm_pib_bench/pib_bench_report/report.md) | 232 | `54ef01601c6e` |
| [整形目标函数灵敏度 (噪声地板) 实测](../../../slm_pib_heuristic_hw/measure_shape_sensitivity/sensitivity.md) | 24 | `8996e203897a` |
| [SLM 相位优化实验系统基准报告 (目标: 整形评分 (shape))](../../../slm_pib_heuristic_hw/slm_pib_heuristic_hw_report/report.md) | 240 | `aa7c913b175d` |
| 整形目标函数灵敏度 (噪声地板) 实测（`report/slm_pib_online/measure_shape_sensitivity/sensitivity.md`，gitignored 产物不可入库） | 21 | `313c96ef8ce9` |
| [整形目标函数对比报告](../../../slm_pib_online/shape_objective_comparison/objective_comparison.md) | 208 | `261dd1b6981a` |
| [SLM-PIB 在线验收报告 (Daheng CCD)](../../../slm_pib_online/slm_pib_online_report/report.md) | 259 | `e44fdfb14ad0` |
| Shape Objective Comparison Report（`report/slm_pib_online_hw/shape_objective_comparison/objective_comparison.md`，gitignored 产物不可入库） | 153 | `ebcc956ca61c` |
| [slm-pib 仿真运行报告 (SPGD 方形目标, 2f-Fourier 数字孪生)](../../../slm_pib_shape_50px/slm_pib_sim_report/report.md) | 34 | `27fc18f5e757` |
| [slm-pib 仿真运行报告 (SPGD 方形目标, 2f-Fourier 数字孪生)](../../../slm_pib_sim/slm_pib_sim_report/report.md) | 157 | `3ff5118d60c1` |
| [SLM 整形仿真运行报告 (2f-Fourier 数字孪生)](../../../slm_shaping_sim/slm_shaping_sim_report/report.md) | 58 | `28d95b7c3cd5` |
| [SLM-Zernike 整形优化器报告 (slm_zernike_shaping)](../../../slm_zernike_shaping/slm_zernike_shaping_report/report.md) | 119 | `0b5424c201a8` |
| [Strehl Benchmark Report (7 Heuristics + SPGD)](../../../strehl_benchmark/strehl_benchmark_report/report.md) | 70 | `3afef778beea` |
| [角谱法 (ASM) 与夫琅禾费 FFT 的分界 —— 实测记录](../../../zernike_coeff2amp/asm_vs_fraunhofer_report/asm_vs_fraunhofer.md) | 89 | `7c617ccef3ef` |
| [Zernike 系数 -> 远场强度 前向网络 —— 开发报告](../../../zernike_coeff2amp/zernike_coeff_report/report.md) | 277 | `9c429ec65206` |
| [Zernike 各模式/系数幅度下远场光斑形貌仿真报告](../../../zernike_farfield_sim/zernike_farfield_sim_report/report.md) | 161 | `e0a5f0249fde` |
| [physics vs U-Net on `slm_zernike_shaping`](../../../zernike_phase2amp/models_cv/unet_comparison.md) | 66 | `3e1853ab7dc7` |
| [Zernike 远场模型 —— 开发报告](../../../zernike_phase2amp/zernike_amp_report/report.md) | 703 | `b412ddfd771e` |
| [Zernike 物理预测模型:验证 R² 被"常数基线"吞掉了](../../../zernike_r2_baseline/pod_ridge/report.md) | 391 | `1c1094f75b81` |
