# shape_trials 排障对照条目

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改；
> 每条为「症状 → 根因 → 处置 → 验证」四段，个案证据在 `../failure/{topic}.md`。
> **不作为现行结论依据**——现行结论以正式报告为准。
> 文档状态：历史冻结（条目若被后续报告推翻，重跑脚本即刷新）。

共 47 条。

## T-shapetrials-01 Zernike 方向一致性与 residual lr 调整诊断

- **症状**：诊断
- **支撑个案**：F-20261202-01, F-20261211-01, F-20261215-06, F-undated-30, T-20261013-01, T-20261022-01, T-20261023-02, T-20261027-04 …
- **根因**：诊断脚本**：`scripts/slm/diagnose_zernike_direction_lr.py`；诊断使用 `scripts/slm/square_1000_model_diagnostic_20261030.py`（14 段：2 锚点 + 6 个 ± 探针 + 4 锚点 + 2 曝光对照），分析使用 `scripts/slm/analyze_square1000_model_diagnostic_20261030.py`（漂移线性插值、奇/偶分解、锚点仿射、曝光辐射拟合）。测量网格为 `322×310` 的 4 px 抽样（x 1300–2536、y 300–1584）；诊断口径（平移对齐后）全部通过，但主口径仅 0.33 通过——诊断口径不构成翻案，主口径仍以固定坐标为准。
- **处置**：见来源报告
- **验证入口**：[analysis_20261029.md](../../../shape_trials/blackbox_path/analysis_20261029.md)、[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)、[debug_weights_real_verification_20261121.md](../../../shape_trials/debug_weights_real_verification_20261121.md)

## T-shapetrials-02 4.1 两遍差与曲线拟合稳定性失败成因

- **症状**：失败
- **支撑个案**：F-20261013-01, F-20261016-04, F-20261021-01, F-20261022-01, F-20261022-02, F-20261023-09, F-20261026-01, F-20261029-06 …
- **根因**：诊断项 | 第一遍 | 第二遍 | 冻结容差或说明；根因（已复核）：bench 面板按 **384 控制网格**平铺生成（`pitch=5`，`rows=240`），但该测试的 checkpoint 走 `data/slm_models/22030108/latest/frozen_parameters.json`（**占位符目录**，未按真实序列号展开），其 `grid_size=240`。在 gs=240 网格下往返偏差 `cross_transfer_phase_rad.npy` = 7.5571（与报错 7.55715；根因是参数，不是几何。** 旧的口径只查 `period >= 4`，而 4 恰好在边界上被放行。
- **处置**：应归为当时光路状态的一次瞬态。代码按设计**拒绝**而非猜测，此行为保留。
- **验证入口**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)、[run7_bench_checklist_20261203.md](../../../shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md)、[dual_weight_loop_offline_20261214.md](../../../shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md)

## T-shapetrials-03 4. 离线验证结果

- **症状**：离线
- **支撑个案**：F-20261126-01, F-20261127-01, F-20261128-03, F-20261203-07, F-20261208-01, F-20261210-10, F-20261212-02, F-20261215-10 …
- **根因**：问题**：S1e 修复 `non_contiguous_memmove_transpose` 后，确定性层已闭环（轴型从 `col-type` ~94 px 恢复为 `row-type` ~58 px，送屏字节由 F 序 `b98be9a6…` 变为 C 序 `7276d9da…`），但 D1 仍为 `inconclusive`，残留约 **1.6 px** 随机抖动未归因，S1 维持 `BLOCKED`。
- **处置**：见来源报告
- **验证入口**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)、[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)、[README.md](../../../shape_trials/dual_weight_offline_20261216/README.md)

## T-shapetrials-04 4. E1 增长与零级转移的归因

- **症状**：归因
- **支撑个案**：T-20261022-02, T-20261023-03, T-20261023-04, T-20261028-01, T-20261031-01, T-20261112-02, T-20261123-01, T-20261123-02 …
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[summary.md](../../../shape_trials/closed_loop_gain_attribution_20261208/summary.md)、[direction_adaptive_abba_20261201.md](../../../shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md)、[direction_diagnosis_20261112.md](../../../shape_trials/direction_diagnosis_20261112/direction_diagnosis_20261112.md)

## T-shapetrials-05 2.2 修复矩阵（主检查点，整窗 vs 外围）

- **症状**：修复
- **支撑个案**：F-20261028-08, F-20261029-04, T-20261016-03, T-20261019-02, T-20261027-05, T-20261028-04, T-20261028-05, T-20261028-06 …
- **根因**：导致低计数全帧触发零级光斑不可检测。初始化现改为调用共享；根因（实测，逐步核对各阶段落盘的 `camera_xy`）**：各阶段配方**本来就按设计**用不同采样步长——第 1–3 段（`transport_cv`／`mono12_cv`／`mono12_continue`）在 4 CCD 像素步长上采 **451×451**，第 4 段（`mono12_dense`）在自己的 2 像素更细步长上采 **901×901**；四段的采样窗完全一致（跨度 1800、原点 (400.0, 98.0)）。而 `replay_phases` 
- **处置**：修复后阶段的墙钟地板**随之转为**曝光阶梯落盘（`exposure_read_*.npy` + `exposure.npz`）与 `capture_*.npz`**（见 §7）——这成为下一个最高杠杆。；修复**（`src/ao_shaping/tools/slm/transfer/replay_phases.py`）：
- **验证入口**：[analysis_20261029.md](../../../shape_trials/blackbox_path/analysis_20261029.md)、[README.md](../../../shape_trials/dual_weight_offline_20261216/README.md)、[shaping_experience_20261103.md](../../../shape_trials/experience_review/shaping_experience_20261103.md)

## T-shapetrials-06 4. 基线复现 FAILED

- **症状**：failed
- **支撑个案**：F-20261020-01, F-20261020-02, F-20261020-03, F-20261020-04, F-20261020-05, F-20261020-06, F-20261021-02, F-20261021-03 …
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[hw_defocus_zernike_20261020.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md)、[hw_defocus_zernike_20261021.md](../../../shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md)、[loss_compare_20261107.md](../../../shape_trials/loss_compare_20261107/loss_compare_20261107.md)

## T-shapetrials-07 4.5 复测（2026-11-30 01:01 UTC）与根因订正：下发几何

- **症状**：根因
- **支撑个案**：T-20261016-02, T-20261016-04, T-20261028-03, T-20261117-04, T-20261118-01, T-20261126-02, T-20261126-03, T-20261128-03 …
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)、[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)、[run7_bench_checklist_20261203.md](../../../shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md)

## T-shapetrials-08 摘要

- **症状**：摘要
- **支撑个案**：F-20261103-04, F-20261127-06, F-20261128-01, F-20261203-06, F-20261208-03, F-20261208-09, F-20261210-11, F-20261216-01 …
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)、[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)、[daheng_probe_p0p4_20261208.md](../../../shape_trials/daheng_probe_p0p4_20261208/daheng_probe_p0p4_20261208.md)

## T-shapetrials-09 4.2 实验采集（2026-11-28 10:12:01–10:12:28 UTC，SLM #1 + 大恒 cam 0）

- **症状**：采集
- **支撑个案**：F-20261023-08, F-20261120-01, F-20261128-04, F-20261211-08, F-20261211-13, F-20261212-01, F-20261215-08, F-20261215-09 …
- **根因**：根因是参数，不是几何。** 旧的口径只查 `period >= 4`，而 4 恰好在边界上被放行。
- **处置**：见来源报告
- **验证入口**：[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)、[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)、[README.md](../../../shape_trials/dynamic_closed_loop_stage1_20261223/README.md)

## T-shapetrials-10 2. 曝光实验定位到的具体误差

- **症状**：定位
- **支撑个案**：T-20261016-01, T-20261019-01, T-20261021-01, T-20261023-01, T-20261027-03, T-20261030-02, T-20261109-01, T-20261209-03 …
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[aperture_closed_shaping_20261109.md](../../../shape_trials/aperture_closed_20261109/aperture_closed_shaping_20261109.md)、[README.md](../../../shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md)、[experiment_summary_20261016.md](../../../shape_trials/experiment_summary_20261016.md)

## T-shapetrials-11 第 5 项独立验证：第 1 轮（`fit_full_1`）未通过

- **症状**：验证
- **支撑个案**：F-20261127-04, F-20261127-05, F-20261128-02, F-20261204-06, F-20261214-04, F-20261220-01, F-20261222-02, F-20261222-03 …
- **根因**：根因诊断：拟合前 checkpoint 的 `sigma_ccd_px = 0.0`（冻结为「无模糊」），重拟合也未学习 PSF → 模型零相位 PSF FWHM 约 5 采样点、实测约 8 采样点，模型光斑偏窄偏高；同窗平均能量比仅 1.14 / 1.03，说明是 **PSF 宽度未拟合**，不是整体增益爆炸。脚本额外自检：对 12 个参与拟合相位，其预测与 `fit_full_1/iteration_0078.npz` 逐点最大绝对差 = 0.0，证明验证口径与拟合产物完
- **处置**：见来源报告
- **验证入口**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)、[README.md](../../../shape_trials/gs_family_frozen_audit_20261222/README.md)、[README.md](../../../shape_trials/newton_raphson_offline_audit_20261222/README.md)

## T-shapetrials-12 完整命令、退出码与关键输出

- **症状**：命令
- **支撑个案**：F-20261120-03, F-20261120-04, F-20261210-03, F-20261211-03, F-20261215-02, F-20261215-11, F-20261220-04, T-20261203-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[run7_bench_checklist_20261203.md](../../../shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md)、[README.md](../../../shape_trials/dual_weight_frozen_verify_20261217/README.md)、[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)

## T-shapetrials-13 2. 证据

- **症状**：证据
- **支撑个案**：F-20261208-04, F-20261208-10, F-20261210-02, F-20261211-09, F-20261211-12, F-20261214-01, F-undated-31, T-20261228-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)、[daheng_trigger_causality_20261208.md](../../../shape_trials/daheng_trigger_causality_20261208/daheng_trigger_causality_20261208.md)、[dual_weight_loop_offline_20261214.md](../../../shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md)

## T-shapetrials-14 2.8 径向分区 2D 相关 + 配准平移搜索（最终判定）

- **症状**：判定
- **支撑个案**：F-20261023-01, F-20261023-02, F-20261023-07, F-20261210-08, F-20261220-03, T-20261208-04
- **根因**：机制结论：成立。
- **处置**：见来源报告
- **验证入口**：[daheng_trigger_causality_20261208.md](../../../shape_trials/daheng_trigger_causality_20261208/daheng_trigger_causality_20261208.md)、[defocus_differentiable_20261023.md](../../../shape_trials/defocus_differentiable/defocus_differentiable_20261023.md)、[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)

## T-shapetrials-15 3. 候选原因分级

- **症状**：原因
- **支撑个案**：T-20261030-01, T-20261209-05, T-20261209-07, T-undated-09, T-undated-17, T-undated-35
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[gs_refine_zernike_hardware_plan.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md)、[square_1000_diff_abba_20261030.md](../../../shape_trials/multishape_scale/square_1000_diff_abba_20261030.md)、[README.md](../../../shape_trials/offaxis_principle_size_20261224/README.md)

## T-shapetrials-16 最近实测：工具曝光搜索次数不足，待扩大搜索后重采

- **症状**：曝光
- **支撑个案**：F-20261022-05, F-20261127-08, F-20261211-14, F-20261221-01, F-undated-36, F-undated-38
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[physical_forward_sampling_20261022_r2.md](../../../shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md)、[README.md](../../../shape_trials/pupil_pair_20261221/README.md)、[README.md](../../../shape_trials/target_phase_tool_20261211/README.md)

## T-shapetrials-17 8. 证据边界与不可用运行

- **症状**：边界
- **支撑个案**：F-20261118-08, F-20261202-04, F-20261218-04, F-20261228-02, F-undated-34, F-undated-40
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/offaxis_snr_diagnosis_20261228/README.md)、[target_shape_ccd_acceptance_plan_20261118.md](../../../shape_trials/physical_refine/target_shape_ccd_acceptance_plan_20261118.md)、[pupil_extent_20261202.md](../../../shape_trials/pupil_extent_20261202/pupil_extent_20261202.md)

## T-shapetrials-18 5.3 2026-10-29 前置门禁与光功率基线

- **症状**：门禁
- **支撑个案**：F-20261028-02, F-20261029-03, F-20261204-02, F-20261204-03, F-20261204-10, F-20261214-05
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：建议曝光 | 20 ms，峰值 157 counts（落在 100–200 目标带）
- **验证入口**：[live_20261029_device_session.md](../../../shape_trials/multishape_scale/live_20261029_device_session.md)、[multishape_scale_live_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_live_20261028.md)、[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)

## T-shapetrials-19 5. 中止时的进度与数据质量

- **症状**：中止
- **支撑个案**：F-20261202-02, F-20261211-02, F-20261218-02, F-undated-26, F-undated-29
- **根因**：根因直接证据：首帧半平面斜坡相位在`0.068 ms`下出现饱和，`S2B1._grab_with_retake`按饱和重取逻辑降低曝光至`0.032 ms`；wrapper的`grab_sat_zero_frame`检测到`used_exp != exp_ms`（`0.068 -> 0.032 ms`）后抛出错误，在读帧保存前中止，符合“retake改曝光即中止、不写饱和帧/漂移帧”的冻结要求。
- **处置**：见来源报告
- **验证入口**：[pupil_gate_capture_prereg_20261211.md](../../../shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md)、[e2_e3_device_prereg_20261202.md](../../../shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md)、[README.md](../../../shape_trials/pupil_knife_v3_capture_20261216/README.md)

## T-shapetrials-20 3. G2：控制网格收敛（按字面判据不通过）

- **症状**：判据
- **支撑个案**：F-20261016-02, F-20261023-03, F-20261023-04, F-20261029-02, F-20261218-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[live_20261029.md](../../../shape_trials/blackbox_path/live_20261029.md)、[hw_gs_square_scans_20261023.md](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md)、[model_in_loop_uniformity_live_20261016.md](../../../shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md)

## T-shapetrials-21 3. 设备占用优化（求解外移）

- **症状**：设备
- **支撑个案**：F-20261103-03, F-20261127-07, F-20261203-08, F-20261210-12, F-20261222-13
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[retest_20261203.md](../../../shape_trials/pupil_b_shortloop_20261203/retest_20261203.md)、[shaping_issues_review_20261103.md](../../../shape_trials/shaping_issues_review/shaping_issues_review_20261103.md)、[target_phase_direction_v2_20261210.md](../../../shape_trials/target_phase_direction_v2_20261210/target_phase_direction_v2_20261210.md)

## T-shapetrials-22 6. 退化行（relative L2 变差，共 52）

- **症状**：退化
- **支撑个案**：F-20261029-01, F-20261118-05, F-20261118-06, F-20261118-07
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[analysis_20261029.md](../../../shape_trials/blackbox_path/analysis_20261029.md)、[fit_compare_m3_20261118.md](../../../shape_trials/physical_refine/fit_compare_m3_20261118.md)、[fit_compare_m3_z11_vs_z21_20261118.md](../../../shape_trials/physical_refine/fit_compare_m3_z11_vs_z21_20261118.md)

## T-shapetrials-23 4. 冻结阈值复核

- **症状**：冻结
- **支撑个案**：F-20261215-01, F-20261222-14, F-undated-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/dual_weight_frozen_verify_20261217/README.md)、[README.md](../../../shape_trials/fouriergsnet_offline_audit_20261222/README.md)、[target_phase_nuisance_calibration_20261222.md](../../../shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md)

## T-shapetrials-24 实验：机制复现了，但暴露了能量问题

- **症状**：复现
- **支撑个案**：F-20261209-06, F-undated-14, T-20261016-05
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/jepa_budget_scaling_20261221/README.md)、[uncertainty_probe_hw_20261016.md](../../../shape_trials/model_in_loop/uncertainty_probe_hw_20261016.md)、[transfer_phase_b_candidates_20261209.md](../../../shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.md)

## T-shapetrials-25 定向核验

- **症状**：定向
- **支撑个案**：F-20261211-10, F-20261222-09, F-20261222-12
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[pinn_onsite_remediation_20261222.md](../../../shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md)、[target_phase_nuisance_calibration_20261222.md](../../../shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md)、[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)

## T-shapetrials-26 2. 形状语义与代码落点

- **症状**：形状
- **支撑个案**：F-20261201-01, F-20261210-01, F-20261210-07
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[airy_shape_20261201.md](../../../shape_trials/airy_scale_20261201/airy_shape_20261201.md)、[forward_baseline_20261210.md](../../../shape_trials/forward_baseline_20261210/forward_baseline_20261210.md)、[forward_model_gap_rootcause_20261210.md](../../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md)

## T-shapetrials-27 通过 / 拒绝标准（事前）

- **症状**：拒绝
- **支撑个案**：F-20261028-04, F-20261102-01, F-20261203-04
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[multishape_scale_planning_20261028.md](../../../shape_trials/multishape_scale/multishape_scale_planning_20261028.md)、[physical_refine_plan_20261102.md](../../../shape_trials/physical_refine/physical_refine_plan_20261102.md)、[planning_20261203.md](../../../shape_trials/pupil_b_calibration_20261203/planning_20261203.md)

## T-shapetrials-28 2.2 裁定表（每项独立裁定，拒绝也给数字）

- **症状**：独立
- **支撑个案**：F-20261027-02, F-20261209-05, F-20261214-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[dual_weight_loop_offline_20261214.md](../../../shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md)、[live_20261027.md](../../../shape_trials/no_gs_ccd_moved/live_20261027.md)、[transfer_phase_b_candidates_20261209.md](../../../shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.md)

## T-shapetrials-29 3.1 baseline_a 的记录

- **症状**：的记
- **支撑个案**：F-20261021-15, F-20261021-16, F-20261021-17
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[model_in_loop_hw_ab_20261021.md](../../../shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md)

## T-shapetrials-30 6.2 Fixed optical parameters (do not change during optimization)

- **症状**：fixed
- **支撑个案**：T-20261027-01, T-20261027-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[experiment_plan_20261027.md](../../../shape_trials/dual_optimization/experiment_plan_20261027.md)

## T-shapetrials-31 7. 结论与任务项

- **症状**：任务
- **支撑个案**：F-20261209-04, F-20261211-19
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[target_phase_bench_capture_20261209.md](../../../shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md)、[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)

## T-shapetrials-32 旧新口径复算与独立验证

- **症状**：口径
- **支撑个案**：F-20261211-11, F-20261215-07
- **根因**：诊断脚本退出码 0；单测 40 passed；ruff 全过。；诊断输出：`data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215/knife_r1_diagnosis.json`。
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/pupil_knife_r1_diagnosis_20261215/README.md)、[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)

## T-shapetrials-33 4.3 重启后只读 dump（`20261204T142000Z`，唤醒前基线）

- **症状**：只读
- **支撑个案**：F-20261204-04, F-20261208-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[daheng_probe_p0p4_20261208.md](../../../shape_trials/daheng_probe_p0p4_20261208/daheng_probe_p0p4_20261208.md)、[panel_gate_false_negative_20261204.md](../../../shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md)

## T-shapetrials-34 3. 回灌结果

- **症状**：回灌
- **支撑个案**：F-20261215-03, F-20261215-04
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/dual_weight_offline_20261215/README.md)、[README.md](../../../shape_trials/dual_weight_offline_20261216/README.md)

## T-shapetrials-35 合并上游的副作用（已处理）

- **症状**：处理
- **支撑个案**：T-20261125-01, T-undated-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[gs_refine_zernike_hardware_plan.issue.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.issue.md)、[gui_closed_loop_energy_efficiency_20261125.md](../../../shape_trials/gui_closed_loop_energy_efficiency_20261125.md)

## T-shapetrials-36 复核记录

- **症状**：复核
- **支撑个案**：F-20261211-05, F-20261221-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/pupil_pair_20261221/README.md)、[commands.md](../../../shape_trials/target_phase_offzero_20261211/commands.md)

## T-shapetrials-37 11.4 Zernike 17 / 18 / 19：基线与复测并排

- **症状**：复测
- **支撑个案**：F-20261023-05, F-20261023-06
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[hw_gs_square_scans_20261023.md](../../../shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md)

## T-shapetrials-38 调制预检门限裁定：S1b 0.808 记为旋转前基准、已失效（2026-12-14）

- **症状**：失效
- **支撑个案**：F-20261010-01, F-20261214-06
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[online_20261010.md](../../../shape_trials/gs_refine/online_20261010.md)、[precheck_ratio_ruling_20261214.md](../../../shape_trials/window3_clip_review_20261214/precheck_ratio_ruling_20261214.md)

## T-shapetrials-39 7.1 实验执行清单（已执行）

- **症状**：执行
- **支撑个案**：F-20261128-06, F-20261208-07
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)、[daheng_first_frame_timeout_20261208T1117Z.md](../../../shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md)

## T-shapetrials-40 7.3 中断安全：脚本必须中途落盘（本轮已改，下一轮沿用）

- **症状**：本轮
- **支撑个案**：F-20261027-03, F-20261029-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[next_round_20261029.md](../../../shape_trials/multishape_scale/next_round_20261029.md)、[transfer_square1200_20261027.md](../../../shape_trials/transfer_square1200/transfer_square1200_20261027.md)

## T-shapetrials-41 0.2 实验条件与环境

- **症状**：条件
- **支撑个案**：F-20261022-04, F-undated-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)、[physical_forward_sampling_20261022_r2.md](../../../shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md)

## T-shapetrials-42 4. 下一轮单模型入口子命令实跑

- **症状**：模型
- **支撑个案**：F-20261222-01, F-undated-06
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/fouriergsnet_offline_audit_20261222/README.md)、[README.md](../../../shape_trials/gs_family_frozen_audit_20261222/README.md)

## T-shapetrials-43 4.6.1 第三次实验：`session_20261201_045625`

- **症状**：次实
- **支撑个案**：F-20261128-05, F-undated-11
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[continuous_shaping_report_20261128.md](../../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md)、[gs_refine_zernike_hardware_plan.md](../../../shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md)

## T-shapetrials-44 状态与原始帧

- **症状**：状态
- **支撑个案**：F-20261120-02, F-undated-32
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[README.md](../../../shape_trials/shaping_conclusion_20261225/README.md)、[speed_decouple_capture_20261120.md](../../../shape_trials/speed_decouple_capture_20261120.md)

## T-shapetrials-45 附录 A 分析脚本接口

- **症状**：脚本
- **支撑个案**：F-20261210-13, F-20261225-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[PROTOCOL.md](../../../shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md)、[README.md](../../../shape_trials/target_phase_predicted_figures_20261211/README.md)

## T-shapetrials-46 3.4 ④ settle 超时 — 有数据支撑（中），量化后不足以解释主失配

- **症状**：超时
- **支撑个案**：F-20261204-08, F-20261209-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[attribution_20261204.md](../../../shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md)、[ee_mismatch_attribution_20261209.md](../../../shape_trials/pupil_b_shortloop_20261203/ee_mismatch_attribution_20261209.md)

## T-shapetrials-47 扩展为 16 次搜索后的重采

- **症状**：重采
- **支撑个案**：F-20261211-17, F-undated-37
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：修复验证（退出码均 0）：
- **验证入口**：[README.md](../../../shape_trials/target_phase_tool_20261211/README.md)、[commands.md](../../../shape_trials/target_phase_tool_20261211/commands.md)

