# beam-shaping 排障对照条目

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改；
> 每条为「症状 → 根因 → 处置 → 验证」四段，个案证据在 `../failure/{topic}.md`。
> **不作为现行结论依据**——现行结论以正式报告为准。
> 文档状态：历史冻结（条目若被后续报告推翻，重跑脚本即刷新）。

共 20 条。

## T-beam-shaping-01 1. 旧方案为什么失败

- **症状**：失败
- **支撑个案**：F-20261128-03, F-20261208-01, F-20261209-03, F-20261211-03, F-20261216-01, F-20261216-02, F-20261216-03, F-20261216-05 …
- **根因**：根因 | 实测依据；根因（仅诊断） | v4 证据 | v5 对应设计变更；根因（生产 bug，非 A/B/C）**：`add_round` 从 `_next_index=0` 取 `sample_NNNN.npz`，与 `seed_from_source` 复制的 14 个种子行同名 ⇒ round_01 覆盖 `reference_start`、round_02/03 覆盖 `ramp_*`；适配器载荷缓存按文件名键，先到者占位，于是 r02/r03 的「训练/验证行」实际是 ramp 载荷。r04 首次把 ramp 载荷带进验证集，`np.co
- **处置**：建议：默认“机上仍失败即按冻结协议结案停止”；仅当失败暴露了可检验的新根因且用户另行批准新预注册时才启动 v6。该建议待用户裁定，不改变 §7.4 的开放状态。
- **验证入口**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)、[next_experiment_plan_20261208.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261208.md)、[issue000_closed_loop_effect_verification_20261209.md](../../../beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md)

## T-beam-shaping-02 0. 开窗前离线自检（不打开设备、不取锁）

- **症状**：离线
- **支撑个案**：F-20261118-01, F-20261123-02, F-20261209-01, F-20261211-02, F-20261218-01, F-20261218-03, F-20261220-03, F-20261220-04 …
- **根因**：根因（可证伪核对）**：response_rank_20261118.py 的 7×7 差分 Gram 谱——实测参与比 2.52、PC1 占 0.583；模型(fit11) PC1 占 0.460；；根因：blaze2d 是整面连续 ramp（单位幅度），能量全进单一 1 级，DC 恰为数学零点
- **处置**：修复：取值改为 `leak_norm["axes"][axis][str(h)]["leak_norm"]`。不重采、不设备重跑；用修复后的离线后处理脚本从已保存均值帧重建新会话剖面，写出 `postprocess_record.json`（`n_frames_x=51`、`n_frames_y=243`、`saturated_px_total={"x":0,"y":0}`、`max_stored_u16={"x":44757,"y":34445}`）与 `pupil_kni
- **验证入口**：[20261118.md](../../../beam-shaping/logs/daily/20261118.md)、[20261121.md](../../../beam-shaping/logs/daily/20261121.md)、[20261123.md](../../../beam-shaping/logs/daily/20261123.md)

## T-beam-shaping-03 刀口 v4 低曝光重做（P2）产物诊断：运行中截取

- **症状**：诊断
- **支撑个案**：F-20261216-04, F-20261219-06, T-20261014-01, T-20261209-02, T-20261216-01, T-20261217-01, T-20261218-02, T-20261218-03 …
- **根因**：为何不直接做**：涉及「补齐/重算冻结相位盘」，属改动实验输入，必须先由用户裁定是否允许重算，以及重算后是否需要重新登记 SHA。
- **处置**：见来源报告
- **验证入口**：[bandlimited_collapse_analysis.md](../../../beam-shaping/logs/archive/bandlimited_collapse_analysis.md)、[closed_loop_literature_20261014.md](../../../beam-shaping/logs/daily/closed_loop_literature_20261014.md)、[jepa_sota_survey_20261217.md](../../../beam-shaping/logs/daily/jepa_sota_survey_20261217.md)

## T-beam-shaping-04 1 中止记录

- **症状**：中止
- **支撑个案**：F-20261217-08, F-20261218-10, F-20261218-11, F-20261219-02, F-20261219-07, F-20261219-08, F-20261220-06, F-20261223-02 …
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[issue000_analytic_init_evidence_20261225.md](../../../beam-shaping/logs/plans/issue000_analytic_init_evidence_20261225.md)、[issue000_dynamic_closed_loop_shaping_plan_20261223.md](../../../beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)、[issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md](../../../beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md)

## T-beam-shaping-05 provenance 陈旧串修复 + 提速「前后对比」报告（2026-11-16 收尾）

- **症状**：修复
- **支撑个案**：F-20261127-01, F-20261128-02, T-20261116-01, T-20261120-01, T-20261128-02, T-20261209-01
- **根因**：根因**：`refine_phase` 的 `device` 参数**没有调用方传**；`forward()` 用 `FrozenDefocusForward(..., device=self.device)`，`self.device=None` 时该类自行解析成 cuda，而 `refine_phase` 把 `init`/`target` 建在 CPU，第一步 `_pearson(cuda, cpu)` 就抛错 ⇒ 有 CUDA 的机器上，生产 GUI 的 `adapt
- **处置**：修复**（不改计算式）：`FrozenDefocusForward` 增加公开 `device` 属性；`refine_phase` 在 `device is None` 时取 `getattr(forward, "device", None)`，显式传参仍优先、无该属性的假 forward 仍走 CPU。回归测试 `test_refine_phase_follows_the_forward_device`（无 CUDA 自动 skip）。；修复一处判读缺陷：`pilot_multishape_acceptance_live_20261128.py::_judge_run` 不传 `--full-scale` 时用 `resolve_full_scale(raw, camera=None)` 按帧最大值猜，12-bit 帧装在 uint16 容器里被猜成 65535，`clipped_px` 于是恒为 0、饱和门禁形同虚设。改为优先用 manifest 里采集端写下的 `full_scale`（新增 `_row_
- **验证入口**：[20261116.md](../../../beam-shaping/logs/daily/20261116.md)、[20261120.md](../../../beam-shaping/logs/daily/20261120.md)、[20261127.md](../../../beam-shaping/logs/daily/20261127.md)

## T-beam-shaping-06 9.1 上周（11-16—11-22）：模型假设被连续证伪，速度瓶颈定位

- **症状**：定位
- **支撑个案**：T-20261126-01, T-20261211-01, T-20261211-02, T-20261211-03, T-20261212-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[energy_utilization_20261126.md](../../../beam-shaping/logs/daily/energy_utilization_20261126.md)、[issue266_closed_loop_dual_weight_design_20261212.md](../../../beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md)、[pupil_boundary_signal_redesign_20261211.md](../../../beam-shaping/logs/plans/pupil_boundary_signal_redesign_20261211.md)

## T-beam-shaping-07 9.2 本周（11-23—11-26）：口径落地、归因分层、迁移门分离

- **症状**：归因
- **支撑个案**：T-20261126-02, T-20261214-01, T-20261217-03, T-20261217-06, T-undated-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[bandlimited_collapse_analysis.md](../../../beam-shaping/logs/archive/bandlimited_collapse_analysis.md)、[energy_utilization_20261126.md](../../../beam-shaping/logs/daily/energy_utilization_20261126.md)、[target_phase_item4_writeup_20261214.md](../../../beam-shaping/logs/daily/target_phase_item4_writeup_20261214.md)

## T-beam-shaping-08 4. 扫描帧与参考帧量级差异的根因

- **症状**：根因
- **支撑个案**：F-20261212-01, F-20261218-07, T-20261216-02, T-20261216-03, T-20261218-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[shaping_route_model_report_20261212.md](../../../beam-shaping/logs/daily/shaping_route_model_report_20261212.md)、[merged_segments_capture_plate_restore_record_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_restore_record_20261218.md)、[pupil_centre_knife_v3_gate_diagnosis_20261216.md](../../../beam-shaping/logs/plans/pupil_centre_knife_v3_gate_diagnosis_20261216.md)

## T-beam-shaping-09 0.2 设备占用汇总（12-04 实际发生，逐条可追）

- **症状**：设备
- **支撑个案**：F-20261205-01, F-20261209-04, F-20261214-01, F-20261215-01, F-20261223-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[next_experiment_plan_20261205.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261205.md)、[issue000_closed_loop_effect_verification_20261209.md](../../../beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md)、[issue000_dynamic_closed_loop_shaping_plan_20261223.md](../../../beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)

## T-beam-shaping-10 1. Issue 状态更新（2026-12-08 处理）

- **症状**：处理
- **支撑个案**：T-20261208-01, T-20261214-02, T-20261215-01, T-20261224-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[20261224.md](../../../beam-shaping/logs/daily/20261224.md)、[next_experiment_plan_20261208.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261208.md)、[pupil_centre_knife_recheck_prereg_v2_20261214.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md)

## T-beam-shaping-11 6.0.2 ② 统一 `flat_centroid` 口径：差异真实，但**不是** G2 异常的成因

- **症状**：口径
- **支撑个案**：F-20261128-01, F-20261128-05, F-20261220-07
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)、[pupil_remeasure_g2_fail_forensics_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md)

## T-beam-shaping-12 6. plan-only 自检命令

- **症状**：命令
- **支撑个案**：F-20261128-06, F-20261209-02, F-20261218-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[movable_light_20261128.md](../../../beam-shaping/logs/daily/movable_light_20261128.md)、[issue000_closed_loop_effect_verification_20261209.md](../../../beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md)、[merged_segments_capture_plate_registration_correction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_registration_correction_20261218.md)

## T-beam-shaping-13 2.1 复现锚点的选取与登记（运行前修订）

- **症状**：复现
- **支撑个案**：F-20261217-02, F-20261218-05, F-20261221-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[jepa_budget_scaling_protocol_20261221.md](../../../beam-shaping/logs/daily/jepa_budget_scaling_protocol_20261221.md)、[issue270_yan2026_phase_retrieval_protocol_20261217.md](../../../beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md)、[merged_segments_capture_plate_reproduction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_reproduction_20261218.md)

## T-beam-shaping-14 6.0.3 ③ `slm_geometry_calib` 是否随 12-11 的 90° 旋转失效

- **症状**：失效
- **支撑个案**：F-20261014-01, F-20261212-02, F-20261220-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[closed_loop_literature_20261014.md](../../../beam-shaping/logs/daily/closed_loop_literature_20261014.md)、[issue266_closed_loop_dual_weight_design_20261212.md](../../../beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md)、[pupil_remeasure_g2_fail_forensics_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md)

## T-beam-shaping-15 G2 光瞳重测超差排查报告（2026-12-20 连续采集中止）

- **症状**：采集
- **支撑个案**：F-20261128-04, F-20261211-04, F-20261220-05
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)、[pupil_gate_capture_runbook_20261211.md](../../../beam-shaping/logs/plans/pupil_gate_capture_runbook_20261211.md)、[pupil_remeasure_g2_fail_forensics_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md)

## T-beam-shaping-16 3. 操作员步骤（必须逐条执行）

- **症状**：执行
- **支撑个案**：F-20261217-03, T-20261218-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[issue270_bench_evidence_note_20261218.md](../../../beam-shaping/logs/plans/issue270_bench_evidence_note_20261218.md)、[merged_segments_capture_runbook_20261217.md](../../../beam-shaping/logs/plans/merged_segments_capture_runbook_20261217.md)

## T-beam-shaping-17 5.2 调试顺序（遇到问题按此排查）

- **症状**：排查
- **支撑个案**：T-20261218-04, T-undated-04
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[自适应SPGD光束整形闭环_完整方案总结.md](../../../beam-shaping/logs/daily/自适应SPGD光束整形闭环_完整方案总结.md)、[merged_segments_capture_plate_registration_correction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_registration_correction_20261218.md)

## T-beam-shaping-18 4.2 核心机制

- **症状**：机制
- **支撑个案**：T-20261217-04, T-undated-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[自适应SPGD光束整形闭环_完整方案总结.md](../../../beam-shaping/logs/daily/自适应SPGD光束整形闭环_完整方案总结.md)、[forward_model_physics_audit_20261217.md](../../../beam-shaping/logs/plans/forward_model_physics_audit_20261217.md)

## T-beam-shaping-19 F0/S0 方窗重测脚本：真实 journal 兼容复核与两处小修（11-23 晚）

- **症状**：脚本
- **支撑个案**：F-20261123-01, F-20261218-09
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[20261123.md](../../../beam-shaping/logs/daily/20261123.md)、[merged_segments_capture_unattended_runbook_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_unattended_runbook_20261218.md)

## T-beam-shaping-20 2. 判据（冻结阈值，先判设计门再判验证门）

- **症状**：验证
- **支撑个案**：F-20261217-06, F-20261217-09
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[pupil_centre_knife_recheck_prereg_v4_20261217.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md)

