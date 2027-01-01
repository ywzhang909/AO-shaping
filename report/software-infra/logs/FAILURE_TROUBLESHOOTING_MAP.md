# 失败与排障对照总表

> 由 `python scripts/report/extract_failure_notes.py --write` 生成。
> 用途：新实验开工前先按症状扫一遍本表，避免重复踩同一坑；
> 台账条目是过程记录，**现行结论一律以「正式报告」列为准**。

## 一、主题概览

| 主题 | 个案 | 排障条目 | 个案台账 | 排障条目表 |
|---|---|---|---|---|
| `(report 根)` | 10 | 2 | [failure/(report 根).md](failure/(report 根).md) | [troubleshooting/(report 根).md](troubleshooting/(report 根).md) |
| `adaptive-optics` | 7 | 1 | [failure/adaptive-optics.md](failure/adaptive-optics.md) | [troubleshooting/adaptive-optics.md](troubleshooting/adaptive-optics.md) |
| `beam-shaping` | 126 | 20 | [failure/beam-shaping.md](failure/beam-shaping.md) | [troubleshooting/beam-shaping.md](troubleshooting/beam-shaping.md) |
| `benchmarks` | 1 | 0 | [failure/benchmarks.md](failure/benchmarks.md) | [troubleshooting/benchmarks.md](troubleshooting/benchmarks.md) |
| `dev_history` | 25 | 5 | [failure/dev_history.md](failure/dev_history.md) | [troubleshooting/dev_history.md](troubleshooting/dev_history.md) |
| `device-calibration` | 78 | 11 | [failure/device-calibration.md](failure/device-calibration.md) | [troubleshooting/device-calibration.md](troubleshooting/device-calibration.md) |
| `diff_beam` | 4 | 0 | [failure/diff_beam.md](failure/diff_beam.md) | [troubleshooting/diff_beam.md](troubleshooting/diff_beam.md) |
| `fouriergsnet_pipeline` | 13 | 2 | [failure/fouriergsnet_pipeline.md](failure/fouriergsnet_pipeline.md) | [troubleshooting/fouriergsnet_pipeline.md](troubleshooting/fouriergsnet_pipeline.md) |
| `hardware_checks` | 22 | 5 | [failure/hardware_checks.md](failure/hardware_checks.md) | [troubleshooting/hardware_checks.md](troubleshooting/hardware_checks.md) |
| `hwdataset_corpus` | 1 | 0 | [failure/hwdataset_corpus.md](failure/hwdataset_corpus.md) | [troubleshooting/hwdataset_corpus.md](troubleshooting/hwdataset_corpus.md) |
| `inverse_shaping_unet` | 2 | 0 | [failure/inverse_shaping_unet.md](failure/inverse_shaping_unet.md) | [troubleshooting/inverse_shaping_unet.md](troubleshooting/inverse_shaping_unet.md) |
| `loss_defects` | 8 | 1 | [failure/loss_defects.md](failure/loss_defects.md) | [troubleshooting/loss_defects.md](troubleshooting/loss_defects.md) |
| `models_analysis` | 2 | 1 | [failure/models_analysis.md](failure/models_analysis.md) | [troubleshooting/models_analysis.md](troubleshooting/models_analysis.md) |
| `papers` | 11 | 3 | [failure/papers.md](failure/papers.md) | [troubleshooting/papers.md](troubleshooting/papers.md) |
| `pib_loss_terms` | 1 | 0 | [failure/pib_loss_terms.md](failure/pib_loss_terms.md) | [troubleshooting/pib_loss_terms.md](troubleshooting/pib_loss_terms.md) |
| `shape_trials` | 441 | 47 | [failure/shape_trials.md](failure/shape_trials.md) | [troubleshooting/shape_trials.md](troubleshooting/shape_trials.md) |
| `sim2f_bench` | 12 | 1 | [failure/sim2f_bench.md](failure/sim2f_bench.md) | [troubleshooting/sim2f_bench.md](troubleshooting/sim2f_bench.md) |
| `sim2f_shaping` | 4 | 1 | [failure/sim2f_shaping.md](failure/sim2f_shaping.md) | [troubleshooting/sim2f_shaping.md](troubleshooting/sim2f_shaping.md) |
| `simulation` | 1 | 0 | [failure/simulation.md](failure/simulation.md) | [troubleshooting/simulation.md](troubleshooting/simulation.md) |
| `slm` | 40 | 6 | [failure/slm.md](failure/slm.md) | [troubleshooting/slm.md](troubleshooting/slm.md) |
| `slm_pib_bench` | 5 | 1 | [failure/slm_pib_bench.md](failure/slm_pib_bench.md) | [troubleshooting/slm_pib_bench.md](troubleshooting/slm_pib_bench.md) |
| `slm_pib_online` | 1 | 0 | [failure/slm_pib_online.md](failure/slm_pib_online.md) | [troubleshooting/slm_pib_online.md](troubleshooting/slm_pib_online.md) |
| `zernike_coeff2amp` | 2 | 0 | [failure/zernike_coeff2amp.md](failure/zernike_coeff2amp.md) | [troubleshooting/zernike_coeff2amp.md](troubleshooting/zernike_coeff2amp.md) |
| `zernike_farfield_sim` | 1 | 0 | [failure/zernike_farfield_sim.md](failure/zernike_farfield_sim.md) | [troubleshooting/zernike_farfield_sim.md](troubleshooting/zernike_farfield_sim.md) |
| `zernike_phase2amp` | 2 | 0 | [failure/zernike_phase2amp.md](failure/zernike_phase2amp.md) | [troubleshooting/zernike_phase2amp.md](troubleshooting/zernike_phase2amp.md) |
| `zernike_r2_baseline` | 2 | 0 | [failure/zernike_r2_baseline.md](failure/zernike_r2_baseline.md) | [troubleshooting/zernike_r2_baseline.md](troubleshooting/zernike_r2_baseline.md) |

## 二、高频症状 TOP 20（按证据密度）

| 个案 | 日期 | 症状 | 关联排障条目 | 正式报告 | 启动脚本 |
|---|---|---|---|---|---|
| F-undated-07 | — | 1. 在焦判定 (测量前的门禁) | T-slm-02 | [报告](../../slm/differentiable_opt/differentiable_opt_report.md) | `scripts/slm/hw_differentiable_phase_opt.py` |
| F-20261128-06 | 2026-11-28 | 7.1 实验执行清单（已执行） | T-shapetrials-39, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-09, T-shapetrials-11 | [报告](../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md) | `scripts/slm/continuous_shaping_run_20261128.py` |
| F-20261118-06 | 2026-11-18 | 6. 退化行（relative L2 变差，共 52） | T-shapetrials-22 | [报告](../../shape_trials/physical_refine/fit_compare_m3_z11_vs_z21_20261118.md) | `scripts/slm/compare_transfer_fit_runs.py` |
| F-20261128-04 | 2026-11-28 | 4.2 实验采集（2026-11-28 10:12:01–10:12:2 | T-shapetrials-09, T-shapetrials-03, T-shapetrials-07, T-shapetrials-08, T-shapetrials-11, T-shapetrials-39 | [报告](../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md) | `scripts/slm/continuous_shaping_run_20261128.py` |
| T-20261214-02 | 2026-12-14 | 4. E1 增长与零级转移的归因 | T-shapetrials-04 | [报告](../../shape_trials/window3_clip_review_20261214/window3_clip_review_20261214.md) | `scripts/offline/window3_clip_review_20261214.py` |
| T-20261128-03 | 2026-11-28 | 4.5 复测（2026-11-30 01:01 UTC）与根因订正：下发 | T-shapetrials-07, T-shapetrials-03, T-shapetrials-08, T-shapetrials-09, T-shapetrials-11, T-shapetrials-39 | [报告](../../shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md) | `scripts/slm/continuous_shaping_run_20261128.py` |
| F-20261203-05 | 2026-12-03 | D. ROI / 曝光 / 自动曝光 / 位深 / 增益（cam_id= | T-hardwarechecks-04, T-hardwarechecks-02, T-hardwarechecks-05 | [报告](../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md) | `tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py` |
| T-20261127-05 | 2026-11-27 | S1f 随机抖动归因判读 (issue247-s1f-jitter-at | T-shapetrials-04 | [报告](../../shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_judgment_tables.md) | `scripts/slm/s1f_jitter_attribution_judge_20261127.py` |
| F-20261222-11 | 2026-12-22 | 4. 离线验证结果 | T-shapetrials-03, T-shapetrials-01, T-shapetrials-05, T-shapetrials-21, T-shapetrials-23, T-shapetrials-25 | [报告](../../shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md) | `scripts/slm/target_phase_citl_next_round_20261222.py` |
| T-20261123-02 | 2026-11-23 | 4. 归因门 G1–G4 逐门实测 | T-shapetrials-04 | [报告](../../shape_trials/issue247_waveform_attribution_20261123/issue247_waveform_attribution_20261123.md) | `scripts/slm/issue247_geometry_capture_20261120.py` |
| F-20261120-01 | 2026-11-20 | 采集结果 | T-shapetrials-09, T-shapetrials-12, T-shapetrials-44 | [报告](../../shape_trials/speed_decouple_capture_20261120.md) | `scripts/slm/dynamic_shaping_capture_20261120.py` |
| F-undated-01 | — | 3. 三个靠测量发现的陷阱 | 待归纳 | [报告](../../zernike_phase2amp/zernike_amp_report/report.md) | `scripts/ml/generate_zernike_amp_report.py` |
| F-20261203-04 | 2026-12-03 | B. 单相机（cam_id=1，相机 B） | T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05 | [报告](../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md) | `tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py` |
| F-20261203-02 | 2026-12-03 | 2. 各项检查（A–G） | T-hardwarechecks-02, T-hardwarechecks-04, T-hardwarechecks-05 | [报告](../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md) | `tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py` |
| F-20261210-02 | 2026-12-10 | 2. 证据 | T-shapetrials-13, T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-14, T-shapetrials-26 | [报告](../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md) | `scripts/slm/offline_annulus_registration_20261210.py` |
| T-20261210-03 | 2026-12-10 | 2.2 修复矩阵（主检查点，整窗 vs 外围） | T-shapetrials-05, T-shapetrials-07, T-shapetrials-12, T-shapetrials-13, T-shapetrials-14, T-shapetrials-26 | [报告](../../shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md) | `scripts/slm/offline_annulus_registration_20261210.py` |
| T-undated-19 | — | 不保真点与修复提案（按判定影响排序） | T-shapetrials-05, T-shapetrials-11 | [报告](../../shape_trials/physical_fidelity_audit_20261214/README.md) | `scripts/slm/physical_fidelity_20261214/audit.py` |
| F-20261218-03 | 2026-12-18 | 3. G2：控制网格收敛（按字面判据不通过） | T-shapetrials-20, T-shapetrials-01, T-shapetrials-17 | [报告](../../shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md) | `scripts/slm/sampling_convergence_audit_20261218.py` |
| F-undated-33 | — | 4.1 两遍差与曲线拟合稳定性失败成因 | T-shapetrials-02, T-shapetrials-01, T-shapetrials-12 | [报告](../../shape_trials/target_phase_existing_analysis_20261215/README.md) | `scripts/slm/target_phase_existing_analysis_20261215.py` |
| F-20261221-04 | 2026-12-21 | 4. b 项：两档窗口对照 | 待归纳 | [报告](../../beam-shaping/logs/plans/pupil_d2_verdict_20261221.md) | `scripts/slm/persist_live_geometry.py` |

## 三、排障条目索引

| 条目 | 主题 | 症状签名 | 支撑个案数 | 来源报告 |
|---|---|---|---|---|
| T-shapetrials-01 | `shape_trials` | 诊断 | 55 | `analysis_20261029.md`、`PROTOCOL.md` |
| T-shapetrials-02 | `shape_trials` | 失败 | 30 | `daheng_first_frame_timeout_20261208T1117Z.md`、`run7_bench_checklist_20261203.md` |
| T-shapetrials-03 | `shape_trials` | 离线 | 29 | `continuous_shaping_report_20261128.md`、`daheng_first_frame_timeout_20261208T1117Z.md` |
| T-shapetrials-04 | `shape_trials` | 归因 | 27 | `summary.md`、`direction_adaptive_abba_20261201.md` |
| T-shapetrials-05 | `shape_trials` | 修复 | 23 | `analysis_20261029.md`、`README.md` |
| T-shapetrials-06 | `shape_trials` | failed | 20 | `hw_defocus_zernike_20261020.md`、`hw_defocus_zernike_20261021.md` |
| T-shapetrials-07 | `shape_trials` | 根因 | 17 | `continuous_shaping_report_20261128.md`、`daheng_first_frame_timeout_20261208T1117Z.md` |
| T-beam-shaping-01 | `beam-shaping` | 失败 | 15 | `20261128.md`、`next_experiment_plan_20261208.md` |
| T-beam-shaping-02 | `beam-shaping` | 离线 | 13 | `20261118.md`、`20261121.md` |
| T-beam-shaping-03 | `beam-shaping` | 诊断 | 13 | `bandlimited_collapse_analysis.md`、`closed_loop_literature_20261014.md` |
| T-device-calibrati-01 | `device-calibration` | 离线 | 13 | `hw_window_20261119_execution_checklist.md`、`hw_window_20261128_panel_state_dump_prereg.md` |
| T-shapetrials-08 | `shape_trials` | 摘要 | 13 | `continuous_shaping_report_20261128.md`、`daheng_first_frame_timeout_20261208T1117Z.md` |
| T-shapetrials-09 | `shape_trials` | 采集 | 13 | `PROTOCOL.md`、`continuous_shaping_report_20261128.md` |
| T-device-calibrati-02 | `device-calibration` | 归因 | 12 | `hw_window_20261119_preregistration.md`、`hw_window_20261123_attribution_prereg.md` |
| T-shapetrials-10 | `shape_trials` | 定位 | 12 | `aperture_closed_shaping_20261109.md`、`README.md` |
| T-slm-01 | `slm` | 修复 | 12 | `bench_calibration_20261001.md`、`daily_2026-09-08.md` |
| T-shapetrials-11 | `shape_trials` | 验证 | 11 | `continuous_shaping_report_20261128.md`、`README.md` |
| T-beam-shaping-04 | `beam-shaping` | 中止 | 9 | `issue000_analytic_init_evidence_20261225.md`、`issue000_dynamic_closed_loop_shaping_plan_20261223.md` |
| T-(report 根)-01 | `(report 根)` | report | 8 | `data_reference_inventory.md` |
| T-shapetrials-12 | `shape_trials` | 命令 | 8 | `run7_bench_checklist_20261203.md`、`README.md` |
| T-shapetrials-13 | `shape_trials` | 证据 | 8 | `daheng_first_frame_timeout_20261208T1117Z.md`、`daheng_trigger_causality_20261208.md` |
| T-device-calibrati-03 | `device-calibration` | 诊断 | 7 | `nuisance_prereg_20261208.md`、`20261119.md` |
| T-beam-shaping-05 | `beam-shaping` | 修复 | 6 | `20261116.md`、`20261120.md` |
| T-shapetrials-14 | `shape_trials` | 判定 | 6 | `daheng_trigger_causality_20261208.md`、`defocus_differentiable_20261023.md` |
| T-shapetrials-15 | `shape_trials` | 原因 | 6 | `gs_refine_zernike_hardware_plan.md`、`square_1000_diff_abba_20261030.md` |
| T-shapetrials-16 | `shape_trials` | 曝光 | 6 | `physical_forward_sampling_20261022_r2.md`、`README.md` |
| T-shapetrials-17 | `shape_trials` | 边界 | 6 | `README.md`、`target_shape_ccd_acceptance_plan_20261118.md` |
| T-shapetrials-18 | `shape_trials` | 门禁 | 6 | `live_20261029_device_session.md`、`multishape_scale_live_20261028.md` |
| T-sim2fbench-01 | `sim2f_bench` | 诊断 | 6 | `report.md`、`report.md` |
| T-beam-shaping-06 | `beam-shaping` | 定位 | 5 | `energy_utilization_20261126.md`、`issue266_closed_loop_dual_weight_design_20261212.md` |
| T-beam-shaping-07 | `beam-shaping` | 归因 | 5 | `bandlimited_collapse_analysis.md`、`energy_utilization_20261126.md` |
| T-beam-shaping-08 | `beam-shaping` | 根因 | 5 | `shaping_route_model_report_20261212.md`、`merged_segments_capture_plate_restore_record_20261218.md` |
| T-beam-shaping-09 | `beam-shaping` | 设备 | 5 | `next_experiment_plan_20261205.md`、`issue000_closed_loop_effect_verification_20261209.md` |
| T-devhistory-01 | `dev_history` | 修复 | 5 | `f02_f04_fit_lane_20261207.md`、`issue_validity_verdict_20261119.md` |
| T-device-calibrati-04 | `device-calibration` | 修复 | 5 | `s1e_postfix_prereg_20261126.md`、`s1f_jitter_attribution_prereg_20261127.md` |
| T-lossdefects-01 | `loss_defects` | fixed | 5 | `README.md` |
| T-shapetrials-19 | `shape_trials` | 中止 | 5 | `pupil_gate_capture_prereg_20261211.md`、`e2_e3_device_prereg_20261202.md` |
| T-shapetrials-20 | `shape_trials` | 判据 | 5 | `live_20261029.md`、`hw_gs_square_scans_20261023.md` |
| T-shapetrials-21 | `shape_trials` | 设备 | 5 | `retest_20261203.md`、`shaping_issues_review_20261103.md` |
| T-slm-02 | `slm` | 推翻 | 5 | `bench_calibration_20261001.md`、`differentiable_opt_report.md` |
| T-beam-shaping-10 | `beam-shaping` | 处理 | 4 | `20261224.md`、`next_experiment_plan_20261208.md` |
| T-devhistory-02 | `dev_history` | 失败 | 4 | `f02_f04_fit_lane_20261207.md`、`transfer_acceptance_wiring_audit_20261207.md` |
| T-shapetrials-22 | `shape_trials` | 退化 | 4 | `analysis_20261029.md`、`fit_compare_m3_20261118.md` |
| T-slm-03 | `slm` | 诊断 | 4 | `report.md`、`report2.md` |
| T-beam-shaping-11 | `beam-shaping` | 口径 | 3 | `20261128.md`、`pupil_remeasure_g2_fail_forensics_20261220.md` |
| T-beam-shaping-12 | `beam-shaping` | 命令 | 3 | `movable_light_20261128.md`、`issue000_closed_loop_effect_verification_20261209.md` |
| T-beam-shaping-13 | `beam-shaping` | 复现 | 3 | `jepa_budget_scaling_protocol_20261221.md`、`issue270_yan2026_phase_retrieval_protocol_20261217.md` |
| T-beam-shaping-14 | `beam-shaping` | 失效 | 3 | `closed_loop_literature_20261014.md`、`issue266_closed_loop_dual_weight_design_20261212.md` |
| T-beam-shaping-15 | `beam-shaping` | 采集 | 3 | `20261128.md`、`pupil_gate_capture_runbook_20261211.md` |
| T-devhistory-03 | `dev_history` | 离线 | 3 | `issue_validity_verdict_20261127.md` |
| T-device-calibrati-05 | `device-calibration` | 失败 | 3 | `issue238_issue247_capture_scripts_20261120.md`、`nuisance_recapture_c1_c4_preflight_20261208.md` |
| T-device-calibrati-06 | `device-calibration` | 曝光 | 3 | `hw_window_20261119_execution_checklist.md`、`pupil_b_retest_checklist_20261203.md` |
| T-device-calibrati-07 | `device-calibration` | 采集 | 3 | `transfer_geometry_adaptation_prereg_20261124.md`、`20261119.md` |
| T-fouriergsnetpip-01 | `fouriergsnet_pipeline` | 修复 | 3 | `report.md` |
| T-hardwarechecks-01 | `hardware_checks` | 修复 | 3 | `daheng_camera_ae_trigger_fix_20261204.md` |
| T-hardwarechecks-02 | `hardware_checks` | 相机 | 3 | `dual_spot_fsm_camera_ops_20261203.md` |
| T-papers-01 | `papers` | 失败 | 3 | `paper_gs_refine_experiment.md` |
| T-papers-02 | `papers` | 定位 | 3 | `paper_gs_refine_experiment.md` |
| T-papers-03 | `papers` | 诊断 | 3 | `jepa_wfless_ao_20261221.md` |
| T-shapetrials-23 | `shape_trials` | 冻结 | 3 | `README.md`、`README.md` |

## 四、溯源缺口（个案所在报告未登记生成脚本）

- **推断回链**：528 条（报告未登记 `script`，正文中查到脚本路径，仅作参考，不构成溯源）。
- **完全缺位**：91 条，涉及 43 份报告；清单见 `report/_migration/migration_plan.csv` 的 `FILL_PROVENANCE` 行。

