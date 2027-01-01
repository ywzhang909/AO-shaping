# report/ 迁移索引（自动生成，只读审计）

<!-- provenance:start -->
> **生成脚本**: [`scripts/report/audit_report_tree.py`](../../scripts/report/audit_report_tree.py)
> **复现命令**: `python scripts/report/audit_report_tree.py --top 20`
> **运行环境**: 离线
> **说明**: report/ 目录只读审计与迁移索引：以 provenance.REPORTS 为骨架，产出处置汇总、迁移清单（CSV/JSON）与本索引。仅描述既有报告的处置建议，不改动任何报告，评审走 migration_plan.csv。
<!-- provenance:end -->

> 生成：`python scripts/report/audit_report_tree.py`  ；骨架＝`scripts/_common/provenance.py::REPORTS`
> 的「报告 → 设备任务启动脚本」映射。本文件每次重跑覆盖，请勿手改；评审请改 `migration_plan.csv`。

## 一、处置汇总

| 动作 | 条数 | 体量 | 含义 |
|------|------|------|------|
| `DROP_EMPTY` | 4 | 0.0 MB | 空目录/零字节占位 |
| `PRUNE_UNREFERENCED` | 105 | 185.7 MB | 无引用的可再生成产物，删或重建后再引用 |
| `RELOCATE_RAW` | 13 | 459.9 MB | 设备原始数据越界住进 report，迁回 data/debug |
| `WRAP_FLAT` | 33 | 0.8 MB | 平铺在主题根，改成一报告一目录 |
| `FILL_PROVENANCE` | 118 | 2.0 MB | 登记了但没有生成脚本，需补 script 字段 |
| `MERGE_TIMELINE` | 95 | 1.2 MB | 同一家族的早期版本，并入时间线/归档并留指针 |
| `ARCHIVE_STALE` | 3 | 0.2 MB | 临时或过期命名，移入 archive |
| `KEEP_CURRENT` | 364 | 5.5 MB | 现行结论，留在原位 |

## 二、按任务域分组的迁移索引

### .slim/worktrees

- 条目 6（现行 1，需处置 5）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/model_free_ao_survey/report.md` | `WRAP_FLAT` | `report/model_free_ao_survey/report/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/slm/report2.md` | `WRAP_FLAT` | `report/slm/report2/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/model_in_loop/model_in_loop_next_steps_20261013.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/model_in_loop_next_steps_20261013.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/shaping_issues_review/shaping_issues_review_20261103.md` | `FILL_PROVENANCE` | `report/shape_trials/shaping_issues_review/shaping_issues_review_20261103.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/zernike_response_matrix_report/capture.md` | `FILL_PROVENANCE` | `report/slm/zernike_response_matrix_report/capture.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

<details><summary>现行报告清单（不动）</summary>

- `report/software-infra/logs/archive/miicam_driver_review.md`  ← `.slim/worktrees/sim2f-model-correction/data/debug/dyn_speed_20261229/crosstalk_review/review.py`

</details>

### .tmp/fix.py

- 条目 4（现行 3，需处置 1）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/shape_trials/s1e_postfix_20261126/s1e_postfix_offline_prep_20261126.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/s1e_postfix_offline_prep_20261126.md` | 家族『fix』共 2 份，现行结论应为 report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127.md |

<details><summary>现行报告清单（不动）</summary>

- `report/device-calibration/logs/archive/s1e_postfix_prereg_20261126.md`  ← `.tmp/fix.py`
- `report/device-calibration/logs/daily/20261225_offaxis_stage0_bitdepth_fix.md`  ← `.tmp/fix.py`
- `report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127.md`  ← `.tmp/fix.py`

</details>

### .venv/Lib

- 条目 175（现行 124，需处置 51）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/_migration/MIGRATION_INDEX.md` | `WRAP_FLAT` | `report/_migration/MIGRATION_INDEX/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/dev_history/f02_f04_fit_lane_20261207.md` | `WRAP_FLAT` | `report/dev_history/f02_f04_fit_lane_20261207_20261207/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/dev_history/hw_window_20261120b_issue247_238_results.md` | `WRAP_FLAT` | `report/dev_history/hw_window_20261120b_issue247_238_results_20261120/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/dev_history/issue247_tilt_defocus_zero_order_report_20261214.md` | `WRAP_FLAT` | `report/dev_history/issue247_tilt_defocus_zero_order_report_20261214_20261214/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/fouriergsnet_pipeline/TODO.md` | `WRAP_FLAT` | `report/fouriergsnet_pipeline/TODO/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/fouriergsnet_pipeline/next_attempt_plan.md` | `WRAP_FLAT` | `report/fouriergsnet_pipeline/next_attempt_plan/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/micro_deformable_mirror/freq_test.md` | `WRAP_FLAT` | `report/micro_deformable_mirror/freq_test/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/micro_deformable_mirror/voltage_test.md` | `WRAP_FLAT` | `report/micro_deformable_mirror/voltage_test/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/miicam_simulation/miicam_report.md` | `WRAP_FLAT` | `report/miicam_simulation/miicam_report/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/models_analysis/reward_analysis.md` | `WRAP_FLAT` | `report/models_analysis/reward_analysis/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/papers/paper_gs_refine_experiment.md` | `WRAP_FLAT` | `report/papers/paper_gs_refine_experiment/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/sac_ao_20260109_205218/training_report.md` | `WRAP_FLAT` | `report/sac_ao_20260109_205218/training_report/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/slm_200/slm_mla_test.md` | `WRAP_FLAT` | `report/slm_200/slm_mla_test/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/benchmarks/phase_speed/phase_speed_npz_decoupling_20261204.md` | `FILL_PROVENANCE` | `report/benchmarks/phase_speed/phase_speed_npz_decoupling_20261204.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/pib_loss_terms/README.md` | `FILL_PROVENANCE` | `report/pib_loss_terms/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/pib_optimizer_functional_report.md` | `FILL_PROVENANCE` | `report/pib_optimizer_functional_report.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/README.md` | `FILL_PROVENANCE` | `report/shape_trials/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/e1e2e3_offline_recheck_20261212/e1e2e3_recheck_20261212.md` | `FILL_PROVENANCE` | `report/shape_trials/e1e2e3_offline_recheck_20261212/e1e2e3_recheck_20261212.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/forward_baseline_20261210/pupil_plus1_boundary_offline_20261211.md` | `FILL_PROVENANCE` | `report/shape_trials/forward_baseline_20261210/pupil_plus1_boundary_offline_20261211.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/gs_refine/gs_refine_live_20261012.md` | `FILL_PROVENANCE` | `report/shape_trials/gs_refine/gs_refine_live_20261012.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/gs_refine/gsnet_hybrid_offline_20261013.md` | `FILL_PROVENANCE` | `report/shape_trials/gs_refine/gsnet_hybrid_offline_20261013.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/gs_refine/sim_metrics_waves.md` | `FILL_PROVENANCE` | `report/shape_trials/gs_refine/sim_metrics_waves.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/jepa_offline_supplement_20261219/tables.md` | `FILL_PROVENANCE` | `report/shape_trials/jepa_offline_supplement_20261219/tables.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/phase_scope_20261107/phase_scope_20261107.md` | `FILL_PROVENANCE` | `report/shape_trials/phase_scope_20261107/phase_scope_20261107.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/physical_refine/device_session_reuse_20261124.md` | `FILL_PROVENANCE` | `report/shape_trials/physical_refine/device_session_reuse_20261124.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_prep_20261127.md` | `FILL_PROVENANCE` | `report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_prep_20261127.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/shared_lut_crosstalk_20261107/shared_lut_crosstalk_20261107.md` | `FILL_PROVENANCE` | `report/shape_trials/shared_lut_crosstalk_20261107/shared_lut_crosstalk_20261107.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/star_farfield/star_farfield_20261107.md` | `FILL_PROVENANCE` | `report/shape_trials/star_farfield/star_farfield_20261107.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/sim_tue_methods/README.md` | `FILL_PROVENANCE` | `report/sim_tue_methods/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/daily/daily_2026-09-08.md` | `FILL_PROVENANCE` | `report/slm/daily/daily_2026-09-08.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/slm_shaping_diff/readme.md` | `FILL_PROVENANCE` | `report/slm/slm_shaping_diff/readme.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/slm_square_spgd/README.md` | `FILL_PROVENANCE` | `report/slm/slm_square_spgd/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/zotero_objectives/README.md` | `FILL_PROVENANCE` | `report/zotero_objectives/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/dev_history/offline_analysis_20261130_summary.md` | `MERGE_TIMELINE` | `report/dev_history/_superseded/offline_analysis_20261130_summary.md` | 家族『analysis』共 3 份，现行结论应为 report/dev_history/beam_quality_algorithm_analysis_20261208.md |
| `report/device-calibration/slm_old_new_modulate_probe_20261224/README.md` | `MERGE_TIMELINE` | `report/device-calibration/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/papers/beam_shaping_papers_20260925/README.md` | `MERGE_TIMELINE` | `report/papers/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/papers/beam_shaping_papers_20260925/literature_survey.md` | `MERGE_TIMELINE` | `report/papers/_superseded/literature_survey.md` | 家族『r』共 2 份，现行结论应为 report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126.md |
| `report/shape_trials/beam_quality_optimization_plans_20261211/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/shape_trials/dynamic_closed_loop_shaping_review_20261223/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/shape_trials/experiment_summary_20261016.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/experiment_summary_20261016.md` | 家族『ma』共 2 份，现行结论应为 report/shape_trials/hw_depth_matched/hw_depth_matched_20261105.md |
| `report/shape_trials/forward_model_gap_attribution_20261221/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/shape_trials/gs_refine/zero_order_blaze_20261015.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/zero_order_blaze_20261015.md` | 家族『order』共 2 份，现行结论应为 report/shape_trials/issue235_zero_order_four_method_20261120/issue235_zero_order_four_method_20261120.md |
| `report/shape_trials/light_field_shaping_weekly_20261211/light_field_shaping_weekly_20261211.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/light_field_shaping_weekly_20261211.md` | 家族『api』共 2 份，现行结论应为 report/shape_trials/weekly_shaping_summary_20261214_20261218.md |
| `report/shape_trials/optical_path_status_20261109.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/optical_path_status_20261109.md` | 家族『path』共 2 份，现行结论应为 report/shape_trials/optical_path_status_20261110.md |
| `report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/CAPTURE_INVALID_evidence.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/CAPTURE_INVALID_evidence.md` | 家族『capture』共 2 份，现行结论应为 report/dev_history/capture_timing_compression_20261203.md |
| `report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/shape_trials/target_phase_literature_20261210/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/shape_trials/target_phase_offzero_20261211/commands.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/commands.md` | 家族『comm』共 2 份，现行结论应为 report/shape_trials/target_phase_tool_20261211/commands.md |
| `report/shape_trials/target_phase_predicted_figures_20261211/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『test_cds_header_from_readme』共 10 份，现行结论应为 report/shape_trials/offaxis_snr_diagnosis_20261228/README.md |
| `report/shape_trials/transfer_speedup_analysis_20261202/transfer_speedup_analysis_20261202.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/transfer_speedup_analysis_20261202.md` | 家族『analysis』共 3 份，现行结论应为 report/dev_history/beam_quality_algorithm_analysis_20261208.md |

<details><summary>现行报告清单（不动）</summary>

- `report/adaptive-optics/logs/README.md`  ← `.venv/Lib/site-packages/astropy/io/ascii/tests/test_cds_header_from_readme.py`
- `report/beam-shaping/logs/README.md`  ← `.venv/Lib/site-packages/astropy/io/ascii/tests/test_cds_header_from_readme.py`
- `report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md`  ← `.venv/Lib/site-packages/jedi/inference/analysis.py`
- `report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md`  ← `.venv/Lib/site-packages/charset_normalizer/api.py`
- `report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/beam-shaping/logs/archive/roadmap_20261212_20261219.md`  ← `.venv/Lib/site-packages/streamlit/elements/map.py`
- `report/beam-shaping/logs/daily/jepa_budget_scaling_protocol_20261221.md`  ← `.venv/Lib/site-packages/fsspec/tests/abstract/get.py`
- `report/beam-shaping/logs/daily/jepa_code_freeze_20261218.md`  ← `.venv/Lib/site-packages/Cython/Compiler/Code.py`
- `report/beam-shaping/logs/daily/jepa_offline_protocol_20261217.md`  ← `.venv/Lib/site-packages/google/protobuf/proto.py`
- `report/beam-shaping/logs/daily/jepa_sota_survey_20261217.md`  ← `.venv/Lib/site-packages/pygments/lexers/j.py`
- `report/beam-shaping/logs/daily/jepa_task_a_metric_reference_20261218.md`  ← `.venv/Lib/site-packages/fsspec/implementations/reference.py`
- `report/beam-shaping/logs/daily/jitter_stable_differentiable_experiment_plan_20261208.md`  ← `.venv/Lib/site-packages/matplotlib/table.py`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261203.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261204.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261205.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261208.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261209.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261211.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261212.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/beam-shaping/logs/daily/shaping_route_model_report_20261212.md`  ← `.venv/Lib/site-packages/coverage/report.py`
- `report/beam-shaping/logs/daily/sota_integration_method_20261210.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/beam-shaping/logs/daily/target_phase_item4_writeup_20261214.md`  ← `.venv/Lib/site-packages/fsspec/implementations/tar.py`
- `report/beam-shaping/logs/daily/transfer_model_training_report_20261120.md`  ← `.venv/Lib/site-packages/coverage/report.py`
- `report/beam-shaping/logs/daily/自适应SPGD光束整形闭环_完整方案总结.md`  ← `.venv/Lib/site-packages/pygments/lexers/d.py`
- `report/beam-shaping/logs/plans/dynamic_feedback_20261230.md`  ← `.venv/Lib/site-packages/git/db.py`
- `report/beam-shaping/logs/plans/embedded_forward_20261229.md`  ← `.venv/Lib/site-packages/ipywidgets/embed.py`
- `report/beam-shaping/logs/plans/issue000_analytic_init_evidence_20261225.md`  ← `.venv/Lib/site-packages/cupyx/distributed/_init.py`
- `report/beam-shaping/logs/plans/issue247_tilt_defocus_recapture_prereg_20261217.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/issue266_dual_weight_threshold_freeze_20261217.md`  ← `.venv/Lib/site-packages/imageio/freeze.py`
- `report/beam-shaping/logs/plans/issue266_dual_weight_two_criteria_prereg_20261217.md`  ← `.venv/Lib/site-packages/pygments/lexers/d.py`
- `report/beam-shaping/logs/plans/issue267_halfplane_pupil_edge_20261214.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/issue267_halfplane_y_dense_rerun_20261216.md`  ← `.venv/Lib/site-packages/torch/distributed/run.py`
- `report/beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v6_offline_design_20261221.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/issue269_pinn_onsite_prereq_checklist_20261221.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/issue269_pinn_shaper_four_method_device_comparison_20261216.md`  ← `.venv/Lib/site-packages/cupy/_logic/comparison.py`
- `report/beam-shaping/logs/plans/issue270_differentiable_forward_20261221.md`  ← `.venv/Lib/site-packages/git/diff.py`
- `report/beam-shaping/logs/plans/issue270_frozen_envelope_20261220.md`  ← `.venv/Lib/site-packages/coverage/env.py`
- `report/beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md`  ← `.venv/Lib/site-packages/google/protobuf/proto.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_diag_AB_20261218.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_g1_optical_path_record_template_20261218.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_onsite_checklist_20261218.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_plate_registration_correction_20261218.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_plate_reproduction_20261218.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_plate_restore_record_20261218.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_readonly_diagnostics_20261218.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_runbook_20261217.md`  ← `.venv/Lib/site-packages/torch/distributed/run.py`
- `report/beam-shaping/logs/plans/merged_segments_capture_unattended_runbook_20261218.md`  ← `.venv/Lib/site-packages/torch/distributed/run.py`
- `report/beam-shaping/logs/plans/modulation_precheck_postrotation_prereg_20261214.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/p4_three_route_plate_list_prereg_20261217.md`  ← `.venv/Lib/site-packages/pygments/lexers/r.py`
- `report/beam-shaping/logs/plans/pupil_boundary_signal_redesign_20261211.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_20261214.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_20261214_addendum.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214_addendum.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v3_20261215.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/beam-shaping/logs/plans/pupil_centre_knife_v3_gate_diagnosis_20261216.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/pupil_d2_verdict_20261221.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/pupil_gate_capture_runbook_20261211.md`  ← `.venv/Lib/site-packages/torch/distributed/run.py`
- `report/beam-shaping/logs/plans/pupil_knife_v4_b2_plateau_model_note_20261217.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/pupil_knife_v4_offline_protocol_prereg_20261217.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/pupil_knife_v4_replan_abort_diagnosis_20261219.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/pupil_knife_v4_replan_p2_diagnosis_20261218.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/beam-shaping/logs/plans/shoulder_flat_capture_spec_20261221.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/beam-shaping/logs/plans/zero_order_suppression_same_exposure_pair_20261215.md`  ← `.venv/Lib/site-packages/astropy/constants/si.py`
- `report/dev_history/beam_quality_algorithm_analysis_20261208.md`  ← `.venv/Lib/site-packages/jedi/inference/analysis.py`
- `report/dev_history/capture_timing_compression_20261203.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/device-calibration/logs/README.md`  ← `.venv/Lib/site-packages/astropy/io/ascii/tests/test_cds_header_from_readme.py`
- `report/device-calibration/logs/archive/efficiency_match_offaxis_prereg_20261127.md`  ← `.venv/Lib/site-packages/llvmlite/binding/ffi.py`
- `report/device-calibration/logs/archive/hw_window_20261119_execution_checklist.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/device-calibration/logs/archive/hw_window_20261119_preregistration.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/device-calibration/logs/archive/hw_window_20261123_attribution_prereg.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/device-calibration/logs/archive/hw_window_20261123_issue247_waveform_attribution_prereg.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/device-calibration/logs/archive/hw_window_20261124_issue247_cross_session_prereg.md`  ← `.venv/Lib/site-packages/sentry_sdk/session.py`
- `report/device-calibration/logs/archive/hw_window_20261128_panel_state_dump_prereg.md`  ← `.venv/Lib/site-packages/astropy/utils/state.py`
- `report/device-calibration/logs/archive/hw_window_20261130_direction_freeze_prereg.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/device-calibration/logs/archive/issue238_issue247_capture_scripts_20261120.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/device-calibration/logs/archive/nuisance_recapture_c1_c4_preflight_20261208.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/device-calibration/logs/archive/open_issue_offline_followup_20261119.md`  ← `.venv/Lib/site-packages/fsspec/tests/abstract/open.py`
- `report/device-calibration/logs/archive/pupil_b_rerun_checklist_20261203.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/device-calibration/logs/archive/pupil_b_retest_checklist_20261203.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/device-calibration/logs/archive/pupil_b_shortloop_checklist_20261203.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/device-calibration/logs/archive/s1f_jitter_attribution_prereg_20261127.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/device-calibration/logs/archive/slm200_performance_test_20261211.md`  ← `.venv/Lib/site-packages/astropy/cosmology/_src/tests/io/test_.py`
- `report/device-calibration/logs/archive/train_split_capture_checklist_20261203.md`  ← `.venv/Lib/site-packages/astropy/utils/xml/check.py`
- `report/device-calibration/logs/archive/transfer_geometry_adaptation_prereg_20261124.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/device-calibration/logs/archive/transfer_multishape_acceptance_prereg_20261128.md`  ← `.venv/Lib/site-packages/cupy/_manipulation/shape.py`
- `report/device-calibration/logs/archive/transfer_psf_adaptation_prereg_20261124.md`  ← `.venv/Lib/site-packages/aotools/image_processing/psf.py`
- `report/device-calibration/logs/archive/transfer_strength_gate_preregistration_20261119.md`  ← `.venv/Lib/site-packages/astropy/cosmology/io.py`
- `report/device-calibration/logs/archive/two_pi_grayscale_source_decision_20261119.md`  ← `.venv/Lib/site-packages/astropy/constants/si.py`
- `report/device-calibration/logs/daily/20261222_onsite_prereq_exposure_pupil.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/device-calibration/logs/daily/20261223_onsite_prereq_criterion3_4.md`  ← `.venv/Lib/site-packages/astropy/constants/si.py`
- `report/device-calibration/logs/daily/20261223_onsite_prereq_offline_followup.md`  ← `.venv/Lib/site-packages/astropy/constants/si.py`
- `report/device-calibration/logs/daily/20261223_onsite_prereq_onsite_retest.md`  ← `.venv/Lib/site-packages/astropy/constants/si.py`
- `report/device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md`  ← `.venv/Lib/site-packages/charset_normalizer/api.py`
- `report/device-calibration/logs/plans/issue270_pupil_pair_20261221.md`  ← `.venv/Lib/site-packages/aotools/functions/pupil.py`
- `report/shape_trials/hw_depth_matched/hw_depth_matched_20261105.md`  ← `.venv/Lib/site-packages/numpy/typing/tests/data/pass/ma.py`
- `report/shape_trials/issue235_zero_order_four_method_20261120/issue235_zero_order_four_method_20261120.md`  ← `.venv/Lib/site-packages/cupy/_statistics/order.py`
- `report/shape_trials/offaxis_snr_diagnosis_20261228/README.md`  ← `.venv/Lib/site-packages/astropy/io/ascii/tests/test_cds_header_from_readme.py`
- `report/shape_trials/optical_path_status_20261110.md`  ← `.venv/Lib/site-packages/setuptools/_path.py`
- `report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126.md`  ← `.venv/Lib/site-packages/pygments/lexers/r.py`
- `report/shape_trials/target_phase_tool_20261211/commands.md`  ← `.venv/Lib/site-packages/ipywidgets/comm.py`
- `report/shape_trials/weekly_shaping_summary_20261214_20261218.md`  ← `.venv/Lib/site-packages/charset_normalizer/api.py`
- `report/software-infra/logs/README.md`  ← `.venv/Lib/site-packages/astropy/io/ascii/tests/test_cds_header_from_readme.py`
- `report/software-infra/logs/archive/call_graph_wiki_log.md`  ← `.venv/Lib/site-packages/gymnasium/spaces/graph.py`
- `report/software-infra/logs/archive/lane3_path_rewrite_excess_slip_20261221.md`  ← `.venv/Lib/site-packages/setuptools/_path.py`
- `report/software-infra/logs/archive/micro_dm_driver_refactor_proposal.md`  ← `.venv/Lib/site-packages/gitdb/db/ref.py`
- `report/software-infra/logs/archive/reorg_approval.md`  ← `.venv/Lib/site-packages/prompt_toolkit/filters/app.py`
- `report/software-infra/logs/archive/reorg_plan_20261206.md`  ← `.venv/Lib/site-packages/fontTools/varLib/avar/plan.py`
- `report/software-infra/logs/daily/20261218_merged_capture_night_progress.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/software-infra/logs/daily/20261218_merged_segments_closeout.md`  ← `.venv/Lib/site-packages/openpyxl/worksheet/merge.py`
- `report/software-infra/logs/daily/20261224_rayci_camera_survey.md`  ← `.venv/Lib/site-packages/plotly/graph_objs/layout/scene/_camera.py`
- `report/software-infra/logs/daily/20261224_retrospective.md`  ← `.venv/Lib/site-packages/fsspec/spec.py`
- `report/software-infra/logs/daily/experiment_backlog_scan_20261209.md`  ← `.venv/Lib/site-packages/prompt_toolkit/log.py`
- `report/software-infra/logs/daily/hw_capture_script_inventory_20261124.md`  ← `.venv/Lib/site-packages/_pytest/capture.py`
- `report/software-infra/logs/daily/issues_report.md`  ← `.venv/Lib/site-packages/coverage/report.py`
- `report/software-infra/logs/daily/roadmap_multimodal_xai_20261130.md`  ← `.venv/Lib/site-packages/streamlit/elements/map.py`
- `report/software-infra/logs/daily/scripts_functional_classification.md`  ← `.venv/Lib/site-packages/astropy/constants/si.py`
- `report/software-infra/logs/daily/scripts_issue_body.md`  ← `.venv/Lib/site-packages/fontTools/unicodedata/Scripts.py`
- `report/software-infra/logs/daily/todo_archive.md`  ← `.venv/Lib/site-packages/fontTools/svgLib/path/arc.py`

</details>

### conftest.py

- 条目 29（现行 28，需处置 1）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/slm/slm_rms_spgd/0516.md` | `FILL_PROVENANCE` | `report/slm/slm_rms_spgd/0516.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

<details><summary>现行报告清单（不动）</summary>

- `report/adaptive-optics/logs/daily/20261103.md`  ← `conftest.py`
- `report/adaptive-optics/logs/daily/20261105.md`  ← `conftest.py`
- `report/adaptive-optics/logs/daily/20261106.md`  ← `conftest.py`
- `report/adaptive-optics/logs/daily/20261108.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261115.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261116.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261117.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261118.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261120.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261121.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261122.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261123.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261127.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261128.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261129.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261208.md`  ← `conftest.py`
- `report/beam-shaping/logs/daily/20261224.md`  ← `conftest.py`
- `report/device-calibration/logs/daily/20261119.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261203.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261204.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261205.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261213.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261214.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261218.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261220.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261222.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261227.md`  ← `conftest.py`
- `report/software-infra/logs/daily/20261229.md`  ← `conftest.py`

</details>

### libs/OOPAO

- 条目 1（现行 0，需处置 1）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.issue.md` | `FILL_PROVENANCE` | `report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.issue.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

### libs/pinn-shapre

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/beam-shaping/logs/daily/energy_utilization_20261126.md`  ← `libs/pinn-shapre/pinn_shaper/util.py`

</details>

### main.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/beam-shaping/logs/plans/issue270_input_domain_alignment_20261221.md`  ← `main.py`

</details>

### 公共脚本

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/data_reference_inventory.md`  ← `scripts/_common/data_reference_inventory.py`

</details>

### DM 驱动脚本

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/benchmarks/cython_optimizer_report/cython_optimizer_performance.md`  ← `scripts/dm/generate_cython_optimizer_report.py`

</details>

### scripts/forward_model_20261222

- 条目 1（现行 0，需处置 1）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/sim2f_bench/physical_forward_20261222/README.md` | `FILL_PROVENANCE` | `report/sim2f_bench/physical_forward_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

### scripts/forward_model_pinn_20261223

- 条目 4（现行 1，需处置 3）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/shape_trials/model_in_loop_cv/model_in_loop_cv.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop_cv/model_in_loop_cv.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/model_in_loop_pause_handoff_20261013.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/model_in_loop_pause_handoff_20261013.md` | 家族『model』共 3 份，现行结论应为 report/sim2f_bench/pinn_residual_forward_20261223/README.md |
| `report/shape_trials/target_phase_sota_20261210/SOTA_MODELS.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/SOTA_MODELS.md` | 家族『model』共 3 份，现行结论应为 report/sim2f_bench/pinn_residual_forward_20261223/README.md |

<details><summary>现行报告清单（不动）</summary>

- `report/sim2f_bench/pinn_residual_forward_20261223/README.md`  ← `scripts/forward_model_pinn_20261223/model.py`

</details>

### scripts/generate_backend_kernels_report.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/benchmarks/backend_kernels_report/backend_kernels_performance.md`  ← `scripts/generate_backend_kernels_report.py`

</details>

### scripts/generate_dual_spot_fsm_beam_combining_report.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/benchmarks/dual_spot_fsm_beam_combining/dual_spot_fsm_beam_combining_report.md`  ← `scripts/generate_dual_spot_fsm_beam_combining_report.py`

</details>

### scripts/generate_dual_spot_fsm_centroid_rate_report.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/benchmarks/dual_spot_fsm_centroid_rate/dual_spot_fsm_centroid_rate_report.md`  ← `scripts/generate_dual_spot_fsm_centroid_rate_report.py`

</details>

### scripts/generate_dual_spot_fsm_pid_methods_report.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/benchmarks/dual_spot_fsm_tuning/dual_spot_fsm_pid_methods_report.md`  ← `scripts/generate_dual_spot_fsm_pid_methods_report.py`

</details>

### scripts/generate_dual_spot_fsm_tuning_report.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/benchmarks/dual_spot_fsm_tuning/dual_spot_fsm_tuning_benchmark.md`  ← `scripts/generate_dual_spot_fsm_tuning_report.py`

</details>

### scripts/generate_gui_shaping_hw_report.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/shape_trials/gui_closed_loop_shaping/gui_closed_loop_shaping_20261014.md`  ← `scripts/generate_gui_shaping_hw_report.py`

</details>

### scripts/generate_processing_backend_report.py

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/benchmarks/dual_spot_fsm_processing/dual_spot_fsm_processing_performance.md`  ← `scripts/generate_processing_backend_report.py`

</details>

### 模型训练/评估脚本

- 条目 31（现行 19，需处置 12）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/loss_defects/PROCESS.md` | `WRAP_FLAT` | `report/loss_defects/PROCESS/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/jepa_offline_task_a_slm_shaping_20261218.md` | `WRAP_FLAT` | `report/shape_trials/jepa_offline_task_a_slm_shaping_20261218_20261218/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/jepa_offline_task_b_dm_wfless_20261218.md` | `WRAP_FLAT` | `report/shape_trials/jepa_offline_task_b_dm_wfless_20261218_20261218/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/loss_defects/README.md` | `FILL_PROVENANCE` | `report/loss_defects/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/experience_review/shaping_experience_20261103.md` | `FILL_PROVENANCE` | `report/shape_trials/experience_review/shaping_experience_20261103.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/jepa_budget_scaling_20261221/README.md` | `FILL_PROVENANCE` | `report/shape_trials/jepa_budget_scaling_20261221/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/jepa_frozen_alignment_audit_20261222/README.md` | `FILL_PROVENANCE` | `report/shape_trials/jepa_frozen_alignment_audit_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/jepa_offline_supplement_20261219/README.md` | `FILL_PROVENANCE` | `report/shape_trials/jepa_offline_supplement_20261219/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/jepa_sim2real_20261221/README.md` | `FILL_PROVENANCE` | `report/shape_trials/jepa_sim2real_20261221/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/physical_refine/physical_refine_plan_20261102.md` | `FILL_PROVENANCE` | `report/shape_trials/physical_refine/physical_refine_plan_20261102.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/physical_refine/physical_refine_results_20261103.md` | `FILL_PROVENANCE` | `report/shape_trials/physical_refine/physical_refine_results_20261103.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/jepa_offline_verification_20261219/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『verify_offline_reports』共 2 份，现行结论应为 report/papers/jepa_wfless_ao/jepa_wfless_ao_20261221.md |

<details><summary>现行报告清单（不动）</summary>

- `report/hwdataset_corpus/hwdataset_corpus_report/report.md`  ← `scripts/ml/generate_hwdataset_corpus_report.py`
- `report/inverse_shaping_unet/inverse_shaping_model_report/model.md`  ← `scripts/ml/generate_inverse_shaping_model_report.py`
- `report/inverse_shaping_unet/inverse_shaping_report/report.md`  ← `scripts/ml/generate_inverse_shaping_report.py`
- `report/loss_algorithms_smoke/loss_algorithms/report.md`  ← `scripts/ml/compare_loss_algorithms.py`
- `report/loss_defects/forward_search_report/forward_search_report.md`  ← `scripts/ml/generate_forward_search_report.py`
- `report/loss_defects/inverse_design_report/inverse_design_report.md`  ← `scripts/ml/generate_inverse_design_report.py`
- `report/papers/jepa_wfless_ao/jepa_wfless_ao_20261221.md`  ← `scripts/ml/jepa/verify_offline_reports.py`
- `report/shape_trials/experience_review/artifacts/source_inventory.md`  ← `scripts/ml/shaping_experience_inventory.py`
- `report/shape_trials/fast_recal_adapter/fast_recal_adapter.md`  ← `scripts/ml/exp_fast_recal_adapter_report.py`
- `report/shape_trials/jepa_budget_scaling_20261221/tables.md`  ← `scripts/ml/jepa/analyze_budget_scaling.py`
- `report/shape_trials/mask_closed_loop/mask_closed_loop_20261031.md`  ← `scripts/ml/sim2f_shape_trials.py`
- `report/sim2f_bench/optical_scale_20261027/report.md`  ← `scripts/ml/diagnose_sim2f_optical_scale.py`
- `report/sim2f_bench/twin_vs_hw_corpus/20261027/pupil_center_sweep.md`  ← `scripts/ml/calibrate_sim2f_pupil_center.py`
- `report/sim2f_bench/twin_vs_hw_corpus/20261027/report.md`  ← `scripts/ml/validate_sim2f_vs_hw_corpus.py`
- `report/sim2f_shaping/closed_loop_20261025/report.md`  ← `scripts/ml/generate_sim2f_shaping_report.py`
- `report/zernike_coeff2amp/zernike_coeff_report/report.md`  ← `scripts/ml/generate_zernike_coeff_report.py`
- `report/zernike_phase2amp/models_cv/unet_comparison.md`  ← `scripts/ml/compare_models_cv.py`
- `report/zernike_phase2amp/zernike_amp_report/report.md`  ← `scripts/ml/generate_zernike_amp_report.py`
- `report/zernike_r2_baseline/pod_ridge/report.md`  ← `scripts/ml/diagnose_pod_ridge.py`

</details>

### scripts/offline

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/shape_trials/window3_clip_review_20261214/window3_clip_review_20261214.md`  ← `scripts/offline/window3_clip_review_20261214.py`

</details>

### OOPAO 对照脚本

- 条目 3（现行 3，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/oopao_impact/oopao_impact_report/report.md`  ← `scripts/oopao/generate_oopao_impact_report.py`
- `report/oopao_vs_numpy/oopao_vs_numpy_report/report.md`  ← `scripts/oopao/generate_oopao_vs_numpy_report.py`
- `report/zernike_coeff2amp/asm_vs_fraunhofer_report/asm_vs_fraunhofer.md`  ← `scripts/oopao/generate_asm_vs_fraunhofer_report.py`

</details>

### scripts/phase_retrieval

- 条目 5（现行 1，需处置 4）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/shape_trials/fouriergsnet_offline_audit_20261222/README.md` | `FILL_PROVENANCE` | `report/shape_trials/fouriergsnet_offline_audit_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/issue270_gsnet_bench_physics_fixes_20261221/README.md` | `FILL_PROVENANCE` | `report/shape_trials/issue270_gsnet_bench_physics_fixes_20261221/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/newton_raphson_offline_audit_20261222/README.md` | `FILL_PROVENANCE` | `report/shape_trials/newton_raphson_offline_audit_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/yan2026_gradient_descent_20261222/README.md` | `FILL_PROVENANCE` | `report/shape_trials/yan2026_gradient_descent_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

<details><summary>现行报告清单（不动）</summary>

- `report/shape_trials/yan2026_phase_retrieval_20261217/README.md`  ← `scripts/phase_retrieval/build_report.py`

</details>

### scripts/rl

- 条目 1（现行 1，需处置 0）


<details><summary>现行报告清单（不动）</summary>

- `report/models_analysis/models_report/report.md`  ← `scripts/rl/generate_models_report.py`

</details>

### SLM 一次性实验脚本

- 条目 279（现行 140，需处置 139）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/dev_history/issue_validity_verdict_20261127.md` | `WRAP_FLAT` | `report/dev_history/issue_validity_verdict_20261127_20261127/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/diff_phase_monotonicity_replay_20261121.md` | `WRAP_FLAT` | `report/shape_trials/diff_phase_monotonicity_replay_20261121_20261121/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/experiment_summary_20261022.md` | `WRAP_FLAT` | `report/shape_trials/experiment_summary_20261022_20261022/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/multistart_batch_and_cpu_gpu_analysis_20261121.md` | `WRAP_FLAT` | `report/shape_trials/multistart_batch_and_cpu_gpu_analysis_20261121_20261121/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/physical_forward_defocus_plan_20261022.md` | `WRAP_FLAT` | `report/shape_trials/physical_forward_defocus_plan_20261022_20261022/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/speed_decouple_capture_20261120.md` | `WRAP_FLAT` | `report/shape_trials/speed_decouple_capture_20261120_20261120/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/target_phase_matrix_20261120.md` | `WRAP_FLAT` | `report/shape_trials/target_phase_matrix_20261120_20261120/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/analytic_init_evidence_20261226/README.md` | `FILL_PROVENANCE` | `report/shape_trials/analytic_init_evidence_20261226/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/best_phase_reuse_threshold_20261208/best_phase_reuse_threshold_20261208.md` | `FILL_PROVENANCE` | `report/shape_trials/best_phase_reuse_threshold_20261208/best_phase_reuse_threshold_20261208.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/blackbox_path/analysis_20261029.md` | `FILL_PROVENANCE` | `report/shape_trials/blackbox_path/analysis_20261029.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/blackbox_path/artifacts/live_acquisition_20261029.md` | `FILL_PROVENANCE` | `report/shape_trials/blackbox_path/artifacts/live_acquisition_20261029.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/blackbox_path/live_20261029.md` | `FILL_PROVENANCE` | `report/shape_trials/blackbox_path/live_20261029.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md` | `FILL_PROVENANCE` | `report/shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md` | `FILL_PROVENANCE` | `report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/defocus_differentiable/multishape_forward_plan_20261023.md` | `FILL_PROVENANCE` | `report/shape_trials/defocus_differentiable/multishape_forward_plan_20261023.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md` | `FILL_PROVENANCE` | `report/shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/direction_diagnosis_20261112/direction_diagnosis_20261112.md` | `FILL_PROVENANCE` | `report/shape_trials/direction_diagnosis_20261112/direction_diagnosis_20261112.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md` | `FILL_PROVENANCE` | `report/shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md` | `FILL_PROVENANCE` | `report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/dynamic_feedback_factorial_20261231/README.md` | `FILL_PROVENANCE` | `report/shape_trials/dynamic_feedback_factorial_20261231/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/flip_gray_sweep_20261203/flip_gray_sweep_report_20261204.md` | `FILL_PROVENANCE` | `report/shape_trials/flip_gray_sweep_20261203/flip_gray_sweep_report_20261204.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md` | `FILL_PROVENANCE` | `report/shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md` | `FILL_PROVENANCE` | `report/shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/gs_family_frozen_audit_20261222/README.md` | `FILL_PROVENANCE` | `report/shape_trials/gs_family_frozen_audit_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md` | `FILL_PROVENANCE` | `report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/gs_refine/gs_uniformity_live_20261015.md` | `FILL_PROVENANCE` | `report/shape_trials/gs_refine/gs_uniformity_live_20261015.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/gsnet_hybrid_audit_20261222/README.md` | `FILL_PROVENANCE` | `report/shape_trials/gsnet_hybrid_audit_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/hw_defocus_zernike/artifacts/README.md` | `FILL_PROVENANCE` | `report/shape_trials/hw_defocus_zernike/artifacts/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/hwverify_20261209/hwverify_20261209.md` | `FILL_PROVENANCE` | `report/shape_trials/hwverify_20261209/hwverify_20261209.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/ideal_path_static_test_20261117/README.md` | `FILL_PROVENANCE` | `report/shape_trials/ideal_path_static_test_20261117/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/issue230_refeed/issue230_refeed_20261105.md` | `FILL_PROVENANCE` | `report/shape_trials/issue230_refeed/issue230_refeed_20261105.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/issue247_waveform_attribution_20261123/issue247_waveform_attribution_20261123.md` | `FILL_PROVENANCE` | `report/shape_trials/issue247_waveform_attribution_20261123/issue247_waveform_attribution_20261123.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/issue247_zero_order_20261117/issue247_zero_order_20261117.md` | `FILL_PROVENANCE` | `report/shape_trials/issue247_zero_order_20261117/issue247_zero_order_20261117.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/model_in_loop_live_20261016.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/model_in_loop_live_20261016.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/model_in_loop_live_20261019.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/model_in_loop_live_20261019.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/physical_forward_defocus_live_20261022.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/physical_forward_defocus_live_20261022.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/multishape1200/wall_clock_budget_20261111.md` | `FILL_PROVENANCE` | `report/shape_trials/multishape1200/wall_clock_budget_20261111.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/multishape_capability/diagnosis_and_transfer_20261023.md` | `FILL_PROVENANCE` | `report/shape_trials/multishape_capability/diagnosis_and_transfer_20261023.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/multishape_capability/physical_multishape_reproduction_20261023.md` | `FILL_PROVENANCE` | `report/shape_trials/multishape_capability/physical_multishape_reproduction_20261023.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/multishape_scale/square_1000_diff_abba_20261030.md` | `FILL_PROVENANCE` | `report/shape_trials/multishape_scale/square_1000_diff_abba_20261030.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/no_gs_ccd_moved/analysis_20261027.md` | `FILL_PROVENANCE` | `report/shape_trials/no_gs_ccd_moved/analysis_20261027.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/offaxis_principle_size_20261224/README.md` | `FILL_PROVENANCE` | `report/shape_trials/offaxis_principle_size_20261224/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md` | `FILL_PROVENANCE` | `report/shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/phase_gate_ablation_20261217/README.md` | `FILL_PROVENANCE` | `report/shape_trials/phase_gate_ablation_20261217/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/physical_refine/closed_loop_refit_abba_plan_20261124.md` | `FILL_PROVENANCE` | `report/shape_trials/physical_refine/closed_loop_refit_abba_plan_20261124.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/pupil_b_calibration_20261203/post_experiment_20261203.md` | `FILL_PROVENANCE` | `report/shape_trials/pupil_b_calibration_20261203/post_experiment_20261203.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/pupil_b_shortloop_20261203/evidence_20261203.md` | `FILL_PROVENANCE` | `report/shape_trials/pupil_b_shortloop_20261203/evidence_20261203.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/pupil_b_shortloop_20261203/retest_20261203.md` | `FILL_PROVENANCE` | `report/shape_trials/pupil_b_shortloop_20261203/retest_20261203.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/pupil_extent_20261202/pupil_extent_20261202.md` | `FILL_PROVENANCE` | `report/shape_trials/pupil_extent_20261202/pupil_extent_20261202.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/pupil_geom_rotation_20261216/README.md` | `FILL_PROVENANCE` | `report/shape_trials/pupil_geom_rotation_20261216/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/pupil_knife_v4_replan_abort_20261218/README.md` | `FILL_PROVENANCE` | `report/shape_trials/pupil_knife_v4_replan_abort_20261218/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/pupil_knife_v4_resume_gap_20261219/README.md` | `FILL_PROVENANCE` | `report/shape_trials/pupil_knife_v4_resume_gap_20261219/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/robust_dynamic_closed_loop_20261230/README.md` | `FILL_PROVENANCE` | `report/shape_trials/robust_dynamic_closed_loop_20261230/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_official_20261127.md` | `FILL_PROVENANCE` | `report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_official_20261127.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/shaping_conclusion_20261225/README.md` | `FILL_PROVENANCE` | `report/shape_trials/shaping_conclusion_20261225/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/single_mode_abba_20261130/single_mode_abba_20261130.md` | `FILL_PROVENANCE` | `report/shape_trials/single_mode_abba_20261130/single_mode_abba_20261130.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/target_phase_net_20261214/README.md` | `FILL_PROVENANCE` | `report/shape_trials/target_phase_net_20261214/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md` | `FILL_PROVENANCE` | `report/shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/target_phase_offzero_20261211/README.md` | `FILL_PROVENANCE` | `report/shape_trials/target_phase_offzero_20261211/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/target_phase_single_preflight_20261222/target_phase_single_preflight_20261222.md` | `FILL_PROVENANCE` | `report/shape_trials/target_phase_single_preflight_20261222/target_phase_single_preflight_20261222.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/target_phase_tool_20261211/README.md` | `FILL_PROVENANCE` | `report/shape_trials/target_phase_tool_20261211/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md` | `FILL_PROVENANCE` | `report/shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/time_to_target_20261127/time_to_target_report_20261127.md` | `FILL_PROVENANCE` | `report/shape_trials/time_to_target_20261127/time_to_target_report_20261127.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/transfer_candidates_timing_20261117/transfer_candidates_timing_20261117.md` | `FILL_PROVENANCE` | `report/shape_trials/transfer_candidates_timing_20261117/transfer_candidates_timing_20261117.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/window3_clip_review_20261214/precheck_ratio_ruling_20261214.md` | `FILL_PROVENANCE` | `report/shape_trials/window3_clip_review_20261214/precheck_ratio_ruling_20261214.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/wirtinger_complexops_20261225/README.md` | `FILL_PROVENANCE` | `report/shape_trials/wirtinger_complexops_20261225/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/zero_order_pair_capture_20261216/README.md` | `FILL_PROVENANCE` | `report/shape_trials/zero_order_pair_capture_20261216/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/sim2f_bench/issue272_onsite_20261222/README.md` | `FILL_PROVENANCE` | `report/sim2f_bench/issue272_onsite_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/differentiable_opt/artifacts/fidelity_ladder_20261116/README.md` | `FILL_PROVENANCE` | `report/slm/differentiable_opt/artifacts/fidelity_ladder_20261116/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/differentiable_opt/kaxis_screening_20261123.md` | `FILL_PROVENANCE` | `report/slm/differentiable_opt/kaxis_screening_20261123.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/differentiable_opt/status_20261117.md` | `FILL_PROVENANCE` | `report/slm/differentiable_opt/status_20261117.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/lut_checker_20261111/report.md` | `FILL_PROVENANCE` | `report/slm/lut_checker_20261111/report.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/dev_history/transfer_acceptance_wiring_audit_20261207.md` | `MERGE_TIMELINE` | `report/dev_history/_superseded/transfer_acceptance_wiring_audit_20261207.md` | 家族『audit』共 2 份，现行结论应为 report/shape_trials/physical_fidelity_audit_20261214/README.md |
| `report/shape_trials/airy_scale_20261201/airy_scale.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/airy_scale.md` | 家族『airy_scale_probe』共 2 份，现行结论应为 report/shape_trials/airy_scale_20261201/airy_shape_20261201.md |
| `report/shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/continuous_shaping_report_20261128.md` | 家族『continuous_shaping』共 2 份，现行结论应为 report/shape_trials/stepC_closed_loop_acceptance_20261203.md |
| `report/shape_trials/defocus_differentiable/diffopt_efficiency_20261108.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/diffopt_efficiency_20261108.md` | 家族『diffopt_efficiency_probe』共 2 份，现行结论应为 report/shape_trials/aperture_closed_20261109/aperture_closed_shaping_20261109.md |
| `report/shape_trials/defocus_differentiable_test_plan_20261023.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/defocus_differentiable_test_plan_20261023.md` | 家族『hw_differentiable_phase_opt』共 2 份，现行结论应为 report/slm/differentiable_opt/speedup_before_after_20261116.md |
| `report/shape_trials/direction_amplitude_abba_20261201/panel_dump/20261203T112002Z/summary.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/summary.md` | 家族『panel_state_dump』共 2 份，现行结论应为 report/shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md |
| `report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run6_analysis_v2.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/run6_analysis_v2.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run7_analysis_v2.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/run7_analysis_v2.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/direction_amplitude_abba_20261201/run1/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/direction_amplitude_abba_20261201/run2/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/direction_amplitude_abba_20261201/run3/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/direction_amplitude_abba_20261201/run4/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/direction_amplitude_abba_20261201/run6/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/direction_amplitude_abba_20261201/run7/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/dual_weight_offline_20261215/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『dual_weight_offline』共 3 份，现行结论应为 report/shape_trials/dual_weight_frozen_verify_20261217/README.md |
| `report/shape_trials/dual_weight_offline_20261216/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『dual_weight_offline』共 3 份，现行结论应为 report/shape_trials/dual_weight_frozen_verify_20261217/README.md |
| `report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/forward_baseline_20261210.md` | 家族『eval_forward_prediction_baseline』共 2 份，现行结论应为 report/shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md |
| `report/shape_trials/gs_refine/online_20261010.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/online_20261010.md` | 家族『generate_shape_trial_profiles』共 3 份，现行结论应为 report/shape_trials/gs_refine/gs_issue_live_20261015.md |
| `report/shape_trials/hmws_zernike_probe/hmws_zernike_probe_20261124.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/hmws_zernike_probe_20261124.md` | 家族『probe_optical_path_validity』共 2 份，现行结论应为 report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md |
| `report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/hw_defocus_zernike_20261020.md` | 家族『generate_hw_defocus_zernike』共 3 份，现行结论应为 report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261022.md |
| `report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/hw_defocus_zernike_20261021.md` | 家族『generate_hw_defocus_zernike』共 3 份，现行结论应为 report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261022.md |
| `report/shape_trials/issue235_model_fill_diagnostic_20261117/issue235_model_fill_diagnostic_20261117.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/issue235_model_fill_diagnostic_20261117.md` | 家族『square_1000_model_diagnostic』共 2 份，现行结论应为 report/shape_trials/model_direction_hw_20261117/model_direction_hw_20261117.md |
| `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/model_in_loop_hw_ab_20261021.md` | 家族『model_in_loop_hw_ab』共 2 份，现行结论应为 report/shape_trials/model_in_loop/model_in_loop_record_20261021_172309.md |
| `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/model_in_loop_live_20261014.md` | 家族『generate_shape_trial_profiles』共 3 份，现行结论应为 report/shape_trials/gs_refine/gs_issue_live_20261015.md |
| `report/shape_trials/model_optim_efficiency_20261116/model_optim_efficiency_20261116.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/model_optim_efficiency_20261116.md` | 家族『shape_transition_timing』共 2 份，现行结论应为 report/shape_trials/time_to_target_20261127/recapture_checklist_originfix_20261127.md |
| `report/shape_trials/multishape_capability/capability_rectangle_20261023_191444.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/capability_rectangle_20261023_191444.md` | 家族『generate_capability』共 4 份，现行结论应为 report/shape_trials/multishape_capability/capability_triangle_20261023_191105.md |
| `report/shape_trials/multishape_capability/capability_square_20261023_182153.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/capability_square_20261023_182153.md` | 家族『generate_capability』共 4 份，现行结论应为 report/shape_trials/multishape_capability/capability_triangle_20261023_191105.md |
| `report/shape_trials/multishape_capability/capability_star_20261023_191213.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/capability_star_20261023_191213.md` | 家族『generate_capability』共 4 份，现行结论应为 report/shape_trials/multishape_capability/capability_triangle_20261023_191105.md |
| `report/shape_trials/physical_refine/fit_compare_m3_20261118.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/fit_compare_m3_20261118.md` | 家族『compare_transfer_fit_runs』共 3 份，现行结论应为 report/shape_trials/physical_refine/fit_compare_m3_z21_20261118.md |
| `report/shape_trials/physical_refine/fit_compare_m3_z11_vs_z21_20261118.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/fit_compare_m3_z11_vs_z21_20261118.md` | 家族『compare_transfer_fit_runs』共 3 份，现行结论应为 report/shape_trials/physical_refine/fit_compare_m3_z21_20261118.md |
| `report/shape_trials/physical_refine/target_shape_ccd_acceptance_plan_20261118.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/target_shape_ccd_acceptance_plan_20261118.md` | 家族『validate_transfer_shapes_hardware』共 2 份，现行结论应为 report/dev_history/issue_validity_verdict_20261119.md |
| `report/shape_trials/pinn_sim2f_pupil_gate_offline_20261220/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『pinn_sim2f_pupil_gate_offline』共 2 份，现行结论应为 report/shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md |
| `report/shape_trials/pupil_b_calibration_20261203/in_experiment_20261203.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/in_experiment_20261203.md` | 家族『model_in_loop_hw_runbook』共 3 份，现行结论应为 report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.md |
| `report/shape_trials/pupil_b_calibration_20261203/planning_20261203.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/planning_20261203.md` | 家族『model_in_loop_hw_runbook』共 3 份，现行结论应为 report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.md |
| `report/shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/attribution_20261204.md` | 家族『attrib_ee_mismatch』共 2 份，现行结论应为 report/shape_trials/pupil_b_shortloop_20261203/ee_mismatch_attribution_20261209.md |
| `report/shape_trials/pupil_knife_v3_capture_20261216_retry/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『hwverify_pupil_knife_v3_device_ready』共 2 份，现行结论应为 report/shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md |
| `report/shape_trials/readds_investigation_20261215/README.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/README.md` | 家族『panel_double_read_gate』共 2 份，现行结论应为 report/shape_trials/pupil_knife_v3_capture_20261216/README.md |
| `report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/run8_e1e2e3_20261207/binned_decimate/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/amplitude_abba_analysis.md` | 家族『direction_amplitude_abba_analysis』共 12 份，现行结论应为 report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md |
| `report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126_tables.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/s1e_arm_p_20261126_tables.md` | 家族『s1e_same_bytes_probe_judge』共 3 份，现行结论应为 report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127_tables.md |
| `report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126_tables.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/s1e_same_bytes_probe_20261126_tables.md` | 家族『s1e_same_bytes_probe_judge』共 3 份，现行结论应为 report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127_tables.md |
| `report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/s1f_jitter_attribution_judgment_tables.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/s1f_jitter_attribution_judgment_tables.md` | 家族『s1f_jitter_attribution_judge』共 2 份，现行结论应为 report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_judgment_tables.md |
| `report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261022.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/sim_vs_hw_20261022.md` | 家族『compare_sim_vs_hw』共 5 份，现行结论应为 report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md |
| `report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261023.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/sim_vs_hw_20261023.md` | 家族『compare_sim_vs_hw』共 5 份，现行结论应为 report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md |
| `report/shape_trials/sim_vs_hw/compare_v1_v2_20261023.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/compare_v1_v2_20261023.md` | 家族『compare_sim_vs_hw』共 5 份，现行结论应为 report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md |
| `report/shape_trials/sim_vs_hw/sim_vs_hw_20261022.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/sim_vs_hw_20261022.md` | 家族『compare_sim_vs_hw』共 5 份，现行结论应为 report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md |
| `report/shape_trials/target_phase_direction_20261210/target_phase_direction_20261210.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/target_phase_direction_20261210.md` | 家族『target_phase_direction』共 2 份，现行结论应为 report/shape_trials/target_phase_direction_v2_20261210/target_phase_direction_v2_20261210.md |
| `report/turbulence_shaping/matrix_20261121/heuristic_cn21e-14/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/heuristic_cn22e-12/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/heuristic_cn22e-13/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/spgd_cn21e-14/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/spgd_cn22e-12/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/spgd_cn22e-13/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/square_cn21e-14/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/square_cn22e-12/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261121/square_cn22e-13/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn21e-14/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn22e-12/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn22e-13/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261126_m5b/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn21e-14/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn22e-12/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |
| `report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn22e-13/report.md` | `MERGE_TIMELINE` | `report/turbulence_shaping/_superseded/report.md` | 家族『run_turb_shaping_matrix』共 18 份，现行结论应为 report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md |

<details><summary>现行报告清单（不动）</summary>

- `report/adaptive-optics/slm_flatness_20261224/README.md`  ← `scripts/slm/generate_slm_flatness_report_20261224.py`
- `report/beam-shaping/logs/daily/jepa_sim_audit_20261217.md`  ← `scripts/slm/physical_fidelity_20261214/audit.py`
- `report/benchmarks/device_less_full/beam_shaping_benchmark_metrics.md`  ← `scripts/slm/generate_beam_shaping_benchmark_report.py`
- `report/benchmarks/device_less_full/gif/gs_circle/gs_circle_metrics.md`  ← `scripts/slm/generate_beam_shaping_benchmark_report.py`
- `report/benchmarks/device_less_full/gif/gs_gaussian/gs_gaussian_metrics.md`  ← `scripts/slm/generate_beam_shaping_benchmark_report.py`
- `report/benchmarks/device_less_full/gif/gs_square/gs_square_metrics.md`  ← `scripts/slm/generate_beam_shaping_benchmark_report.py`
- `report/benchmarks/device_less_full/gif/spgd-sim_circle/spgd-sim_circle_metrics.md`  ← `scripts/slm/generate_beam_shaping_benchmark_report.py`
- `report/benchmarks/device_less_full/gif/spgd-sim_gaussian/spgd-sim_gaussian_metrics.md`  ← `scripts/slm/generate_beam_shaping_benchmark_report.py`
- `report/benchmarks/device_less_full/gif/spgd-sim_square/spgd-sim_square_metrics.md`  ← `scripts/slm/generate_beam_shaping_benchmark_report.py`
- `report/centroid_test_visualization/centroid_test_visualization/centroid_test_report.md`  ← `scripts/slm/generate_centroid_test_visualization.py`
- `report/centroid_test_visualization/centroid_test_visualization/centroid_test_report_duplicate_run.md`  ← `scripts/slm/generate_centroid_test_visualization.py`
- `report/dev_history/issue_validity_verdict_20261119.md`  ← `scripts/slm/validate_transfer_shapes_hardware.py`
- `report/diff_beam/diff_beam_frame_analysis/README.md`  ← `scripts/slm/diff_beam_frame_analysis.py`
- `report/fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md`  ← `scripts/slm/generate_fouriergsnet_pipeline_report.py`
- `report/fouriergsnet_pipeline/offline_training/report.md`  ← `scripts/slm/generate_gsnet_offline_report.py`
- `report/fouriergsnet_sim/fouriergsnet_sim_report/report.md`  ← `scripts/slm/generate_fouriergsnet_sim_report.py`
- `report/shape_trials/ab_236_maskcv_20261209/ab_236_maskcv_20261209.md`  ← `scripts/slm/ab_236_maskcv_20261209/ab_run.py`
- `report/shape_trials/airy_scale_20261201/airy_shape_20261201.md`  ← `scripts/slm/airy_scale_probe_20261201.py`
- `report/shape_trials/aperture_closed_20261109/aperture_closed_shaping_20261109.md`  ← `scripts/slm/diffopt_efficiency_probe_20261108.py`
- `report/shape_trials/axial_move_sim/axial_move_sim_20261029.md`  ← `scripts/slm/generate_axial_move_sim_report.py`
- `report/shape_trials/axial_plane/axial_plane_20261026.md`  ← `scripts/slm/generate_axial_plane_report.py`
- `report/shape_trials/blackbox_path/sim_units_20261029.md`  ← `scripts/slm/simulate_transfer_units_20261029.py`
- `report/shape_trials/c0_paired_baseline_20261130/c0_paired_baseline.md`  ← `scripts/slm/paired_baseline_comparison_20261130.py`
- `report/shape_trials/closed_loop_gain_attribution_20261208/summary.md`  ← `scripts/slm/closed_loop_gain_attribution_20261208.py`
- `report/shape_trials/closed_loop_gain_calibration_20261130/gain_calibration.md`  ← `scripts/slm/closed_loop_gain_calibration_20261130.py`
- `report/shape_trials/closed_loop_speed_tsne_20261125/closed_loop_speed_analysis_20261125.md`  ← `scripts/slm/visualize_closed_loop_tsne_20261125.py`
- `report/shape_trials/crosstalk_20261128/summary.md`  ← `scripts/slm/crosstalk_analysis_20261128.py`
- `report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md`  ← `scripts/slm/daheng_first_frame_timeout_evidence_20261208.py`
- `report/shape_trials/daheng_probe_p0p4_20261208/daheng_probe_p0p4_20261208.md`  ← `scripts/slm/daheng_probe_p0p4_20261208.py`
- `report/shape_trials/daheng_trigger_causality_20261208/daheng_trigger_causality_20261208.md`  ← `scripts/slm/daheng_trigger_causality_20261208.py`
- `report/shape_trials/defocus_differentiable/defocus_differentiable_20261023.md`  ← `scripts/slm/generate_defocus_differentiable_report.py`
- `report/shape_trials/defocus_differentiable/defocus_differentiable_20261023_r2.md`  ← `scripts/slm/generate_recalibration_report.py`
- `report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.md`  ← `scripts/slm/direction_abba_analysis_20261201.py`
- `report/shape_trials/direction_amplitude_abba_20261201/frame_judgement_20261203/judgement_report_20261203.md`  ← `scripts/slm/frame_judgement_20261203.py`
- `report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md`  ← `scripts/slm/probe_optical_path_validity.py`
- `report/shape_trials/dual_weight_frozen_verify_20261217/README.md`  ← `scripts/slm/dual_weight_offline_20261215.py`
- `report/shape_trials/efficiency_match_overlap_recompute_20261130/window_table.md`  ← `scripts/slm/efficiency_match_overlap_recompute_20261130.py`
- `report/shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md`  ← `scripts/slm/eval_forward_prediction_baseline_20261210.py`
- `report/shape_trials/forward_model_review_20261201/artifacts/e3_model_compare_offline_20261202.md`  ← `scripts/slm/e3_model_compare_offline_20261202.py`
- `report/shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md`  ← `scripts/slm/validate_forward_recalib_20261210.py`
- `report/shape_trials/g3_interpolation_20261128/summary.md`  ← `scripts/slm/g3_interpolation_audit_20261128.py`
- `report/shape_trials/gated_recurrent_20261107/gated_recurrent_20261107.md`  ← `scripts/slm/generate_gated_recurrent_report_20261107.py`
- `report/shape_trials/gs_defocus_sim/gs_defocus_sim_20261019.md`  ← `scripts/slm/generate_gs_defocus_sim_report.py`
- `report/shape_trials/gs_golden_reference/gs_golden_reference.md`  ← `scripts/slm/generate_gs_golden_reference.py`
- `report/shape_trials/gs_refine/gs_issue_live_20261015.md`  ← `scripts/slm/generate_shape_trial_profiles.py`
- `report/shape_trials/gs_refine_fwdmodel/gs_refine_fwdmodel_calibration.md`  ← `scripts/slm/generate_gs_refine_fwdmodel_report.py`
- `report/shape_trials/gs_refine_zernike/gs_refine_zernike_uniformity.md`  ← `scripts/slm/generate_gs_refine_zernike_report.py`
- `report/shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.md`  ← `scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py`
- `report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261022.md`  ← `scripts/slm/generate_hw_defocus_zernike_report.py`
- `report/shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md`  ← `scripts/slm/generate_hw_gs_square_scans_report.py`
- `report/shape_trials/hw_window_20261130_direction_freeze/route/axis_route_assert.md`  ← `scripts/slm/hw_window_20261130_axis_route_assert.py`
- `report/shape_trials/hw_window_20261130_direction_freeze/verdict/direction_verdict.md`  ← `scripts/slm/hw_window_20261130_direction_verdict.py`
- `report/shape_trials/issue235_model_fill_diagnostic_20261117/summary.md`  ← `scripts/slm/issue235_model_fill_diagnostic_20261117.py`
- `report/shape_trials/joint_refit_20261128/summary.md`  ← `scripts/slm/joint_refit_20261128.py`
- `report/shape_trials/loss_compare_20261107/loss_compare_20261107.md`  ← `scripts/slm/generate_loss_compare_report_20261107.py`
- `report/shape_trials/magnification_alignment_20261128/summary.md`  ← `scripts/slm/magnification_alignment_audit_20261128.py`
- `report/shape_trials/model_direction_hw_20261117/model_direction_hw_20261117.md`  ← `scripts/slm/square_1000_model_diagnostic_20261030.py`
- `report/shape_trials/model_in_loop/model_in_loop_record_20261021_172309.md`  ← `scripts/slm/model_in_loop_hw_ab.py`
- `report/shape_trials/multishape1200/multishape1200_20261027.md`  ← `scripts/slm/generate_multishape1200_report.py`
- `report/shape_trials/multishape_capability/capability_triangle_20261023_191105.md`  ← `scripts/slm/generate_capability_report.py`
- `report/shape_trials/multishape_capability/shape_comparison_20261023.md`  ← `scripts/slm/summarize_multishape_capability.py`
- `report/shape_trials/offline_sota_bench_20261210/README.md`  ← `scripts/slm/offline_sota_bench_20261210.py`
- `report/shape_trials/online_recal_efficiency/online_recal_efficiency.md`  ← `scripts/slm/generate_online_recal_efficiency_report.py`
- `report/shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md`  ← `scripts/slm/panel_state_dump_20261128.py`
- `report/shape_trials/physical_fidelity_audit_20261214/README.md`  ← `scripts/slm/physical_fidelity_20261214/audit.py`
- `report/shape_trials/physical_refine/fit_compare_m3_z21_20261118.md`  ← `scripts/slm/compare_transfer_fit_runs.py`
- `report/shape_trials/pinn_onsite_adapter_20261220/README.md`  ← `scripts/slm/pinn_onsite_adapter_20261220.py`
- `report/shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md`  ← `scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`
- `report/shape_trials/pinn_upstream_repro_20261216/README.md`  ← `scripts/slm/pinn_upstream_repro_20261216.py`
- `report/shape_trials/pupil_b_shortloop_20261203/ee_mismatch_attribution_20261209.md`  ← `scripts/slm/attrib_ee_mismatch_20261204.py`
- `report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.md`  ← `scripts/slm/model_in_loop_hw_runbook.py`
- `report/shape_trials/pupil_knife_r1_diagnosis_20261215/README.md`  ← `scripts/slm/knife_r1_diagnose_20261215.py`
- `report/shape_trials/pupil_knife_v3_capture_20261216/README.md`  ← `scripts/slm/panel_double_read_gate_20261204.py`
- `report/shape_trials/pupil_knife_v3_design_20261215/README.md`  ← `scripts/slm/hwverify_pupil_knife_v3_20261215.py`
- `report/shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md`  ← `scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py`
- `report/shape_trials/pupil_pair_20261221/README.md`  ← `scripts/slm/pupil_pair_20261221.py`
- `report/shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md`  ← `scripts/slm/sampling_convergence_audit_20261218.py`
- `report/shape_trials/r2_r3_contract_20261218/r2_r3_contract_20261218.md`  ← `scripts/slm/forward_obs_eq_coordinate_contract_20261218.py`
- `report/shape_trials/r5_psf_criteria_design_20261218/r5_psf_criteria_design_20261218.md`  ← `scripts/slm/r5_psf_criteria_design_20261218.py`
- `report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md`  ← `scripts/slm/direction_amplitude_abba_analysis_20261201.py`
- `report/shape_trials/s1_offline_judge_20261127/judgment.md`  ← `scripts/slm/judge_s1_criteria_offline_20261127.py`
- `report/shape_trials/s1b_20261209/s1b_report_20261209.md`  ← `scripts/slm/hwverify_s1b_discriminators_20261209.py`
- `report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127_tables.md`  ← `scripts/slm/s1e_same_bytes_probe_judge_20261126.py`
- `report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_d5_20261126_tables.md`  ← `scripts/slm/s1e_arm_p_d5_judge_20261126.py`
- `report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_judgment_tables.md`  ← `scripts/slm/s1f_jitter_attribution_judge_20261127.py`
- `report/shape_trials/shape_transition/shape_transition_timing_20261107.md`  ← `scripts/slm/generate_shape_transition_report_20261107.py`
- `report/shape_trials/sim_pretrain_transfer/sim_pretrain_transfer_20261024.md`  ← `scripts/slm/generate_sim_pretrain_transfer_report.py`
- `report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md`  ← `scripts/slm/compare_sim_vs_hw.py`
- `report/shape_trials/single_mode_response_ratio_20261130/response_ratio.md`  ← `scripts/slm/single_mode_response_ratio_20261130.py`
- `report/shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md`  ← `scripts/slm/spgd_drift_cancel_loop.py`
- `report/shape_trials/square1200/square1200_20261026.md`  ← `scripts/slm/generate_square1200_report.py`
- `report/shape_trials/square1200_exploration/exploration_20261026.md`  ← `scripts/slm/generate_square1200_exploration_report.py`
- `report/shape_trials/stepC_closed_loop_acceptance_20261203.md`  ← `scripts/slm/continuous_shaping_run_20261128.py`
- `report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md`  ← `scripts/slm/target_phase_bench_capture_20261209.py`
- `report/shape_trials/target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md`  ← `scripts/slm/target_phase_bench_verify_20261210.py`
- `report/shape_trials/target_phase_direction_v2_20261210/target_phase_direction_v2_20261210.md`  ← `scripts/slm/target_phase_direction_v2_20261210.py`
- `report/shape_trials/target_phase_existing_analysis_20261215/README.md`  ← `scripts/slm/target_phase_existing_analysis_20261215.py`
- `report/shape_trials/target_phase_inversion_20261210/target_phase_inversion_20261210.md`  ← `scripts/slm/target_phase_inversion_20261210.py`
- `report/shape_trials/target_phase_origin_inversion_20261211/README.md`  ← `scripts/slm/target_phase_inversion_origin_20261211.py`
- `report/shape_trials/target_phase_robustness_scan_20261211/README.md`  ← `scripts/slm/target_phase_inversion_20261210_bench_plates.py`
- `report/shape_trials/time_to_target_20261127/recapture_checklist_originfix_20261127.md`  ← `scripts/slm/shape_transition_timing_20261106.py`
- `report/shape_trials/transfer_online_params/transfer_online_params_20261121.md`  ← `scripts/slm/visualize_transfer_online_params.py`
- `report/shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.md`  ← `scripts/slm/phase_b_adjudicate_20261209.py`
- `report/shape_trials/transfer_square1200/transfer_square1200_20261027.md`  ← `scripts/slm/generate_transfer_square1200_report.py`
- `report/shape_trials/transfer_twin_snapshot_demo_20261127/report.md`  ← `scripts/slm/run_transfer_twin_snapshot_demo.py`
- `report/shape_trials/tri_plane_20261027/tri_plane_20261027.md`  ← `scripts/slm/generate_tri_plane_report.py`
- `report/simulation/bench_twin/bench_twin_fidelity_20261021.md`  ← `scripts/slm/generate_bench_twin_report.py`
- `report/simulation/sim_credibility/sim_credibility_20261030.md`  ← `scripts/slm/render_sim_credibility_report.py`
- `report/slm/bench_probe/report.md`  ← `scripts/slm/generate_bench_probe_report.py`
- `report/slm/differentiable_opt/artifacts/fidelity_ladder_20261116/ladder_summary.md`  ← `scripts/slm/hw_forward_model_fidelity_ladder.py`
- `report/slm/differentiable_opt/artifacts/fwdmodel_fit_20261116/fwdmodel_fit.md`  ← `scripts/slm/analyze_fwdmodel_fit.py`
- `report/slm/differentiable_opt/artifacts/fwdmodel_fit_20261117/fwdmodel_fit_20261117.md`  ← `scripts/slm/analyze_fwdmodel_fit_20261117.py`
- `report/slm/differentiable_opt/artifacts/lr_sweep_20261116/lr_sweep.md`  ← `scripts/slm/sweep_differentiable_lr.py`
- `report/slm/differentiable_opt/artifacts/model_hw_fidelity_20261116/model_hw_fidelity.md`  ← `scripts/slm/analyze_model_hw_fidelity.py`
- `report/slm/differentiable_opt/artifacts/stepb_optimizer_lr_20261116/stepb_optimizer_lr.md`  ← `scripts/slm/sweep_stepb_optimizer_lr.py`
- `report/slm/differentiable_opt/differentiable_opt_animation_20261022.md`  ← `scripts/slm/render_differentiable_opt_animation.py`
- `report/slm/differentiable_opt/differentiable_opt_report.md`  ← `scripts/slm/hw_differentiable_phase_opt.py`
- `report/slm/differentiable_opt/focus_gate_verification_20261022.md`  ← `scripts/slm/hw_focus_gate_verification.py`
- `report/slm/differentiable_opt/speedup_before_after_20261116.md`  ← `scripts/slm/hw_differentiable_phase_opt.py`
- `report/slm/diffraction_efficiency/hw_blaze_20261023/report.md`  ← `scripts/slm/gen_diffraction_efficiency_hw_report.py`
- `report/slm/diffraction_efficiency/sim_nonideality_20261022.md`  ← `scripts/slm/generate_diffraction_efficiency_sim_report.py`
- `report/slm/focus_plane_report/focus_plane_20261019.md`  ← `scripts/slm/generate_focus_plane_report.py`
- `report/slm/gs_control_1000px/report.md`  ← `scripts/slm/generate_gs_control_report.py`
- `report/slm/model_in_loop_hw_runbook/model_in_loop_bench_calibration.md`  ← `scripts/slm/model_in_loop_hw_runbook.py`
- `report/slm/pib_exit_safety/pib_exit_safety_20261025.md`  ← `scripts/slm/generate_pib_exit_safety_report.py`
- `report/slm_pib_bench/explore_delta/delta_scan.md`  ← `scripts/slm/explore_delta.py`
- `report/slm_pib_bench/explore_delta/delta_scan_large.md`  ← `scripts/slm/explore_delta.py`
- `report/slm_pib_bench/explore_delta/delta_scan_small.md`  ← `scripts/slm/explore_delta.py`
- `report/slm_pib_bench/pib_bench_report/EXPERIMENT_REPORT.md`  ← `scripts/slm/generate_pib_bench_report.py`
- `report/slm_pib_bench/pib_bench_report/report.md`  ← `scripts/slm/generate_pib_bench_report.py`
- `report/slm_pib_heuristic_hw/measure_shape_sensitivity/sensitivity.md`  ← `scripts/slm/measure_shape_sensitivity.py`
- `report/slm_pib_heuristic_hw/slm_pib_heuristic_hw_report/report.md`  ← `scripts/slm/generate_slm_pib_heuristic_hw_report.py`
- `report/slm_pib_online/shape_objective_comparison/objective_comparison.md`  ← `scripts/slm/generate_shape_objective_comparison.py`
- `report/slm_pib_online/slm_pib_online_report/report.md`  ← `scripts/slm/generate_slm_pib_online_report.py`
- `report/slm_pib_shape_50px/slm_pib_sim_report/report.md`  ← `scripts/slm/generate_slm_pib_sim_report.py`
- `report/slm_pib_sim/slm_pib_sim_report/report.md`  ← `scripts/slm/generate_slm_pib_sim_report.py`
- `report/slm_shaping_sim/slm_shaping_sim_report/report.md`  ← `scripts/slm/generate_slm_shaping_sim_report.py`
- `report/slm_zernike_shaping/slm_zernike_shaping_report/report.md`  ← `scripts/slm/generate_slm_zernike_shaping_report.py`
- `report/strehl_benchmark/strehl_benchmark_report/report.md`  ← `scripts/slm/generate_strehl_benchmark_report.py`
- `report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md`  ← `scripts/slm/run_turb_shaping_matrix.py`

</details>

### Zernike 基准脚本

- 条目 7（现行 5，需处置 2）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/slm/daily/daily_2026-09-15.md` | `FILL_PROVENANCE` | `report/slm/daily/daily_2026-09-15.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/slm/daily/daily_2026-09-16.md` | `FILL_PROVENANCE` | `report/slm/daily/daily_2026-09-16.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

<details><summary>现行报告清单（不动）</summary>

- `report/slm/zernike_linearity/linearity.md`  ← `scripts/zernike_bench/generate_zernike_linearity_report.py`
- `report/slm/zernike_response_matrix_report/report.md`  ← `scripts/zernike_bench/generate_zernike_response_matrix_report.py`
- `report/slm/zernike_response_matrix_report/report3.md`  ← `scripts/zernike_bench/generate_zernike_response_matrix_report.py`
- `report/slm/zernike_wfs_report/report.md`  ← `scripts/zernike_bench/generate_zernike_wfs_report.py`
- `report/zernike_farfield_sim/zernike_farfield_sim_report/report.md`  ← `scripts/zernike_bench/generate_zernike_farfield_sim_report.py`

</details>

### src/ao_shaping

- 条目 29（现行 11，需处置 18）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/dev_history/historical_measured_shape_metrics_reanalysis_20261119.md` | `WRAP_FLAT` | `report/dev_history/historical_measured_shape_metrics_reanalysis_20261119_20261119/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/dev_history/refit_acceleration_profile_20261128.md` | `WRAP_FLAT` | `report/dev_history/refit_acceleration_profile_20261128_20261128/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/fouriergsnet_pipeline/hardware_run_20261001.md` | `WRAP_FLAT` | `report/fouriergsnet_pipeline/hardware_run_20261001_20261001/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/candidate_parallelism_20261117.md` | `WRAP_FLAT` | `report/shape_trials/candidate_parallelism_20261117_20261117/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/debug_weights_real_verification_20261121.md` | `WRAP_FLAT` | `report/shape_trials/debug_weights_real_verification_20261121_20261121/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/mosquito_tracker_dynamic_gate_ABC_20261218.md` | `WRAP_FLAT` | `report/shape_trials/mosquito_tracker_dynamic_gate_ABC_20261218_20261218/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/blackbox_path/planning_20261029.md` | `FILL_PROVENANCE` | `report/shape_trials/blackbox_path/planning_20261029.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/dual_optimization/experiment_plan_20261027.md` | `FILL_PROVENANCE` | `report/shape_trials/dual_optimization/experiment_plan_20261027.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/model_in_loop_live_20261015.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/model_in_loop_live_20261015.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md` | `FILL_PROVENANCE` | `report/shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/multishape_scale/next_round_20261029.md` | `FILL_PROVENANCE` | `report/shape_trials/multishape_scale/next_round_20261029.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/shape_trials/no_gs_ccd_moved/live_20261027.md` | `FILL_PROVENANCE` | `report/shape_trials/no_gs_ccd_moved/live_20261027.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/dev_history/closed_loop_offline_analysis_20261128.md` | `MERGE_TIMELINE` | `report/dev_history/_superseded/closed_loop_offline_analysis_20261128.md` | 家族『closed_loop』共 3 份，现行结论应为 report/dev_history/closed_loop_r02_regression_attribution_20261128.md |
| `report/shape_trials/gui_closed_loop_energy_efficiency_20261125.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/gui_closed_loop_energy_efficiency_20261125.md` | 家族『closed_loop』共 3 份，现行结论应为 report/dev_history/closed_loop_r02_regression_attribution_20261128.md |
| `report/shape_trials/multishape_scale/multishape_scale_analysis_20261028.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/multishape_scale_analysis_20261028.md` | 家族『transfer_shapes_runner』共 5 份，现行结论应为 report/shape_trials/multishape_scale/live_20261029_device_session.md |
| `report/shape_trials/multishape_scale/multishape_scale_live_20261028.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/multishape_scale_live_20261028.md` | 家族『transfer_shapes_runner』共 5 份，现行结论应为 report/shape_trials/multishape_scale/live_20261029_device_session.md |
| `report/shape_trials/multishape_scale/multishape_scale_planning_20261028.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/multishape_scale_planning_20261028.md` | 家族『transfer_shapes_runner』共 5 份，现行结论应为 report/shape_trials/multishape_scale/live_20261029_device_session.md |
| `report/shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/multishape_scale_wallclock_20261028.md` | 家族『transfer_shapes_runner』共 5 份，现行结论应为 report/shape_trials/multishape_scale/live_20261029_device_session.md |

<details><summary>现行报告清单（不动）</summary>

- `report/beam-shaping/logs/daily/closed_loop_literature_20261014.md`  ← `src/ao_shaping/optimizer/wf/closed_loop.py`
- `report/beam-shaping/logs/daily/jepa_task_a_baseline_note_20261217.md`  ← `src/ao_shaping/algorithm/base.py`
- `report/beam-shaping/logs/daily/movable_light_20261128.md`  ← `src/ao_shaping/tools/slm/calibration/diffraction_efficiency/movable_light.py`
- `report/beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md`  ← `src/ao_shaping/optimizer/wf/closed_loop.py`
- `report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md`  ← `src/ao_shaping/optimizer/wf/closed_loop.py`
- `report/beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md`  ← `src/ao_shaping/optimizer/wf/closed_loop.py`
- `report/beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md`  ← `src/ao_shaping/tools/slm/phase_speed/measure.py`
- `report/dev_history/closed_loop_r02_regression_attribution_20261128.md`  ← `src/ao_shaping/optimizer/wf/closed_loop.py`
- `report/device-calibration/logs/archive/nuisance_prereg_20261208.md`  ← `src/ao_shaping/gui/mosquito_tracker/ui.py`
- `report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md`  ← `src/ao_shaping/tools/slm/phase_speed/measure.py`
- `report/shape_trials/multishape_scale/live_20261029_device_session.md`  ← `src/ao_shaping/runners/slm/transfer_shapes_runner.py`

</details>

### src/ml

- 条目 16（现行 13，需处置 3）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/slm/bench/bench_calibration_20261001.md` | `FILL_PROVENANCE` | `report/slm/bench/bench_calibration_20261001.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/dev_history/train_split_forward_model_refit_20261203.md` | `MERGE_TIMELINE` | `report/dev_history/_superseded/train_split_forward_model_refit_20261203.md` | 家族『forward_model』共 2 份，现行结论应为 report/shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md |
| `report/shape_trials/model_in_loop/uncertainty_probe_hw_20261016.md` | `MERGE_TIMELINE` | `report/shape_trials/_superseded/uncertainty_probe_hw_20261016.md` | 家族『probe』共 2 份，现行结论应为 report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126.md |

<details><summary>现行报告清单（不动）</summary>

- `report/adaptive-optics/logs/daily/20261224_slm_flatness_loop.md`  ← `src/ml/sim2f/loop.py`
- `report/adaptive-optics/logs/daily/20261226_slm_flatness_loop.md`  ← `src/ml/sim2f/loop.py`
- `report/beam-shaping/logs/plans/forward_model_physics_audit_20261217.md`  ← `src/ml/zernike/forward_model.py`
- `report/beam-shaping/logs/plans/issue265_target_phase_bench_evidence_20261209.md`  ← `src/ml/sim2f/bench.py`
- `report/beam-shaping/logs/plans/issue265_target_phase_bench_verify_20261210.md`  ← `src/ml/sim2f/bench.py`
- `report/beam-shaping/logs/plans/issue270_bench_evidence_note_20261218.md`  ← `src/ml/sim2f/bench.py`
- `report/beam-shaping/logs/plans/issue270_recover_phase_bench_frozen_supplement_20261220.md`  ← `src/ml/sim2f/bench.py`
- `report/beam-shaping/logs/plans/pupil_remeasure_d2_bench_plan_20261220.md`  ← `src/ml/sim2f/bench.py`
- `report/device-calibration/logs/archive/hw_window_20261121b_issue247_prereg.md`  ← `src/ml/sim2f/window.py`
- `report/device-calibration/logs/archive/hw_window_20261123_efficiency_match_prereg.md`  ← `src/ml/sim2f/window.py`
- `report/device-calibration/logs/archive/hw_window_20261123_issue247_waveform_prereg.md`  ← `src/ml/sim2f/window.py`
- `report/shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md`  ← `src/ml/zernike/forward_model.py`
- `report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126.md`  ← `src/ml/jepa/probe.py`

</details>

### tests/ao_shaping

- 条目 5（现行 1，需处置 4）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/hardware_checks/daheng_camera_ae_trigger_fix_20261204.md` | `WRAP_FLAT` | `report/hardware_checks/daheng_camera_ae_trigger_fix_20261204_20261204/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/hardware_checks/dual_spot_fsm_camera_ops_20261203.md` | `WRAP_FLAT` | `report/hardware_checks/dual_spot_fsm_camera_ops_20261203_20261203/README.md` | 平铺在主题根，违反 report/AGENTS.md §2.0「一份报告 = 一个子目录」 |
| `report/shape_trials/zernike_probe_sim/zernike_probe_sim_20261105.md` | `FILL_PROVENANCE` | `report/shape_trials/zernike_probe_sim/zernike_probe_sim_20261105.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |
| `report/sim2f_bench/issue272_effect_20261222/README.md` | `FILL_PROVENANCE` | `report/sim2f_bench/issue272_effect_20261222/README.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

<details><summary>现行报告清单（不动）</summary>

- `report/miicam_auto_exposure/miicam_auto_exposure_probe/report.md`  ← `tests/ao_shaping/drivers/ccd/test_miicam_auto_exposure_report.py`

</details>

### ()

- 条目 4（现行 0，需处置 4）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/shape_trials/dynamic_feedback_factorial_20261231/artifacts/` | `DROP_EMPTY` | `—` | 空目录 |
| `report/shape_trials/dynamic_feedback_factorial_20261231/figures/` | `DROP_EMPTY` | `—` | 空目录 |
| `report/slm_pib_online/measure_shape_sensitivity/` | `DROP_EMPTY` | `—` | 空目录 |
| `report/slm_pib_online_hw/shape_objective_comparison/` | `DROP_EMPTY` | `—` | 空目录 |

### 手工撰写 / 溯源缺口

- 条目 2（现行 1，需处置 1）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/sim2f_bench/alignment_20261027/report.md` | `FILL_PROVENANCE` | `report/sim2f_bench/alignment_20261027/report.md` | 已登记但 script 为空：无法从报告追到设备任务启动脚本 |

<details><summary>现行报告清单（不动）</summary>

- `report/beam-shaping/logs/daily/相差光路多方案整形对比实验方案_v1.0.md`  ← `手工撰写`

</details>

### (设备原始数据)

- 条目 13（现行 0，需处置 13）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203/` | `RELOCATE_RAW` | `data/debug/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203/` | 6 个设备原始文件、11.5 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203_batch1/` | `RELOCATE_RAW` | `data/debug/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203_batch1/` | 6 个设备原始文件、11.7 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203_batch2/` | `RELOCATE_RAW` | `data/debug/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203_batch2/` | 6 个设备原始文件、12.0 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203_batch3/` | `RELOCATE_RAW` | `data/debug/shape_trials/direction_amplitude_abba_20261201/flat_stability_20261203_batch3/` | 6 个设备原始文件、11.8 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/direction_amplitude_abba_20261201/run1_dark/` | `RELOCATE_RAW` | `data/debug/shape_trials/direction_amplitude_abba_20261201/run1_dark/` | 4 个设备原始文件、55.4 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/direction_amplitude_abba_20261201/run5/` | `RELOCATE_RAW` | `data/debug/shape_trials/direction_amplitude_abba_20261201/run5/` | 10 个设备原始文件、142.8 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/fov_generalization/artifacts/` | `RELOCATE_RAW` | `data/debug/shape_trials/fov_generalization/artifacts/` | 1 个设备原始文件、2.8 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/jepa_offline_supplement_20261219/weights/` | `RELOCATE_RAW` | `data/debug/shape_trials/jepa_offline_supplement_20261219/weights/` | 5 个设备原始文件、181.1 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/local_forward/artifacts/` | `RELOCATE_RAW` | `data/debug/shape_trials/local_forward/artifacts/` | 8 个设备原始文件、4.2 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/mask_closed_loop/artifacts/` | `RELOCATE_RAW` | `data/debug/shape_trials/mask_closed_loop/artifacts/` | 49 个设备原始文件、3.2 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/physical_refine/gaussian_refit_prediction_20261119.npz/` | `RELOCATE_RAW` | `data/debug/shape_trials/physical_refine/gaussian_refit_prediction_20261119.npz/` | 1 个设备原始文件、10.8 MB，无报告同住：应迁 data/debug/ |
| `report/shape_trials/physical_refine/residual_operator_m3_iter17.pt/` | `RELOCATE_RAW` | `data/debug/shape_trials/physical_refine/residual_operator_m3_iter17.pt/` | 1 个设备原始文件、1.1 MB，无报告同住：应迁 data/debug/ |
| `report/slm/pib_exit_safety/artifacts/` | `RELOCATE_RAW` | `data/debug/slm/pib_exit_safety/artifacts/` | 49 个设备原始文件、11.4 MB，无报告同住：应迁 data/debug/ |

### (资产)

- 条目 108（现行 0，需处置 108）

| 现路径 | 动作 | 建议目标 | 依据 |
|---|---|---|---|
| `report/beam-shaping/logs/daily/shaping_route_model_report_20261212.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/benchmarks/device_less_full/gif/gs_circle/gs_circle_evolution.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/benchmarks/device_less_full/gif/gs_gaussian/gs_gaussian_evolution.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/benchmarks/device_less_full/gif/gs_square/gs_square_evolution.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/benchmarks/device_less_full/gif/spgd-sim_circle/spgd-sim_circle_evolution.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/benchmarks/device_less_full/gif/spgd-sim_gaussian/spgd-sim_gaussian_evolution.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/benchmarks/device_less_full/gif/spgd-sim_square/spgd-sim_square_evolution.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__defocus__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__defocus__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__defocus__off_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__defocus__off_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__defocus__slow_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__defocus__slow_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__mixed__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__mixed__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__mixed__off_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__mixed__off_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__mixed__slow_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__mixed__slow_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__none__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__none__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__none__off_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__none__off_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__none__slow_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/circle__none__slow_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/gaussian__defocus__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/gaussian__defocus__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/gaussian__mixed__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/gaussian__mixed__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/gaussian__none__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/gaussian__none__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/square__defocus__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/square__defocus__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/square__mixed__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/square__mixed__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/square__none__fast_far.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/fouriergsnet_sim/gifs/square__none__fast_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/recorder_161710.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/recorder_161856.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/recorder_163533.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/slm_gsnet_square_pearson_20260929_100158_20260929_100158.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/slm_pib_pearson_20260929_151039_20260929_151039.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/slm_pib_pearson_20260929_160921_20260929_160921.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/slm_pib_pearson_20260929_161417_20260929_161417.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/slm_pib_pearson_20260929_161710_20260929_161710.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/slm_pib_pearson_20260929_161856_20260929_161856.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/pearson_gifs/slm_pib_pearson_20260929_163533_20260929_163533.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/airy_scale_20261201/airy_scale.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/bench_forward_calib_20261208/bench_forward_calib_20261208.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/closed_loop_algorithm_offline_20261208T113203Z/closed_loop_algorithm_offline_20261208.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/cold_start/figures/cold_start_local_continuation_process.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/cold_start/figures/cold_start_plane_formation_process.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/cold_start/figures/cold_start_plane_process.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/cold_start/figures/cold_start_random_formation_process.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/cold_start/figures/cold_start_random_no_abba_process.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/dynamic_closed_loop_shaping_review_20261223/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/forward_model_review_20261201/forward_model_review_20261201.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/hwverify_20261209/hwverify_20261209.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/nuisance_recapture_20261208/c2_vs_run8_diff_attribution.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/physical_fidelity_audit_20261214/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/physical_refine/images/ccd_capture_sequence.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/physical_refine/images/ccd_shape_sequence.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/iter_evolution_circle_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/iter_evolution_square_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/iter_evolution_star_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/iter_evolution_triangle_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/measured_seed_final_circle_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/measured_seed_final_square_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/measured_seed_final_star_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/images/measured_seed_final_triangle_20261128.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pilot_multishape_20261128/pilot_multishape_20261128.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pinn_upstream_repro_20261216/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pkl_visualizations/index.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pupil_b_calibration_20261203/in_experiment_20261203.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pupil_b_calibration_20261203/planning_20261203.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pupil_b_calibration_20261203/post_experiment_20261203.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pupil_b_shortloop_20261203/evidence_20261203.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pupil_b_shortloop_20261203/retest_20261203.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/run7_e1_analysis_20261207/run7_e1_analysis_20261207.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/run8_e1e2e3_deviceverify_20261208/run8_e1e2e3_deviceverify_判读报告.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/s1b_20261209/s1b_report_20261209.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/shaping_conclusion_20261225/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/target_phase_bench_synthesis_20261209/target_phase_bench_synthesis_20261209.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/target_phase_direction_20261210/target_phase_direction_20261210.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/target_phase_direction_v2_20261210/target_phase_direction_v2_20261210.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/target_phase_offzero_20261211/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/target_phase_tool_20261211/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/time_to_target_20261127/figures/lr_farfield_hw.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/time_to_target_20261127/figures/lr_farfield_hw_ts_clock.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/time_to_target_20261127/figures/lr_farfield_hw_ts_elapsed.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/time_to_target_20261127/figures/lr_farfield_hw_ts_fullframe.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/videos/speed_decouple_actual_ccd_20261120.mp4` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/videos/speed_decouple_actual_ccd_20261120_gamma045.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/videos/speed_decouple_actual_ccd_20261120_gamma045.mp4` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/shape_trials/yan2026_phase_retrieval_20261217/README.artifact.html` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/slm_pib_shape_50px/gifs/run0_phase.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/slm_pib_shape_50px/gifs/run0_spot.gif` | `PRUNE_UNREFERENCED` | `—` | 渲染产物未被任何报告引用（可由脚本重建） |
| `report/models_analysis/models_report/tmp_sac_run_curves.png` | `ARCHIVE_STALE` | `—` | 文件名含临时/过期标记 |
| `report/shape_trials/physical_refine/artifacts/calibrate_old_summary.json` | `ARCHIVE_STALE` | `—` | 文件名含临时/过期标记 |
| `report/shape_trials/physical_refine/artifacts/production_analysis_old_summary.json` | `ARCHIVE_STALE` | `—` | 文件名含临时/过期标记 |

## 三、主题目录收敛建议

`report/` 现有 48 个主题目录，实际任务域只有 15 类；下表给每个主题目录按报告数量占优的任务域，建议按占优域合并。

| 主题目录 | 报告条目 | 任务域构成（条目数） | 建议 |
|---|---|---|---|
| `(report 根)` | 2 | .venv/Lib(1); scripts/_common(1) | 归入 `.venv/Lib` |
| `_migration` | 1 | .venv/Lib(1) | 归入 `.venv/Lib` |
| `adaptive-optics` | 8 | conftest.py(4); src/ml(2); .venv/Lib(1); scripts/slm(1) | 归入 `conftest.py` |
| `beam-shaping` | 98 | .venv/Lib(68); conftest.py(13); src/ao_shaping(7); src/ml(6); (无溯源脚本)(1); libs/pinn-shapre(1); main.py(1); scripts/slm(1) | 归入 `.venv/Lib` |
| `benchmarks` | 15 | scripts/slm(7); .venv/Lib(1); scripts/dm(1); scripts/generate_backend_kernels_report.py(1); scripts/generate_dual_spot_fsm_beam_combining_report.py(1); scripts/generate_dual_spot_fsm_centroid_rate_report.py(1); scripts/generate_dual_spot_fsm_pid_methods_report.py(1); scripts/generate_dual_spot_fsm_tuning_report.py(1); scripts/generate_processing_backend_report.py(1) | 归入 `scripts/slm` |
| `centroid_test_visualization` | 2 | scripts/slm(2) | 归入 `scripts/slm` |
| `dev_history` | 14 | .venv/Lib(6); src/ao_shaping(4); scripts/slm(3); src/ml(1) | 归入 `.venv/Lib` |
| `device-calibration` | 38 | .venv/Lib(30); src/ml(3); .tmp/fix.py(2); src/ao_shaping(2); conftest.py(1) | 归入 `.venv/Lib` |
| `diff_beam` | 1 | scripts/slm(1) | 归入 `scripts/slm` |
| `fouriergsnet_pipeline` | 5 | .venv/Lib(2); scripts/slm(2); src/ao_shaping(1) | 归入 `.venv/Lib` |
| `fouriergsnet_sim` | 1 | scripts/slm(1) | 归入 `scripts/slm` |
| `hardware_checks` | 2 | tests/ao_shaping(2) | 归入 `tests/ao_shaping` |
| `hwdataset_corpus` | 1 | scripts/ml(1) | 归入 `scripts/ml` |
| `inverse_shaping_unet` | 2 | scripts/ml(2) | 归入 `scripts/ml` |
| `loss_algorithms_smoke` | 1 | scripts/ml(1) | 归入 `scripts/ml` |
| `loss_defects` | 4 | scripts/ml(4) | 归入 `scripts/ml` |
| `micro_deformable_mirror` | 2 | .venv/Lib(2) | 归入 `.venv/Lib` |
| `miicam_auto_exposure` | 1 | tests/ao_shaping(1) | 归入 `tests/ao_shaping` |
| `miicam_simulation` | 1 | .venv/Lib(1) | 归入 `.venv/Lib` |
| `model_free_ao_survey` | 1 | .slim/worktrees(1) | 归入 `.slim/worktrees` |
| `models_analysis` | 2 | .venv/Lib(1); scripts/rl(1) | 归入 `.venv/Lib` |
| `oopao_impact` | 1 | scripts/oopao(1) | 归入 `scripts/oopao` |
| `oopao_vs_numpy` | 1 | scripts/oopao(1) | 归入 `scripts/oopao` |
| `papers` | 4 | .venv/Lib(3); scripts/ml(1) | 归入 `.venv/Lib` |
| `pib_loss_terms` | 1 | .venv/Lib(1) | 归入 `.venv/Lib` |
| `sac_ao_20260109_205218` | 1 | .venv/Lib(1) | 归入 `.venv/Lib` |
| `shape_trials` | 286 | scripts/slm(205); .venv/Lib(33); src/ao_shaping(15); scripts/ml(14); scripts/phase_retrieval(5); scripts/forward_model_pinn_20261223(3); src/ml(3); .slim/worktrees(2); .tmp/fix.py(2); libs/OOPAO(1); tests/ao_shaping(1); scripts/generate_gui_shaping_hw_report.py(1); scripts/offline(1) | 归入 `scripts/slm` |
| `sim2f_bench` | 8 | scripts/ml(3); (无溯源脚本)(1); scripts/forward_model_20261222(1); scripts/slm(1); tests/ao_shaping(1); scripts/forward_model_pinn_20261223(1) | 归入 `scripts/ml` |
| `sim2f_shaping` | 1 | scripts/ml(1) | 归入 `scripts/ml` |
| `sim_tue_methods` | 1 | .venv/Lib(1) | 归入 `.venv/Lib` |
| `simulation` | 2 | scripts/slm(2) | 归入 `scripts/slm` |
| `slm` | 34 | scripts/slm(21); scripts/zernike_bench(6); .venv/Lib(3); .slim/worktrees(2); conftest.py(1); src/ml(1) | 归入 `scripts/slm` |
| `slm_200` | 1 | .venv/Lib(1) | 归入 `.venv/Lib` |
| `slm_pib_bench` | 5 | scripts/slm(5) | 归入 `scripts/slm` |
| `slm_pib_heuristic_hw` | 2 | scripts/slm(2) | 归入 `scripts/slm` |
| `slm_pib_online` | 2 | scripts/slm(2) | 归入 `scripts/slm` |
| `slm_pib_shape_50px` | 1 | scripts/slm(1) | 归入 `scripts/slm` |
| `slm_pib_sim` | 1 | scripts/slm(1) | 归入 `scripts/slm` |
| `slm_shaping_sim` | 1 | scripts/slm(1) | 归入 `scripts/slm` |
| `slm_zernike_shaping` | 1 | scripts/slm(1) | 归入 `scripts/slm` |
| `software-infra` | 28 | .venv/Lib(17); conftest.py(10); .slim/worktrees(1) | 归入 `.venv/Lib` |
| `strehl_benchmark` | 1 | scripts/slm(1) | 归入 `scripts/slm` |
| `turbulence_shaping` | 18 | scripts/slm(18) | 归入 `scripts/slm` |
| `zernike_coeff2amp` | 2 | scripts/ml(1); scripts/oopao(1) | 归入 `scripts/ml` |
| `zernike_farfield_sim` | 1 | scripts/zernike_bench(1) | 归入 `scripts/zernike_bench` |
| `zernike_phase2amp` | 2 | scripts/ml(2) | 归入 `scripts/ml` |
| `zernike_r2_baseline` | 1 | scripts/ml(1) | 归入 `scripts/ml` |
| `zotero_objectives` | 1 | .venv/Lib(1) | 归入 `.venv/Lib` |

## 四、时间线合并簇（同名家族多版本）

| 家族 | 任务域 | 版本数 | 现行 | 早期版本 |
|---|---|---|---|---|
| `fix` | .tmp/fix.py | 1 (20261126) | `report/shape_trials/s1e_postfix_20261126/s1e_postfix_offline_prep_20261126.md` |  |
| `analysis` | .venv/Lib | 2 (20261130→20261202) | `report/shape_trials/transfer_speedup_analysis_20261202/transfer_speedup_analysis_20261202.md` | `report/dev_history/offline_analysis_20261130_summary.md` |
| `api` | .venv/Lib | 1 (20261211) | `report/shape_trials/light_field_shaping_weekly_20261211/light_field_shaping_weekly_20261211.md` |  |
| `capture` | .venv/Lib | 1 (20261127) | `report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/CAPTURE_INVALID_evidence.md` |  |
| `comm` | .venv/Lib | 1 (20261211) | `report/shape_trials/target_phase_offzero_20261211/commands.md` |  |
| `ma` | .venv/Lib | 1 (20261016) | `report/shape_trials/experiment_summary_20261016.md` |  |
| `order` | .venv/Lib | 1 (20261015) | `report/shape_trials/gs_refine/zero_order_blaze_20261015.md` |  |
| `path` | .venv/Lib | 1 (20261109) | `report/shape_trials/optical_path_status_20261109.md` |  |
| `r` | .venv/Lib | 1 (20260925) | `report/papers/beam_shaping_papers_20260925/literature_survey.md` |  |
| `test_cds_header_from_readme` | .venv/Lib | 9 (20260925→20261127→20261210→20261211→20261221→20261223→20261224) | `report/device-calibration/slm_old_new_modulate_probe_20261224/README.md` | `report/papers/beam_shaping_papers_20260925/README.md`, `report/shape_trials/beam_quality_optimization_plans_20261211/README.md`, `report/shape_trials/dynamic_closed_loop_shaping_review_20261223/README.md`, `report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md`, `report/shape_trials/forward_model_gap_attribution_20261221/README.md` … |
| `model` | scripts/forward_model_pinn_20261223 | 2 (20261013→20261210) | `report/shape_trials/target_phase_sota_20261210/SOTA_MODELS.md` | `report/shape_trials/model_in_loop/model_in_loop_pause_handoff_20261013.md` |
| `verify_offline_reports` | scripts/ml | 1 (20261219) | `report/shape_trials/jepa_offline_verification_20261219/README.md` |  |
| `airy_scale_probe` | scripts/slm | 1 (20261201) | `report/shape_trials/airy_scale_20261201/airy_scale.md` |  |
| `attrib_ee_mismatch` | scripts/slm | 1 (20261204) | `report/shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md` |  |
| `audit` | scripts/slm | 1 (20261207) | `report/dev_history/transfer_acceptance_wiring_audit_20261207.md` |  |
| `compare_sim_vs_hw` | scripts/slm | 4 (20261022→20261023) | `report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261023.md` | `report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261022.md`, `report/shape_trials/sim_vs_hw/compare_v1_v2_20261023.md`, `report/shape_trials/sim_vs_hw/sim_vs_hw_20261022.md` |
| `compare_transfer_fit_runs` | scripts/slm | 2 (20261118) | `report/shape_trials/physical_refine/fit_compare_m3_20261118.md` | `report/shape_trials/physical_refine/fit_compare_m3_z11_vs_z21_20261118.md` |
| `continuous_shaping` | scripts/slm | 1 (20261128) | `report/shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md` |  |
| `diffopt_efficiency_probe` | scripts/slm | 1 (20261108) | `report/shape_trials/defocus_differentiable/diffopt_efficiency_20261108.md` |  |
| `direction_amplitude_abba_analysis` | scripts/slm | 11 (20261201→20261207) | `report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.md` | `report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run6_analysis_v2.md`, `report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run7_analysis_v2.md`, `report/shape_trials/direction_amplitude_abba_20261201/run1/amplitude_abba_analysis.md`, `report/shape_trials/direction_amplitude_abba_20261201/run2/amplitude_abba_analysis.md`, `report/shape_trials/direction_amplitude_abba_20261201/run3/amplitude_abba_analysis.md` … |
| `dual_weight_offline` | scripts/slm | 2 (20261215→20261216) | `report/shape_trials/dual_weight_offline_20261216/README.md` | `report/shape_trials/dual_weight_offline_20261215/README.md` |
| `eval_forward_prediction_baseline` | scripts/slm | 1 (20261210) | `report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.md` |  |
| `generate_capability` | scripts/slm | 3 (20261023) | `report/shape_trials/multishape_capability/capability_rectangle_20261023_191444.md` | `report/shape_trials/multishape_capability/capability_square_20261023_182153.md`, `report/shape_trials/multishape_capability/capability_star_20261023_191213.md` |
| `generate_hw_defocus_zernike` | scripts/slm | 2 (20261020→20261021) | `report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md` | `report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md` |
| `generate_shape_trial_profiles` | scripts/slm | 2 (20261010→20261014) | `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` | `report/shape_trials/gs_refine/online_20261010.md` |
| `hw_differentiable_phase_opt` | scripts/slm | 1 (20261023) | `report/shape_trials/defocus_differentiable_test_plan_20261023.md` |  |
| `hwverify_pupil_knife_v3_device_ready` | scripts/slm | 1 (20261216) | `report/shape_trials/pupil_knife_v3_capture_20261216_retry/README.md` |  |
| `model_in_loop_hw_ab` | scripts/slm | 1 (20261021) | `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` |  |
| `model_in_loop_hw_runbook` | scripts/slm | 2 (20261203) | `report/shape_trials/pupil_b_calibration_20261203/in_experiment_20261203.md` | `report/shape_trials/pupil_b_calibration_20261203/planning_20261203.md` |
| `panel_double_read_gate` | scripts/slm | 1 (20261215) | `report/shape_trials/readds_investigation_20261215/README.md` |  |
| `panel_state_dump` | scripts/slm | 1 (20261201) | `report/shape_trials/direction_amplitude_abba_20261201/panel_dump/20261203T112002Z/summary.md` |  |
| `pinn_sim2f_pupil_gate_offline` | scripts/slm | 1 (20261220) | `report/shape_trials/pinn_sim2f_pupil_gate_offline_20261220/README.md` |  |
| `probe_optical_path_validity` | scripts/slm | 1 (20261124) | `report/shape_trials/hmws_zernike_probe/hmws_zernike_probe_20261124.md` |  |
| `run_turb_shaping_matrix` | scripts/slm | 17 (20261121→20261126→20261127) | `report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn21e-14/report.md` | `report/turbulence_shaping/matrix_20261121/heuristic_cn21e-14/report.md`, `report/turbulence_shaping/matrix_20261121/heuristic_cn22e-12/report.md`, `report/turbulence_shaping/matrix_20261121/heuristic_cn22e-13/report.md`, `report/turbulence_shaping/matrix_20261121/report.md`, `report/turbulence_shaping/matrix_20261121/spgd_cn21e-14/report.md` … |
| `s1e_same_bytes_probe_judge` | scripts/slm | 2 (20261126) | `report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126_tables.md` | `report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126_tables.md` |
| `s1f_jitter_attribution_judge` | scripts/slm | 1 (20261127) | `report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/s1f_jitter_attribution_judgment_tables.md` |  |
| `shape_transition_timing` | scripts/slm | 1 (20261116) | `report/shape_trials/model_optim_efficiency_20261116/model_optim_efficiency_20261116.md` |  |
| `square_1000_model_diagnostic` | scripts/slm | 1 (20261117) | `report/shape_trials/issue235_model_fill_diagnostic_20261117/issue235_model_fill_diagnostic_20261117.md` |  |
| `target_phase_direction` | scripts/slm | 1 (20261210) | `report/shape_trials/target_phase_direction_20261210/target_phase_direction_20261210.md` |  |
| `validate_transfer_shapes_hardware` | scripts/slm | 1 (20261118) | `report/shape_trials/physical_refine/target_shape_ccd_acceptance_plan_20261118.md` |  |
| `closed_loop` | src/ao_shaping | 2 (20261125→20261128) | `report/dev_history/closed_loop_offline_analysis_20261128.md` | `report/shape_trials/gui_closed_loop_energy_efficiency_20261125.md` |
| `transfer_shapes_runner` | src/ao_shaping | 4 (20261028) | `report/shape_trials/multishape_scale/multishape_scale_analysis_20261028.md` | `report/shape_trials/multishape_scale/multishape_scale_live_20261028.md`, `report/shape_trials/multishape_scale/multishape_scale_planning_20261028.md`, `report/shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md` |
| `forward_model` | src/ml | 1 (20261203) | `report/dev_history/train_split_forward_model_refit_20261203.md` |  |
| `probe` | src/ml | 1 (20261016) | `report/shape_trials/model_in_loop/uncertainty_probe_hw_20261016.md` |  |

## 五、正文死链（迁移前须修，否则索引校验不过）

- `report/adaptive-optics/logs/daily/20261103.md` → `cuda_native_libs.md`
- `report/beam-shaping/logs/daily/20261129.md` → `agent_rules.md`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261203.md` → `agent_notes_20261203.md`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261204.md` → `agent_notes_20261204.md`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261205.md` → `agent_notes_20261204.md`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261209.md` → `plans/issue265_target_phase_bench_evidence_20261209.md`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261211.md` → `experiment_backlog_scan_20261209.md`
- `report/beam-shaping/logs/daily/next_experiment_plan_20261212.md` → `plans/ROADMAP.md`
- `report/beam-shaping/logs/daily/shaping_route_model_report_20261212.md` → `shaping_forward_model_structure_20261214_overview.png`
- `report/device-calibration/logs/archive/hw_window_20261123_attribution_prereg.md` → `next_experiment_plan_20261203.md`
- `report/device-calibration/logs/archive/hw_window_20261130_direction_freeze_prereg.md` → `hw_plan_consolidated_20261118.md`
- `report/device-calibration/logs/archive/hw_window_20261130_direction_freeze_prereg.md` → `issue_validity_verdict_20261127.md`
- `report/device-calibration/logs/archive/hw_window_20261130_direction_freeze_prereg.md` → `next_experiment_plan_20261129.md`
- `report/device-calibration/logs/archive/s1e_postfix_prereg_20261126.md` → `next_experiment_plan_20261203.md`
- `report/device-calibration/logs/archive/s1f_jitter_attribution_prereg_20261127.md` → `next_experiment_plan_20261203.md`
- `report/device-calibration/logs/daily/20261119.md` → `transfer_strength_gate_preregistration_20261119.md`
- `report/shape_trials/dual_optimization/experiment_plan_20261027.md` → `../multishape_scale/multishape_scale_analysis_20261028.md:28`
- `report/shape_trials/dual_optimization/experiment_plan_20261027.md` → `../multishape_scale/multishape_scale_planning_20261028.md:22`
- `report/shape_trials/dual_optimization/experiment_plan_20261027.md` → `../multishape_scale/multishape_scale_wallclock_20261028.md:316`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_hw_ab_summary.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_metrics_curves_baseline_a.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_metrics_curves_baseline_b.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_mil_inverse_baseline_a.gif`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_mil_inverse_baseline_b.gif`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_panel_scan_baseline_a.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_panel_scan_baseline_b.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_panel_scan_large_1000.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_a_probes_p1.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_a_probes_p2.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_a_probes_p3.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_a_stats.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_b_probes_p1.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_b_probes_p2.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_b_probes_p3.png`
- `report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md` → `figures/20261021_true_vs_pred_baseline_b_stats.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `../../../data/debug/slm_disturbance_compare/20261013_165039/disturbance.json`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `../../../data/debug/slm_exposure_analysis/20261013_1935/analysis_pixelwise.json`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `../../../data/debug/slm_model_compare/20261013_2015_new_session/phase_bandwidth_paired.csv`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `../../../data/debug/slm_model_compare/20261013_2015_new_session/psf_paired.csv`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `../../../data/debug/slm_model_compare/20261013_phase_bandwidth_trial/paired_holdouts.csv`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `../../../data/debug/slm_model_compare/20261013_psf_trial/paired_observable_holdouts.csv`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `../../../data/debug/slm_model_in_loop/20261013_105911/bench_geometry.json`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `figures/20261013_114650_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `figures/20261013_145819_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `figures/20261013_152341_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_correlation_comparison.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_deep_model_comparison.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_exposure_and_model_comparison.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_model_candidate_comparison.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_model_correlation_bar.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_model_residual.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_new_session_verification.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_phase_ccd_montage.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_prediction_comparison.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_replay_comparison.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_run_comparison.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_train_probes_distribution.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_warm_cold_replay.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261013.md` → `images/mil_zernike_spectrum.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_01_A_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_01_A_farfield_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_02_B_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_02_B_farfield_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_04_B_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_04_B_farfield_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_05_A_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_05_A_farfield_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_A_zero_step_phase.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_1115_zero_vs_refit_B_10_step_phase.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105041_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105041_farfield_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105041_phase.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105205_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105205_farfield_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105205_phase.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105339_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105339_farfield_xy_profile.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105339_phase.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105438_farfield.png`
- `report/shape_trials/model_in_loop/model_in_loop_live_20261014.md` → `figures/model_in_loop_live_20261014_20261014_105438_farfield_xy_profile.png`
- …共 183 条

## 六、执行顺序（建议分四批，每批后跑门禁）

1. `DROP_EMPTY` + `PRUNE_UNREFERENCED` + `RELOCATE_RAW`：先减负（体积与噪声），不触碰结论。
2. `WRAP_FLAT`：改结构，同步改 `REPORTS` 键、`_PREEXISTING_BROKEN` 与正文引用。
3. `MERGE_TIMELINE` + `ARCHIVE_STALE`：只移早期版本，正文留一行指针，保证结论唯一来源。
4. `REGISTER` + `FILL_PROVENANCE`：补溯源，跑 `python scripts/sync_report_provenance.py` 与
   `python scripts/docs/check_governance.py`、`pytest tests/ao_shaping/scripts/test_report_provenance.py tests/ao_shaping/utils/test_check_documentation_links.py`。
