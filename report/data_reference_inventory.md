# report → data 引用对照清单

<!-- provenance:start -->
> **生成脚本**: [`scripts/_common/data_reference_inventory.py`](../scripts/_common/data_reference_inventory.py)
> **复现命令**: `python scripts/_common/data_reference_inventory.py`
> **运行环境**: 离线
> **说明**: 静态扫描 report/**/*.{md,json} 对 data/ 的引用并判定本机存在性；只代表报告引用维度，不代表运行时依赖
<!-- provenance:end -->

> 生成日期: 2026-12-27；工具: `scripts/_common/data_reference_inventory.py`。
> 仅静态扫描 `report/**/*.{md,json}` 中的 `data/...` 字符串，存在性按本机文件系统判定；
> 不代表运行时依赖（configs/标定文件等仍可能被主程序读取）。

## 汇总

- 含 `data/` 引用的报告文件: 629 / 扫描总数见上次运行；唯一被引路径 2090 条，本机不存在 1388 条。

## 逐报告引用明细

### report/adaptive-optics/logs/daily/20261105.md

- ❌ 缺失 `data/debug/slm_transfer/20261105_171947`

### report/adaptive-optics/logs/daily/20261108.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/<top`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104`

### report/adaptive-optics/logs/daily/20261224_slm_flatness_loop.md

- ✅ 存在 `data/debug/zernike_correction_20261224`
- ✅ 存在 `data/debug/zernike_correction_20261224/corrections/slm_corr_22030090_1064nm_shift35_95_R300_20261224_100016.csv`
- ✅ 存在 `data/debug/zernike_correction_20261224/corrections/slm_corr_22030090_1064nm_shift35_95_R300_20261224_100016.json`
- ✅ 存在 `data/debug/zernike_correction_20261224/debug_20261224_095634`
- ✅ 存在 `data/debug/zernike_correction_20261224/debug_20261224_095634/refs/WFS_M01060907_MLA150M-5C_2_20261224_095726.ref`
- ✅ 存在 `data/debug/zernike_correction_20261224/restore_check_20261224_101310.json`

### report/adaptive-optics/logs/daily/20261226_slm_flatness_loop.md

- ✅ 存在 `data/debug/zernike_correction_20261226/report_20261226_162237.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_console.log`
- ✅ 存在 `data/debug/zernike_correction_20261226_probe/slm2_identity_probe.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_r2`
- ✅ 存在 `data/debug/zernike_correction_20261226_r2/corrections`
- ❌ 缺失 `data/debug/zernike_correction_20261226_r2/corrections/slm_corr_22030090_1064nm_shift95_-75_R500_20261226_170626.csv/.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_r2/debug_20261226_165625`
- ✅ 存在 `data/debug/zernike_correction_20261226_r2/debug_20261226_165625/refs`
- ✅ 存在 `data/debug/zernike_correction_20261226_r2/raw_scan_20261226_165625.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_r2/report_20261226_165625.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_r2_console.log`
- ✅ 存在 `data/debug/zernike_correction_20261226_r3`
- ❌ 缺失 `data/debug/zernike_correction_20261226_r3/corrections/slm_corr_22030090_1064nm_shift90_-70_R500_20261226_172652.csv/.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_r3/debug_20261226_171436`
- ✅ 存在 `data/debug/zernike_correction_20261226_r3/debug_20261226_171436/refs`
- ✅ 存在 `data/debug/zernike_correction_20261226_r3/raw_scan_20261226_171436.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_r3/report_20261226_171436.json`
- ✅ 存在 `data/debug/zernike_correction_20261226_r3_console.log`

### report/adaptive-optics/slm_flatness_20261224/artifacts/slm_flatness_20261224_summary.json

- ✅ 存在 `data/debug/zernike_correction_20261224/corrections/slm_corr_22030090_1064nm_shift35_95_R300_20261224_100016.csv`
- ✅ 存在 `data/debug/zernike_correction_20261224/corrections/slm_corr_22030090_1064nm_shift35_95_R300_20261224_100016.json`
- ✅ 存在 `data/debug/zernike_correction_20261224/debug_20261224_095634/refs/WFS_M01060907_MLA150M-5C_2_20261224_095726.ref`
- ✅ 存在 `data/debug/zernike_correction_20261224/report_20261224_193554.json`
- ✅ 存在 `data/slm_corrections/slm_corr_22030090_1064nm_shift35_100_R240_20261224_194138.csv`

### report/adaptive-optics/slm_flatness_20261224/README.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/zernike_correction_20261224`
- ❌ 缺失 `data/debug/zernike_correction_20261224/（gitignored`
- ✅ 存在 `data/slm_corrections`

### report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md

- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920/alignment`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920/alignment/inputs.npz`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920/alignment/iteration_0004.npz`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920/alignment/provenance.json`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920/alignment/result.json`

### report/beam-shaping/logs/archive/roadmap_20261212_20261219.md

- ✅ 存在 `data/capture`
- ✅ 存在 `data/capture/halfplane_boundary_20261215_y/summary.json`
- ✅ 存在 `data/capture/modulation_precheck_postrotation_20261215/manifest.json`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/PUPIL_KNIFE_VERDICT.md`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/dual_weight_clean_baseline_20261217/…`
- ✅ 存在 `data/debug/issue247_tilt_20261212b`
- ✅ 存在 `data/debug/issue247_zero_order_calib_20261212`
- ❌ 缺失 `data/debug/issue247_zero_order_calib_20261212/gauss2d_fit_20261212b_v2.json/.py`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T050059Z`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/REPORT_v4.md`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_design_check.json`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/phases/{cross`
- ✅ 存在 `data/debug/target_phase_single_sample_20261215/model_space_metrics.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/evidence_index.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/panel_atomic/summary_20261218.json`

### report/beam-shaping/logs/daily/20261115.md

- ❌ 缺失 `data/beam_center`
- ✅ 存在 `data/calib/dark`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/<top`
- ✅ 存在 `data/debug/dark_flat`
- ❌ 缺失 `data/debug/geometry_calib_20261111/20261111_102317`
- ✅ 存在 `data/slm_geometry_calib_20261111.npz`

### report/beam-shaping/logs/daily/20261116.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/differentiable_opt/20261116_114424`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01`

### report/beam-shaping/logs/daily/20261118.md

- ❌ 缺失 `data/debug/absolute_calib_current_epoch_20261118`
- ❌ 缺失 `data/debug/absolute_calib_current_epoch_20261118/_run_execute.log`
- ❌ 缺失 `data/debug/direction_model_class_20261118.json`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/direction_gate_2pass_results.json`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_20261118`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_pass2_20261118`

### report/beam-shaping/logs/daily/20261120.md

- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks/manifest.json`
- ❌ 缺失 `data/debug/issue235_center_20261117/flat.npy`
- ❌ 缺失 `data/debug/lut_checker_modulation_20261118b/summary.json`
- ❌ 缺失 `data/debug/optical_path_probe/p3_upstream_20261120/20261120_012500Z`

### report/beam-shaping/logs/daily/20261121.md

- ❌ 缺失 `data/debug/hw_window_20261121/issue247_axis`
- ❌ 缺失 `data/debug/hw_window_20261121/issue247_axis_b2d`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/RECONCILIATION_not_frozen_20261121.md`
- ❌ 缺失 `data/debug/optical_path_probe/issue247_20261121/20261121_081053Z`
- ❌ 缺失 `data/debug/slm_transfer/issue247_synthesis_20261121.json`
- ✅ 存在 `data/diffraction_efficiency/probe_real_20261121`

### report/beam-shaping/logs/daily/20261122.md

- ❌ 缺失 `data/debug/<top`

### report/beam-shaping/logs/daily/20261123.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/efficiency_match/20261123_050735Z`
- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_probe`
- ❌ 缺失 `data/debug/issue235_center_20261117/summary.json`
- ❌ 缺失 `data/debug/optical_path_probe/issue247_waveform_20261123/20261123_051615Z`
- ✅ 存在 `data/diffraction_efficiency/probe_real_20261123_gate`
- ❌ 缺失 `data/diffraction_efficiency/probe_real_20261123_gate/{summary.json`

### report/beam-shaping/logs/daily/20261127.md

- ✅ 存在 `data/debug/beam_quality/hidden_gate_hardware.json`
- ✅ 存在 `data/debug/beam_quality/hidden_gate_hardware_20261127_optimize_v2.json`
- ✅ 存在 `data/debug/closed_loop_timing_20261127`
- ✅ 存在 `data/debug/closed_loop_timing_20261127/session.json`
- ✅ 存在 `data/debug/closed_loop_timing_20261127_refit1`
- ✅ 存在 `data/debug/closed_loop_timing_20261127_rerun`
- ✅ 存在 `data/debug/closed_loop_timing_20261127_rerun2`
- ❌ 缺失 `data/debug/optical_path_probe/closed_loop_timing_gate_20261127/20261127_105051Z/optical_path_probe.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_200949/fit/debug_weights_reconstructed`
- ❌ 缺失 `data/debug/slm_transfer/20261127_193251`
- ❌ 缺失 `data/debug/slm_transfer/20261127_214406`
- ❌ 缺失 `data/debug/slm_transfer/<时间戳`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/capture`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/refit_forward/frozen_parameters.json`

### report/beam-shaping/logs/daily/20261128.md

- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261128_capture_P32`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_retry_lightdrift_20261128.json`
- ❌ 缺失 `data/debug/optical_path_probe/pilot_multishape_20261128/20261128_101504Z/optical_path_record.json`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes/offline_analysis.json`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_square_v{2`
- ❌ 缺失 `data/slm_models/<序列号`

### report/beam-shaping/logs/daily/20261129.md

- ❌ 缺失 `data/debug/<top`
- ❌ 缺失 `data/phase_speed`
- ✅ 存在 `data/runs`
- ❌ 缺失 `data/runs/<run_id`

### report/beam-shaping/logs/daily/20261208.md

- ✅ 存在 `data/debug/target_phase_readiness_20261208/evidence.json`

### report/beam-shaping/logs/daily/20261224.md

- ✅ 存在 `data/debug/slm200_perf_20261211`

### report/beam-shaping/logs/daily/energy_utilization_20261126/artifacts/data.json

- ✅ 存在 `data/debug/efficiency_match/20261123_050735Z`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261127_prep_P32/preregistration.json`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261128_analysis_P32`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261128_capture_P32`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2/summary.json`
- ✅ 存在 `data/diffraction_efficiency/probe_real_20261123_gate/summary.json`
- ❌ 缺失 `data/diffraction_efficiency/probe_real_20261123_gate/summary.json;`

### report/beam-shaping/logs/daily/energy_utilization_20261126.md

- ❌ 缺失 `data/debug/differentiable_opt/lr_farfield_hw_20261127_real`
- ❌ 缺失 `data/debug/differentiable_opt/phase_monotonicity_20261116.{png`
- ✅ 存在 `data/debug/efficiency_match/20261123_050735Z/analysis.json`
- ✅ 存在 `data/debug/efficiency_match/20261123_050735Z/raw`
- ❌ 缺失 `data/debug/efficiency_match/20261127_effmatch_unified_0p04`
- ❌ 缺失 `data/debug/efficiency_match/20261127_effmatch_unified_0p04/analysis.json`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261127_prep_P32/preregistration.json`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_200949/journal.json`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2/captures`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2/summary.json`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/abba_core_mask_camera.npz`
- ❌ 缺失 `data/debug/time_to_target_20261127/frames1`
- ✅ 存在 `data/diffraction_efficiency/probe_real_20261123_gate/summary.json`
- ✅ 存在 `data/hmws_zernike_probe/20261126_053859Z/summary.json`

### report/beam-shaping/logs/daily/jepa_budget_scaling_protocol_20261221.md

- ✅ 存在 `data/debug/jepa/budget_scaling_task_b`
- ✅ 存在 `data/debug/jepa/supplement_task_b_disturbances/clean`
- ✅ 存在 `data/debug/jepa/task_b_data/splits.json`
- ✅ 存在 `data/debug/jepa/task_b_seed0_rerun`
- ✅ 存在 `data/debug/jepa/task_b_seed0_rerun/config.json`

### report/beam-shaping/logs/daily/jepa_offline_protocol_20261217.md

- ✅ 存在 `data/debug/jepa`
- ❌ 缺失 `data/debug/jepa/<run_id`

### report/beam-shaping/logs/daily/jepa_sim_audit_20261217.md

- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`

### report/beam-shaping/logs/daily/jepa_task_a_baseline_note_20261217.md

- ✅ 存在 `data/debug/jepa/task_a_baseline/baseline_metrics.json`

### report/beam-shaping/logs/daily/movable_light_20261128.md

- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261128_capture_P32`

### report/beam-shaping/logs/daily/next_experiment_plan_20261203.md

- ❌ 缺失 `data/debug/flip_gray_sweep_20261203_`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/session_20261203_132059`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`

### report/beam-shaping/logs/daily/next_experiment_plan_20261205.md

- ✅ 存在 `data/debug/attrib_ee_mismatch_20261204/attribution.json`

### report/beam-shaping/logs/daily/next_experiment_plan_20261208.md

- ✅ 存在 `data/capture/closed_loop_shaping_ab_20261207_g1`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_forward_20261207/summary.md`

### report/beam-shaping/logs/daily/next_experiment_plan_20261209.md

- ✅ 存在 `data/debug/bench_forward_calib_20261208`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209`

### report/beam-shaping/logs/daily/next_experiment_plan_20261211.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/pupil_size_20261202`

### report/beam-shaping/logs/daily/next_experiment_plan_20261212.md

- ✅ 存在 `data/capture/pupil_gate_20261211`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/slm_transfer/20261211_`
- ❌ 缺失 `data/debug/slm_transfer/20261211_205924`

### report/beam-shaping/logs/daily/shaping_route_model_report_20261212.md

- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/phases/{shape`

### report/beam-shaping/logs/daily/shaping_simulation_metrics_20261214.json

- ❌ 缺失 `data/debug/slm_transfer/20261211_205924/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/phases/{shape`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z/flat_pre.npy`

### report/beam-shaping/logs/daily/target_phase_item4_writeup_20261214.md

- ❌ 缺失 `data/debug/target_phase_adapt_20261214/capture_20261214`

### report/beam-shaping/logs/daily/相差光路多方案整形对比实验方案_v1.0.md

- ❌ 缺失 `data/debug/slm_gs_refine`
- ❌ 缺失 `data/debug/slm_model_in_loop`

### report/beam-shaping/logs/plans/forward_model_physics_audit_20261217.md

- ✅ 存在 `data/capture/multishape_20261210`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/capture_manifest.json`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212`
- ✅ 存在 `data/slm_models/22030108/latest/frozen_parameters.json`

### report/beam-shaping/logs/plans/issue000_analytic_init_evidence_20261225.md

- ❌ 缺失 `data/debug/analytic_init_evidence_20261226/<UTC`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json`

### report/beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md

- ❌ 缺失 `data/debug/grid1920_recalibration_20261203/calib1920/manifest.json`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/adaptation.json`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/frozen_parameters.json`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/result.json`

### report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md

- ❌ 缺失 `data/debug/dynamic_closed_loop_20261223/stage{0..4`
- ✅ 存在 `data/debug/pupil_geometry_criterion_review_20261223/REPORT.md`
- ✅ 存在 `data/debug/pupil_recheck_collection_fix_20261223/REPORT.md`
- ✅ 存在 `data/debug/pupil_recheck_collection_fix_20261223/collect_pupil_recheck_20261223.py`

### report/beam-shaping/logs/plans/issue247_tilt_defocus_recapture_prereg_20261217.md

- ✅ 存在 `data/analysis/nuisance_recapture_c1_c4_20261208/camera_serial_preverify.json`
- ✅ 存在 `data/debug/issue247_tilt_20261212b`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1/device_smoke/device_smoke.json`
- ✅ 存在 `data/debug/pupil_d2_20261221/section0_selfcheck.json`

### report/beam-shaping/logs/plans/issue265_target_phase_bench_evidence_20261209.md

- ❌ 缺失 `data/debug/<task`
- ✅ 存在 `data/debug/attrib_ee_mismatch_20261204`
- ✅ 存在 `data/debug/s2a_knee_model_analysis_20261209`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/dryrun_check_<UTC`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/phases`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/run_<UTC`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/slm_precheck/20261209T011406Z`

### report/beam-shaping/logs/plans/issue265_target_phase_bench_verify_20261210.md

- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/phases/<shape`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/run_<UTC`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench`

### report/beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md

- ❌ 缺失 `data/capture/<run`
- ✅ 存在 `data/capture/pupil_gate_20261211`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261211`
- ❌ 缺失 `data/debug/closed_loop_dual_weight_sim/<UTC戳`
- ❌ 缺失 `data/slm_models/<serial`

### report/beam-shaping/logs/plans/issue266_dual_weight_threshold_freeze_20261217.md

- ✅ 存在 `data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z`
- ✅ 存在 `data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json`
- ✅ 存在 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z/report.json`
- ❌ 缺失 `data/debug/dual_weight_frozen_verify_20261217/<ts`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/capture`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/fit`

### report/beam-shaping/logs/plans/issue266_dual_weight_two_criteria_prereg_20261217.md

- ✅ 存在 `data/debug`

### report/beam-shaping/logs/plans/issue267_halfplane_pupil_edge_20261214.md

- ✅ 存在 `data/capture`
- ❌ 缺失 `data/capture/pupil_halfplane_20261214`

### report/beam-shaping/logs/plans/issue267_halfplane_y_dense_rerun_20261216.md

- ✅ 存在 `data/capture/halfplane_boundary_20261215_y`
- ✅ 存在 `data/capture/halfplane_boundary_20261216_y_dense1`
- ✅ 存在 `data/capture/modulation_precheck_postrotation_20261215/manifest.json`

### report/beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md

- ❌ 缺失 `data/debug/<新空目录`
- ✅ 存在 `data/debug/pupil_knife_v4_equivcheck_20261219T060856Z`
- ✅ 存在 `data/debug/pupil_knife_v5_offline_test_20261220/offline_test_result.json`

### report/beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v6_offline_design_20261221.md

- ✅ 存在 `data/debug/pupil_knife_v6_feasibility_20261221/feasibility.json`

### report/beam-shaping/logs/plans/issue269_pinn_onsite_prereq_checklist_20261221.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/pinn_onsite_adapter_20261220/offline_pipeline_20261221_125148/offline_pipeline.json`
- ❌ 缺失 `data/debug/pinn_onsite_adapter_20261220/offline_pipeline_<时间戳`
- ✅ 存在 `data/debug/pinn_onsite_adapter_20261220/replay_20261221_125148/replay.json`
- ❌ 缺失 `data/debug/pinn_onsite_adapter_20261220/replay_<时间戳`
- ✅ 存在 `data/debug/pinn_onsite_adapter_20261220/targets/manifest.json`
- ✅ 存在 `data/debug/pupil_d2_20261221/half_width_compare_20261221.json`
- ✅ 存在 `data/debug/pupil_geometry/20261211/pupil_geometry_decision.json`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/probe_plate/manifest.json`

### report/beam-shaping/logs/plans/issue269_pinn_shaper_four_method_device_comparison_20261216.md

- ❌ 缺失 `data/capture/pinn_shaper_four_method_20261216`

### report/beam-shaping/logs/plans/issue270_bench_evidence_note_20261218.md

- ✅ 存在 `data/debug/hw_gs_square_scans/routeB_20261218`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench/closed_loop_night_20261218c`
- ❌ 缺失 `data/debug/yan2026_phase_retrieval/panel_atomic/<session`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/panel_atomic/summary_20261218.json`

### report/beam-shaping/logs/plans/issue270_differentiable_forward_20261221.md

- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/differentiable_forward_20261221T041009Z`

### report/beam-shaping/logs/plans/issue270_frozen_envelope_20261220.md

- ✅ 存在 `data/debug/yan2026_phase_retrieval/offline/frozen_envelope_20261220.json`

### report/beam-shaping/logs/plans/issue270_input_domain_alignment_20261221.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/domain_augment_20261221`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/domain_augment_20261221/result.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/input_domain_ablation_20261221T094919Z/run2`

### report/beam-shaping/logs/plans/issue270_recover_phase_bench_frozen_supplement_20261220.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/<UTC戳`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/offline/frozen_envelope_20261220.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/offline/target_size_feasibility_20261220.json`
- ✅ 存在 `data/model_in_loop_hw`

### report/beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/yan2026_phase_retrieval`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/_recon`
- ❌ 缺失 `data/debug/yan2026_phase_retrieval/repro/phasegan/<algo`
- ❌ 缺失 `data/debug/yan2026_phase_retrieval/repro/phasegan/<算法`
- ❌ 缺失 `data/debug/yan2026_phase_retrieval/repro/phasegan/）`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/runs_log.json`

### report/beam-shaping/logs/plans/merged_segments_capture_diag_AB_20261218.md

- ✅ 存在 `data/capture/halfplane_boundary_20261216_y_dense1/optical_path_record.json`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/target_phase_adapt_20261214/phases_20261214/cross_transfer_gray993.npy`
- ❌ 缺失 `data/debug/target_phase_adapt_20261214/phases_20261214/star_transfer_gray993.npy`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/network_plates_v2/star/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy`

### report/beam-shaping/logs/plans/merged_segments_capture_g1_optical_path_record_template_20261218.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`

### report/beam-shaping/logs/plans/merged_segments_capture_onsite_checklist_20261218.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`
- ❌ 缺失 `data/debug/merged_segments_capture/onsite_check.json`
- ❌ 缺失 `data/debug/merged_segments_capture/preflight_template.json`

### report/beam-shaping/logs/plans/merged_segments_capture_plate_registration_correction_20261218.md

- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_final_phase_rad.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/star_final_phase_rad.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/phases/{cross`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/phases/{star`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/phases/{star`

### report/beam-shaping/logs/plans/merged_segments_capture_plate_reproduction_20261218.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/flat/exposure_flat.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/plan/cross_transfer_frame.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/phases/{shape`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/phases/{star`

### report/beam-shaping/logs/plans/merged_segments_capture_plate_restore_record_20261218.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/phases/{shape`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy`

### report/beam-shaping/logs/plans/merged_segments_capture_readonly_diagnostics_20261218.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/merged_segments_capture`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy`

### report/beam-shaping/logs/plans/merged_segments_capture_runbook_20261217.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/merged_segments_capture/<时间戳`
- ❌ 缺失 `data/debug/merged_segments_capture/preflight_template.json`

### report/beam-shaping/logs/plans/modulation_precheck_postrotation_prereg_20261214.md

- ✅ 存在 `data/capture/halfplane_boundary_20261214/references`

### report/beam-shaping/logs/plans/p4_three_route_plate_list_prereg_20261217.md

- ✅ 存在 `data/capture/multishape_20261210/split.json`
- ✅ 存在 `data/debug/pupil_geometry`
- ❌ 缺失 `data/debug/pupil_geometry/<日期`
- ❌ 缺失 `data/debug/slm_transfer/dyn_phase_matrix_20261120`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/phases`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/radius_scan.json`
- ❌ 缺失 `data/debug/target_phase_inversion_origin_20261211/R{180`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/{star`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/phases/{star`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/phases/{star`

### report/beam-shaping/logs/plans/pupil_boundary_signal_redesign_20261211.md

- ✅ 存在 `data/capture/hwverify_s2b2_20261210`
- ✅ 存在 `data/capture/hwverify_s2b3_20261210`
- ✅ 存在 `data/capture/hwverify_s2b_20261210`
- ✅ 存在 `data/capture/pupil_gate_20261211/occlude_scan_knee_r2`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_20261214.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_20261214_addendum.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`
- ✅ 存在 `data/slm_configs`
- ✅ 存在 `data/slm_configs/slm/22030108.json`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214_addendum.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v3_20261215.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/pupil_knife_v4_`
- ✅ 存在 `data/debug/pupil_knife_v4_20261217`
- ✅ 存在 `data/debug/pupil_knife_v4_20261217/design_check.json`
- ✅ 存在 `data/debug/pupil_knife_v4_20261217/dry_run.json`

### report/beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md

- ❌ 缺失 `data/debug/optical_path_probe/pupil_knife_v4_20261218/20261218_053105Z`
- ❌ 缺失 `data/debug/optical_path_probe/pupil_knife_v4_20261218/20261218_053105Z/optical_path_record.json`
- ✅ 存在 `data/debug/optical_path_probe/pupil_knife_v4_resume_20261219/20261219_072950Z/optical_path_record.json`
- ❌ 缺失 `data/debug/pupil_knife_v4_20261218/device_20261218_053838Z`
- ❌ 缺失 `data/debug/pupil_knife_v4_20261218/device_20261218_053838Z/pupil_knife_v4_device_ready_run.log`
- ✅ 存在 `data/debug/pupil_knife_v4_equivcheck_20261219T060856Z`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_analysis.json`

### report/beam-shaping/logs/plans/pupil_centre_knife_v3_gate_diagnosis_20261216.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry/pupil_knife_v3_device_result.json`

### report/beam-shaping/logs/plans/pupil_d2_verdict_20261221.md

- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1`
- ✅ 存在 `data/debug/pupil_d2_20261221`
- ✅ 存在 `data/slm_geometry_calib.npz`

### report/beam-shaping/logs/plans/pupil_gate_capture_runbook_20261211.md

- ✅ 存在 `data/capture/multishape_20261210/split.json`
- ❌ 缺失 `data/capture/pupil_gate_20261211/capture`
- ❌ 缺失 `data/capture/pupil_gate_20261211/capture/device_release.json`
- ❌ 缺失 `data/capture/pupil_gate_20261211/capture/eval`
- ❌ 缺失 `data/capture/pupil_gate_20261211/capture/manifest.json`
- ❌ 缺失 `data/capture/pupil_gate_20261211/daheng_h3`
- ❌ 缺失 `data/capture/pupil_gate_20261211/daheng_h3/first_frame_timeout.json`
- ❌ 缺失 `data/capture/pupil_gate_20261211/daheng_h3/trigger_causality`
- ✅ 存在 `data/capture/pupil_gate_20261211/dark_baselines`
- ✅ 存在 `data/capture/pupil_gate_20261211/knife_block_depth`
- ✅ 存在 `data/capture/pupil_gate_20261211/occlude_scan_knee`
- ✅ 存在 `data/capture/pupil_gate_20261211/optical_path_diagnostic`
- ❌ 缺失 `data/capture/pupil_gate_20261211/optical_path_diagnostic/optical_path_record.json`
- ❌ 缺失 `data/capture/pupil_gate_20261211/optical_path_validity`
- ❌ 缺失 `data/capture/pupil_gate_20261211/optical_path_validity/<session`
- ❌ 缺失 `data/capture/pupil_gate_20261211/orthogonal_probe`
- ❌ 缺失 `data/capture/pupil_gate_20261211/orthogonal_probe/<session`
- ✅ 存在 `data/capture/pupil_gate_20261211/pupil_remeasure`

### report/beam-shaping/logs/plans/pupil_knife_v4_b2_plateau_model_note_20261217.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/debug/pupil_knife_v4_b2_20261217.json`

### report/beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/pupil_knife_v4_equivcheck_20261219T060856Z`

### report/beam-shaping/logs/plans/pupil_knife_v4_offline_protocol_prereg_20261217.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/pupil_knife_v4_20261217/<UTC`
- ✅ 存在 `data/debug/pupil_knife_v4_20261217/design_check.json`

### report/beam-shaping/logs/plans/pupil_knife_v4_replan_abort_diagnosis_20261219.md

- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z`

### report/beam-shaping/logs/plans/pupil_knife_v4_replan_p2_diagnosis_20261218.md

- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z`

### report/beam-shaping/logs/plans/pupil_remeasure_d2_bench_plan_20261220.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261216/panel_locate/flat.npy`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1/offline_prep/dry_run_default_parity.json`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1/pupil_remeasure/illumination_pupil_20261220_214922.json`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/center_window_448`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/center_window_640`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/orders`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/quad_x_bottom`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/quad_x_top`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/quad_y_left`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/quad_y_right`
- ❌ 缺失 `data/debug/pupil_d2_2026MMDD/step64`
- ❌ 缺失 `data/debug/pupil_d2_<date`
- ✅ 存在 `data/slm_geometry_calib.npz`

### report/beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md

- ✅ 存在 `data/capture/halfplane_boundary_20261216_y_dense1/optical_path_record.json`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/pupil_size/illumination_pupil_20261214_095717.json`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214_c`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261216/panel_locate/flat.npy`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1/device_release.json`
- ❌ 缺失 `data/debug/merged_segments_capture/20261220_run1/g1/20261220_132409Z/exposure_`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1/g1/20261220_132409Z/optical_path_record.json`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1/pupil_remeasure/illumination_pupil_20261220_214922.json`
- ✅ 存在 `data/debug/merged_segments_capture/20261220_run1/pupil_remeasure/recompute`
- ❌ 缺失 `data/debug/pupil_knife_v4_`
- ✅ 存在 `data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json`
- ✅ 存在 `data/slm_geometry_calib.npz`
- ✅ 存在 `data/slm_geometry_calib_20261023.npz`
- ✅ 存在 `data/slm_geometry_calib_20261111.npz`

### report/beam-shaping/logs/plans/shoulder_flat_capture_spec_20261221.md

- ✅ 存在 `data/debug/forward_model_gap_attribution_20261221/round3_bg15_psf_shape_and_step2_candidates.md`
- ❌ 缺失 `data/debug/shoulder_source_probe_2026122X`

### report/beam-shaping/logs/plans/zero_order_suppression_same_exposure_pair_20261215.md

- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_design_check.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_device_ready_dryrun.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_pair_device`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy`

### report/data_reference_inventory.md

- ✅ 存在 `data`
- ✅ 存在 `data/1300-5-enriched.csv`
- ❌ 缺失 `data/analysis/pupil_knife_v3_sim`
- ❌ 缺失 `data/analysis/pupil_knife_v3_sim_fast`
- ✅ 存在 `data/calib`
- ❌ 缺失 `data/calib.npz`
- ❌ 缺失 `data/calib/dark/<CCD`
- ❌ 缺失 `data/calib/dark/<camera_sn`
- ✅ 存在 `data/calib/dark/FJB24112232.npz`
- ✅ 存在 `data/calib/lut`
- ✅ 存在 `data/calib/lut/22030108`
- ❌ 缺失 `data/calib/lut/<SLM`
- ✅ 存在 `data/calibration`
- ✅ 存在 `data/calibration/WFS_M01219666_MLA150M-5C_3_20260915_232849.ref`
- ✅ 存在 `data/calibration/defocus_radius_diagnostic.json`
- ✅ 存在 `data/calibration/defocus_shift_calib_v3.json`
- ✅ 存在 `data/calibration/wfs_light_pupil_probe.json`
- ❌ 缺失 `data/capture/<新批次`
- ✅ 存在 `data/capture/closed_loop_shaping_ab_20261207_g1`
- ✅ 存在 `data/capture/halfplane_boundary_20261215_y`
- ✅ 存在 `data/capture/halfplane_boundary_20261216_y_dense1`
- ✅ 存在 `data/capture/hwverify_20261209T014150Z`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d0_devices.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d1/d1_figure.png`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d1/d1_summary.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d2/d2_summary.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d3/d3_summary.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/s1b_run.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/s1b_run.log`
- ❌ 缺失 `data/capture/hwverify_s1b_20261209T043438Z、halfplane_boundary_20261214、hwverify_s1b_rerun_20261214`
- ✅ 存在 `data/capture/hwverify_s1b_rerun_20261214/d0_devices.json`
- ✅ 存在 `data/capture/hwverify_s2a_run_20261210T095540`
- ❌ 缺失 `data/capture/hwverify_s2a_run_20261210T095540/{beam_state.json`
- ❌ 缺失 `data/capture/hwverify_s2a_run_ext_20261210T130130.plog.txt:85`
- ✅ 存在 `data/capture/motivation`
- ✅ 存在 `data/capture/multishape_20261210`
- ❌ 缺失 `data/capture/multishape_20261210/holdout`
- ✅ 存在 `data/capture/multishape_20261210/split.json`
- ✅ 存在 `data/capture/multishape_20261210/stage3_manifest.json`
- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261215`
- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261216`
- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261216.log`
- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261216/panel_gate.json`
- ✅ 存在 `data/capture/pupil_gate_20261211/dark_baselines`
- ✅ 存在 `data/capture/pupil_gate_20261211/occlude_scan_knee_r2/knee/frames`
- ✅ 存在 `data/capture/pupil_gate_20261211/occlude_scan_knee_r2/knee/phases`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261211`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knee`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215/knife_r1_diagnosis.json`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`
- ❌ 缺失 `data/capture/pupil_geom_rotation_20261214_c/（C`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261216`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216/config.json`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216/device_release.json`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216/pupil_knife_v3_device_ready_run.log`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_exit.txt`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry/pupil_knife_v3_device_result.json`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_stdout.log`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/camera_serial_preverify.json`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/manifest.json`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/run8_capture_stats.json`
- ✅ 存在 `data/capture/run8_e1e2e3_deviceverify_r3_20261208`
- ✅ 存在 `data/capture/run8_e1e2e3_deviceverify_r3_20261208/amplitude_abba_analysis.json`
- ❌ 缺失 `data/capture/slm_readonly_recheck_20261215`
- ✅ 存在 `data/capture/slm_readonly_status_20261215/20261215T022221Z`
- ✅ 存在 `data/capture/slm_readonly_status_20261215_disp2/20261215T023055Z`
- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks`
- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks/dark-exp-0.08ms.npz`
- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks/manifest.json`
- ❌ 缺失 `data/ccd_configs/）`
- ✅ 存在 `data/checkpoint`
- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/.device.lock`
- ❌ 缺失 `data/debug/<脚本名`
- ❌ 缺失 `data/debug/_quarantine_20261022_mixed`
- ❌ 缺失 `data/debug/_quarantine_20261022_mixed/hw_zernike_sweep_20261022/zernike_order_nmax3/summary.json`
- ❌ 缺失 `data/debug/alignment_probe/20261019_focus_coma`
- ❌ 缺失 `data/debug/alignment_probe/20261019_focus_coma_verify`
- ❌ 缺失 `data/debug/alignment_probe/20261019_realign`
- ✅ 存在 `data/debug/amplitude_gate_recalib_20261208/evidence.json`
- ❌ 缺失 `data/debug/analyze_transfer_direction/anchored_20261023_2002`
- ❌ 缺失 `data/debug/analyze_transfer_response/ladder_20261023_1952`
- ✅ 存在 `data/debug/attrib_ee_mismatch_20261204/attribution.json`
- ❌ 缺失 `data/debug/beam_extent`
- ❌ 缺失 `data/debug/bench_settings`
- ❌ 缺失 `data/debug/bench_settings/20261017_ladder_diag.log`
- ❌ 缺失 `data/debug/bench_settings/exposure_probe/20261024_110551.json`
- ❌ 缺失 `data/debug/bench_settings/focus_probe`
- ❌ 缺失 `data/debug/bench_settings/focus_probe/slm1_20261020_093932.json`
- ❌ 缺失 `data/debug/bench_stability`
- ❌ 缺失 `data/debug/bench_stability_20261001_164458/bench_stability_`
- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956`
- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956/frozen_parameters.json`
- ❌ 缺失 `data/debug/capture_transfer_response/ladder_20261023_1952`
- ✅ 存在 `data/debug/closed_loop_timing_20261127_refit1b`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda/promoted_0016`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda/promoted_0016_reg20261128/frozen_parameters.json`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda/rounds.jsonl`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation/rounds.jsonl`
- ✅ 存在 `data/debug/continuous_cone055_20261103.npy`
- ❌ 缺失 `data/debug/continuous_cone_scan_20261103/scan.json`
- ✅ 存在 `data/debug/continuous_shaping_20261128/session_20261128_101201`
- ✅ 存在 `data/debug/continuous_shaping_20261128/session_20261128_101201/analysis`
- ✅ 存在 `data/debug/continuous_shaping_20261128/session_20261128_101201/analysis/lane_patch/lane_20261128.diff`
- ❌ 缺失 `data/debug/continuous_shaping_20261128/session_20261128_101201（9`
- ✅ 存在 `data/debug/continuous_shaping_20261128/session_20261130_010137`
- ❌ 缺失 `data/debug/continuous_shaping_<日期`
- ✅ 存在 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`
- ✅ 存在 `data/debug/daheng_probe_20261208T134354Z`
- ✅ 存在 `data/debug/daheng_trigger_causality_20261208T141800Z`
- ✅ 存在 `data/debug/daheng_trigger_causality_20261208T143229Z`
- ❌ 缺失 `data/debug/defocus_differentiable/20261023_101822`
- ❌ 缺失 `data/debug/defocus_differentiable/20261023_101822/manifest_checksums.json`
- ❌ 缺失 `data/debug/defocus_differentiable/<本地时间戳`
- ✅ 存在 `data/debug/differentiable_opt`
- ❌ 缺失 `data/debug/differentiable_opt/20261022_213000`
- ❌ 缺失 `data/debug/differentiable_opt/20261022_213000/animation`
- ❌ 缺失 `data/debug/differentiable_opt/20261022_213000/animation/frames.csv`
- ✅ 存在 `data/debug/differentiable_opt/20261116_114424`
- ✅ 存在 `data/debug/differentiable_opt/20261116_114424/run_config.json`
- ✅ 存在 `data/debug/differentiable_opt/20261117_022658`
- ✅ 存在 `data/debug/differentiable_opt/fidelity_ladder_20261117_022400`
- ❌ 缺失 `data/debug/differentiable_opt/fidelity_ladder_<timestamp`
- ❌ 缺失 `data/debug/differentiable_opt/fidelity_ladder_model`
- ❌ 缺失 `data/debug/differentiable_opt/fidelity_ladder_runtime`
- ❌ 缺失 `data/debug/differentiable_opt/gs_20261023_092501`
- ❌ 缺失 `data/debug/differentiable_opt/kaxis_screening_20261123/screening.{json`
- ❌ 缺失 `data/debug/differentiable_opt/multistart_batch_20261116.{json`
- ❌ 缺失 `data/debug/differentiable_opt/phase_monotonicity_20261116.{json`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01/run_config.json`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02/run_config.json`
- ❌ 缺失 `data/debug/differentiable_opt/rep_0_20261023_095038`
- ❌ 缺失 `data/debug/differentiable_opt/rep_1_20261023_095038`
- ❌ 缺失 `data/debug/differentiable_opt/rep_2_20261023_095038`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118/fresh_checkpoint.json`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118/hybrids/hybrid_oldgeom_resid.gate.json`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118/hybrids/hybrid_oldgeom_resid.json`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118/hybrids_320/hybrid_oldgeom_resid.json`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118/run.log`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118/zernike_fresh_residual_amp02_amp05.json`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118、data/debug/hybrid_intensity_gate_20261118`
- ✅ 存在 `data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z`
- ✅ 存在 `data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json`
- ✅ 存在 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z`
- ✅ 存在 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z/report.json`
- ✅ 存在 `data/debug/dual_weight_loop_20261214`
- ✅ 存在 `data/debug/dual_weight_loop_full_20261214`
- ✅ 存在 `data/debug/dual_weight_offline_20261215/20261215T154325Z`
- ✅ 存在 `data/debug/dual_weight_offline_20261216/20261216T031600Z`
- ✅ 存在 `data/debug/efficiency_match/20261123_050735Z/analysis.json`
- ❌ 缺失 `data/debug/fit_transfer_multishape/current_20261023_1933`
- ❌ 缺失 `data/debug/fit_transfer_multishape/current_20261023_1933/frozen_parameters.json`
- ❌ 缺失 `data/debug/fit_transfer_multishape/exact_grid_20261023_1935`
- ❌ 缺失 `data/debug/fit_transfer_multishape/exact_grid_20261023_1935/iterations.pkl`
- ❌ 缺失 `data/debug/fit_transfer_multishape/exact_grid_20261023_1935/result.json`
- ❌ 缺失 `data/debug/fit_transfer_multishape/history_20261023_1925`
- ❌ 缺失 `data/debug/fit_transfer_multishape/history_20261023_1935_r2`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_bitdepth12/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_delta512/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_roi200/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_windowsum/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_windowsum_c/flip_gray_sweep_summary.csv`
- ❌ 缺失 `data/debug/focus_gate_check/<UTC戳`
- ✅ 存在 `data/debug/forward_baseline_20261210`
- ✅ 存在 `data/debug/forward_baseline_20261210/bench_verify`
- ✅ 存在 `data/debug/forward_baseline_20261210/diag_main_ckpt_20261210.md`
- ✅ 存在 `data/debug/forward_baseline_20261210/pilot`
- ✅ 存在 `data/debug/forward_baseline_20261210/stage3`
- ✅ 存在 `data/debug/forward_baseline_20261210/stage3/per_sample.json`
- ✅ 存在 `data/debug/forward_baseline_20261210/stage3_diag`
- ❌ 缺失 `data/debug/forward_baseline_20261210/{pilot`
- ✅ 存在 `data/debug/forward_origin_20261211/verification.json`
- ✅ 存在 `data/debug/forward_recalib_apply_20261210/validation.json`
- ✅ 存在 `data/debug/forward_review_20261202/panel_preflight/20261202T050446Z`
- ✅ 存在 `data/debug/gate_psf_matrix_20261210/matrix.json`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/session_20261203_132059`
- ❌ 缺失 `data/debug/gs_phase_uniformity/20261015_gradient_probe_1`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_092934`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_093042`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_093916`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_100342`
- ❌ 缺失 `data/debug/gsnet_hybrid_camera/20261013_101118_581856`
- ❌ 缺失 `data/debug/gsnet_hybrid_camera/20261013_101248_554998`
- ❌ 缺失 `data/debug/gsnet_hybrid_infer/20261013_094228_032239`
- ❌ 缺失 `data/debug/gsnet_hybrid_infer/20261013_094258_729530`
- ❌ 缺失 `data/debug/gsnet_hybrid_infer/20261013_100454_477105`
- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_noise_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/groups_manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261020/n`
- ❌ 缺失 `data/debug/hw_groups_20261020/plan_all.json`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax11`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax11/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax15`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax15/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax20`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax20/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax25`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax25/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax3`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax4`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax6`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax6/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax8`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax8/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_noise_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_noise_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_noise_hw_gs/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/focus_calibration`
- ❌ 缺失 `data/debug/hw_groups_20261021/focus_calibration/slm1_20261021_154749.json`
- ❌ 缺失 `data/debug/hw_groups_20261021/groups_manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261021/manifest.json/n`
- ❌ 缺失 `data/debug/hw_groups_20261021/n`
- ❌ 缺失 `data/debug/hw_groups_20261021/n曝光`
- ❌ 缺失 `data/debug/hw_groups_20261021/plan.json`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_002.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_003.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_004.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_005.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_006.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_007.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_008.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_009.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_002.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_003.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_004.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_005.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_006.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_007.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_008.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_009.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_010.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_011.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_012.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_013.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_014.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_015.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_016.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_017.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_018.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_019.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_020.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_021.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_022.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_023.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_002.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_003.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_004.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_005.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_006.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_007.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_008.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_009.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_010.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_011.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_012.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_013.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_014.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_015.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_016.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_017.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_018.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_019.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_020.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_021.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_022.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_023.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_024.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_025.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_026.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_027.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_028.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_029.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration/slm1_20261022_105213.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration/slm1_20261022_115811.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration/slm1_20261022_142207.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/groups_manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/manifest.json/n`
- ❌ 缺失 `data/debug/hw_groups_20261022/n曝光`
- ❌ 缺失 `data/debug/hw_groups_20261022/plan.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_128/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_128/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_16/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_16/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_24/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_32/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_32/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_40/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_48/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_64/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_64/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_96/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/selected.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_100/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1000/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1000/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1100/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1200/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1200/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1200/pupil_phase.npy`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1300/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1400/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1500/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1500/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1600/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1700/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1700/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_200/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_200/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_300/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_400/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_500/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_600/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_600/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_700/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_800/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_900/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_10/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_11/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_12/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_12/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_13/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_14/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_15/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_16/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_17/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_18/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_19/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_19/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_20/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_21/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_22/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_23/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_24/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_25/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_26/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_27/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_28/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_29/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_30/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_30/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_7/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_7/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_8/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_9/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_002.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_005.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_007.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_001.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_005.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_008.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_009.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_011.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_014.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_017.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_011.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_018.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_023.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/blaze_32/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/blaze_40/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/blaze_48/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/nmax_17/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/nmax_18/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/nmax_19/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/blaze_32/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/blaze_40/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/blaze_48/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/nmax_17/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/nmax_18/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/nmax_19/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261030_gs1000`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261030_gs1000/blaze/metrics_00X.json`
- ✅ 存在 `data/debug/hw_window_20261120b`
- ❌ 缺失 `data/debug/hw_window_20261120b/issue238_sweep`
- ❌ 缺失 `data/debug/hw_window_20261120b/issue238_sweep/analysis`
- ❌ 缺失 `data/debug/hw_window_20261120b/issue247_geometry`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/axis_mapping_status.json`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0000_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0001_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0002_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0003_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0044_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0045_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0046_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0047_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0048_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0049_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0050_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0051_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0052_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0053_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0054_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0055_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0056_blaze2d_px192_py128_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0057_blaze2d_px192_py128_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0058_blaze2d_px192_py128_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0059_blaze2d_px192_py128_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_attribution`
- ✅ 存在 `data/debug/hw_window_20261130_dir_full`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r1_flat`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r2_flat`
- ✅ 存在 `data/debug/hw_window_20261130_panel_state_retry1/20261201T021432Z/panel_state_dump.json`
- ✅ 存在 `data/debug/hw_window_20261130_route_retry1/stage_p_panel_routing`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.json/n[done`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/manifest.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/after_nmax11.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/before_nmax11.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/best_phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/fit_coefficients_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/spgd_nmax11.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/after_nmax15.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/before_nmax15.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/best_phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/fit_coefficients_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/spgd_nmax15.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/summary.json/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/after_nmax20.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/before_nmax20.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/best_phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/fit_coefficients_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/spgd_nmax20.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/summary.json/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/after_nmax25.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/before_nmax25.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/best_phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/fit_coefficients_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/spgd_nmax25.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/summary.json/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/after_nmax3.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/before_nmax3.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/best_phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/fit_coefficients_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/spgd_nmax3.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/after_nmax4.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/before_nmax4.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/fit_coefficients_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/spgd_nmax4.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/after_nmax6.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/before_nmax6.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/best_phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/fit_coefficients_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/spgd_nmax6.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/after_nmax8.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/before_nmax8.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/best_phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/fit_coefficients_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/spgd_nmax8.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/summary.json`
- ❌ 缺失 `data/debug/hybrid_intensity_gate_20261118/test_candidate`
- ❌ 缺失 `data/debug/hybrid_intensity_gate_20261118/test_candidate/result.json`
- ❌ 缺失 `data/debug/ideal_path_static_test/20261117_195803`
- ❌ 缺失 `data/debug/issue229_structured_probes`
- ❌ 缺失 `data/debug/issue229_structured_probes/p0_results.json`
- ❌ 缺失 `data/debug/issue230_refeed/analysis/_refeed_models.py`
- ❌ 缺失 `data/debug/issue230_refeed/run01`
- ❌ 缺失 `data/debug/issue235_beam_center/diff_20261117_170647_v2/summary.json`
- ❌ 缺失 `data/debug/issue235_beam_center/run_20261110_223351`
- ❌ 缺失 `data/debug/issue235_center_20261117`
- ❌ 缺失 `data/debug/issue235_center_20261117/flat.npy`
- ❌ 缺失 `data/debug/issue235_center_20261117/summary.json`
- ❌ 缺失 `data/debug/issue235_model_fill_20261117`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/crosstalk_meta.json`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/00_block3_pi.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/00_flat.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/00_single_pi.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/01_block3_pi.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/01_flat.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/01_single_pi.npy`
- ❌ 缺失 `data/debug/issue247_analysis_20261117`
- ✅ 存在 `data/debug/issue247_panel_20261128`
- ✅ 存在 `data/debug/issue247_panel_20261128/analysis.json`
- ❌ 缺失 `data/debug/issue247_panel_20261128/stage_p_panel_routing`
- ❌ 缺失 `data/debug/issue247_tilt_20261117`
- ✅ 存在 `data/debug/issue247_zero_order_calib_20261212`
- ✅ 存在 `data/debug/jepa`
- ✅ 存在 `data/debug/jepa/supplement_task_a_disturbances`
- ✅ 存在 `data/debug/jepa/supplement_task_b_disturbances`
- ❌ 缺失 `data/debug/jepa/task_a_arms_seed{0..4`
- ✅ 存在 `data/debug/jepa/task_a_baseline`
- ✅ 存在 `data/debug/jepa/task_a_baseline_frozen`
- ✅ 存在 `data/debug/jepa/task_a_baseline_frozen/baseline_metrics.json`
- ✅ 存在 `data/debug/jepa/task_b_data/oracle_check.json`
- ✅ 存在 `data/debug/jepa/task_b_data/solvable_subset.json`
- ✅ 存在 `data/debug/jepa/task_b_data/splits.json`
- ❌ 缺失 `data/debug/jepa/task_b_seed{0..4`
- ❌ 缺失 `data/debug/knife_block_20261111`
- ❌ 缺失 `data/debug/light_level_probe`
- ❌ 缺失 `data/debug/local_forward_cone_20261103_2242b`
- ❌ 缺失 `data/debug/local_forward_cone_NEW`
- ❌ 缺失 `data/debug/local_forward_cone_full_hw_20261104_1130`
- ❌ 缺失 `data/debug/local_forward_cone_hw_20261104_1115`
- ❌ 缺失 `data/debug/local_forward_ring_20261103_2230`
- ❌ 缺失 `data/debug/lut_checker_20261111`
- ❌ 缺失 `data/debug/lut_checker_20261111/order_reconstruction_v4.json`
- ❌ 缺失 `data/debug/lut_checker_cells_20261111`
- ❌ 缺失 `data/debug/mil_transfer_rounds_20261130_square_autoexp/session`
- ✅ 存在 `data/debug/mil_transfer_rounds_20261201_square_autoexp`
- ❌ 缺失 `data/debug/mil_transfer_rounds_20261201_square_autoexp/session`
- ✅ 存在 `data/debug/mil_transfer_rounds_20261202_corrected_01`
- ✅ 存在 `data/debug/mil_transfer_rounds_20261202_corrected_01/session`
- ❌ 缺失 `data/debug/model_in_loop_auto/20261019_camera_reposition`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_164549/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_164549/manifest.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170435/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/baseline_a/slm_model_in_loop/20261021_170726/panel_scan/summary.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/manifest.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/bench_geometry.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/best_phase.npy`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/failure.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/fitted_coefficients.npy`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/handoff_summary.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/model_error_terms.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/preflight/flat.npz`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/probes/manifest.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/run_config.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/source_amplitude.npy`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/large_1000/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/manifest.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_133250`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_164859/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_{133250`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/<会话`
- ✅ 存在 `data/debug/model_in_loop_hw_collect`
- ❌ 缺失 `data/debug/model_in_loop_hw_collect/20261025`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123031/model_in_loop_hw_collect_20261025_123031.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123037/model_in_loop_hw_collect_20261025_123037.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123042/model_in_loop_hw_collect_20261025_123042.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123048/model_in_loop_hw_collect_20261025_123048.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123116/model_in_loop_hw_collect_20261025_123116.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123151/model_in_loop_hw_collect_20261025_123151.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123157/model_in_loop_hw_collect_20261025_123157.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123202/model_in_loop_hw_collect_20261025_123202.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123208/model_in_loop_hw_collect_20261025_123208.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123738/model_in_loop_hw_collect_20261025_123738.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123745/model_in_loop_hw_collect_20261025_123745.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123750/model_in_loop_hw_collect_20261025_123750.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123756/model_in_loop_hw_collect_20261025_123756.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123826/model_in_loop_hw_collect_20261025_123826.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123902/model_in_loop_hw_collect_20261025_123902.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123908/model_in_loop_hw_collect_20261025_123908.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123913/model_in_loop_hw_collect_20261025_123913.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123919/model_in_loop_hw_collect_20261025_123919.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150515/model_in_loop_hw_collect_20261025_150515.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150519/model_in_loop_hw_collect_20261025_150519.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150523/model_in_loop_hw_collect_20261025_150523.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150528/model_in_loop_hw_collect_20261025_150528.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150550/model_in_loop_hw_collect_20261025_150550.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150621/model_in_loop_hw_collect_20261025_150621.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150626/model_in_loop_hw_collect_20261025_150626.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150630/model_in_loop_hw_collect_20261025_150630.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150635/model_in_loop_hw_collect_20261025_150635.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151210/model_in_loop_hw_collect_20261025_151210.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151214/model_in_loop_hw_collect_20261025_151214.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151218/model_in_loop_hw_collect_20261025_151218.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151223/model_in_loop_hw_collect_20261025_151223.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151245/model_in_loop_hw_collect_20261025_151245.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151316/model_in_loop_hw_collect_20261025_151316.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151321/model_in_loop_hw_collect_20261025_151321.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151325/model_in_loop_hw_collect_20261025_151325.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151329/model_in_loop_hw_collect_20261025_151329.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171033/model_in_loop_hw_collect_20261025_171033.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171036/model_in_loop_hw_collect_20261025_171036.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171040/model_in_loop_hw_collect_20261025_171040.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171044/model_in_loop_hw_collect_20261025_171044.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171106/model_in_loop_hw_collect_20261025_171106.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171135/model_in_loop_hw_collect_20261025_171135.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171139/model_in_loop_hw_collect_20261025_171139.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171143/model_in_loop_hw_collect_20261025_171143.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171148/model_in_loop_hw_collect_20261025_171148.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172907/model_in_loop_hw_collect_20261025_172907.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172911/model_in_loop_hw_collect_20261025_172911.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172915/model_in_loop_hw_collect_20261025_172915.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172920/model_in_loop_hw_collect_20261025_172920.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172942/model_in_loop_hw_collect_20261025_172942.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173012/model_in_loop_hw_collect_20261025_173012.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173017/model_in_loop_hw_collect_20261025_173017.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173021/model_in_loop_hw_collect_20261025_173021.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173026/model_in_loop_hw_collect_20261025_173026.pkl`
- ❌ 缺失 `data/debug/model_in_loop_hw_runbook/20261019_corrected_geometry`
- ✅ 存在 `data/debug/model_in_loop_hw_sweep/20261019_105952`
- ❌ 缺失 `data/debug/model_in_loop_hw_sweep_20260930_171003/20260930_171003/model_in_loop_hw_sweep_20260930_171003_20260930_171003.json`
- ✅ 存在 `data/debug/model_refit_20261127`
- ✅ 存在 `data/debug/model_refit_20261127/anchor_normalization_audit_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/b_validation_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/fit_full_1`
- ✅ 存在 `data/debug/model_refit_20261127/fit_full_2`
- ✅ 存在 `data/debug/model_refit_20261127/short_chain_1`
- ✅ 存在 `data/debug/model_refit_20261127/short_chain_1/model_refit_capture_record.json`
- ✅ 存在 `data/debug/model_refit_20261127/short_chain_1_fit`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_exposure_diag_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_20261127_displayed.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_compat_check.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_retry_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_recapture_1`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_recapture_retry_1`
- ❌ 缺失 `data/debug/multishape_forward`
- ❌ 缺失 `data/debug/multishape_forward/<会话时间戳`
- ❌ 缺失 `data/debug/multishape_forward/rectangle08_20261023_191444`
- ❌ 缺失 `data/debug/multishape_forward/square_20261023_181846`
- ❌ 缺失 `data/debug/multishape_forward/square_20261023_182153`
- ❌ 缺失 `data/debug/multishape_forward/star08_20261023_191213`
- ❌ 缺失 `data/debug/multishape_forward/triangle08_20261023_191105`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/ablate_direction_failure_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/cross_mode_match_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/defocus_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/eval_direction_gate_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/eval_intensity_no_residual_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/eval_intensity_zero_step_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/noise_budget_direction_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/pc1_sign_check_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/response_rank_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/scale_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/sigma_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/window_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_geoinit`
- ✅ 存在 `data/debug/offline_sota_bench_20261210`
- ✅ 存在 `data/debug/opt_path_diag/focus_20261110_230338`
- ✅ 存在 `data/debug/opt_path_diag/run2_20261110_231255`
- ✅ 存在 `data/debug/opt_path_diag/run2_20261110_231255/summary.json`
- ✅ 存在 `data/debug/opt_path_diag/run_20261110_230000`
- ✅ 存在 `data/debug/optical_path_probe`
- ✅ 存在 `data/debug/optical_path_probe/20261022_084725Z`
- ✅ 存在 `data/debug/optical_path_probe/20261022_084725Z/optical_path_probe.json`
- ✅ 存在 `data/debug/optical_path_probe/20261028_083057Z`
- ❌ 缺失 `data/debug/optical_path_probe/e1_highexp_20261202`
- ❌ 缺失 `data/debug/optical_path_probe/e1_run2_20261202`
- ✅ 存在 `data/debug/optical_path_probe/gs_control_1000px/20261030_031154Z`
- ✅ 存在 `data/debug/optical_path_probe/gs_control_1000px/20261030_031154Z/optical_path_probe.json`
- ❌ 缺失 `data/debug/optical_path_probe/hmws_zernike_probe_20261124/20261124_140809Z/optical_path_probe.json`
- ✅ 存在 `data/debug/optical_path_probe/ideal_path_static_test/20261117_114249Z`
- ✅ 存在 `data/debug/optical_path_probe/issue247_attribution_20261123/20261124_011148Z/optical_path_record.json`
- ✅ 存在 `data/debug/optical_path_probe/model_refit_gate_20261127/20261127_090658Z`
- ✅ 存在 `data/debug/optical_path_probe/originfix_gate_20261127/20261127_074958Z`
- ❌ 缺失 `data/debug/optical_path_probe/pupil_b_20261203b/optical_path_record.json`
- ✅ 存在 `data/debug/optical_path_probe/pupil_knife_v4_resume_20261219/20261219_072950Z/optical_path_record.json`
- ❌ 缺失 `data/debug/optical_path_probe/repro1200_precheck/20261109_071503Z/optical_path_probe.json`
- ✅ 存在 `data/debug/optical_path_probe/retry_20261029/20261029_013227Z/optical_path_probe.json`
- ❌ 缺失 `data/debug/optical_path_probe/transfer_mil_20261118`
- ❌ 缺失 `data/debug/optical_path_probe/transfer_mil_20261118/20261118_064401Z`
- ❌ 缺失 `data/debug/optical_path_validity/aperture_closed_retry_20261109_20261109_190027/20261109_110034Z/optical_path_probe.json`
- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261204T131654Z`
- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261204T134224Z`
- ❌ 缺失 `data/debug/panel_double_read_gate_20261204/20261204T135023Z_after_powercycle`
- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261205T014849Z`
- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261205T014849Z/panel_gate.json`
- ✅ 存在 `data/debug/panel_raw_after_restart_20261204T142000Z`
- ✅ 存在 `data/debug/panel_raw_after_restart_20261204T142000Z/20261204T142001Z/panel_state_dump.json`
- ✅ 存在 `data/debug/panel_raw_after_wakeup_20261204T145139Z`
- ✅ 存在 `data/debug/panel_raw_after_wakeup_20261204T145139Z/20261204T145914Z`
- ✅ 存在 `data/debug/panel_raw_after_wakeup_20261204T145139Z/20261204T145914Z/panel_state_dump.json`
- ❌ 缺失 `data/debug/panel_state_dump_20261128/20261128T082157Z`
- ❌ 缺失 `data/debug/parallel_candidates_20261117`
- ✅ 存在 `data/debug/phase_gate_ablation_20261217`
- ✅ 存在 `data/debug/phase_gate_ablation_20261217/evidence.json`
- ✅ 存在 `data/debug/physical_fidelity_20261214/audit.json`
- ✅ 存在 `data/debug/physical_fidelity_20261214/pytest_scoped.xml`
- ❌ 缺失 `data/debug/physical_forward_defocus`
- ❌ 缺失 `data/debug/physical_forward_defocus/<YYYYMMDD_HHMMSS`
- ❌ 缺失 `data/debug/physical_forward_defocus/alignment_20261022_1812/focus.json`
- ❌ 缺失 `data/debug/physical_forward_defocus/capture_after_focus_20261023_145446/seed_probe000.npy`
- ❌ 缺失 `data/debug/physical_forward_defocus/sampling_followup_evidence_20261022.json`
- ✅ 存在 `data/debug/pinn_shaper_preflight_20261216.json`
- ✅ 存在 `data/debug/pupil_geometry/20261211`
- ✅ 存在 `data/debug/pupil_geometry/20261211/pupil_geometry_decision.json`
- ✅ 存在 `data/debug/pupil_knife_v4_equivcheck_20261219T060856Z`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v8/probe_exposure_plan.json`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T050059Z`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T062558Z`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/attribution_diagnostic.json`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/merged_diagnostic_v2_replay.json`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_analysis.json`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_profiles.json`
- ✅ 存在 `data/debug/pupil_size_20261202`
- ✅ 存在 `data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json`
- ✅ 存在 `data/debug/r1_sampling_convergence/20261218`
- ❌ 缺失 `data/debug/r1_sampling_convergence/20261218/figures/zero_fill_fft`
- ✅ 存在 `data/debug/r1_sampling_convergence/20261218/figures/zero_fill_fft1024.png`
- ✅ 存在 `data/debug/r1_sampling_convergence/20261218/measurements.json`
- ✅ 存在 `data/debug/r2_r3_r6_offline/20261218`
- ✅ 存在 `data/debug/r2_r3_r6_offline/20261218/axis_swap_investigation.json`
- ✅ 存在 `data/debug/r2_r3_r6_offline/20261218/candidate_observation_equation.json`
- ✅ 存在 `data/debug/r5_psf_design_20261218`
- ✅ 存在 `data/debug/r5_psf_design_20261218/r5_psf_criteria_design.json`
- ❌ 缺失 `data/debug/registration_replay_20261103/replay_2d_registration_1103.json`
- ✅ 存在 `data/debug/sim2f_defocus_zoom_scan_20261102.json`
- ❌ 缺失 `data/debug/sim2f_fov`
- ❌ 缺失 `data/debug/sim2f_fov/analysis`
- ❌ 缺失 `data/debug/sim2f_fov/plan.json`
- ❌ 缺失 `data/debug/sim2f_fov_calib`
- ❌ 缺失 `data/debug/sim2f_fov_calib/calibration`
- ❌ 缺失 `data/debug/sim2f_fov_calib/calibration_transfer`
- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102`
- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102/calibration.json`
- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102/calibration.npz`
- ❌ 缺失 `data/debug/sim2f_fov_dryrun_aligned_20261102`
- ❌ 缺失 `data/debug/sim2f_fov_hw_20261102`
- ❌ 缺失 `data/debug/sim2f_fov_hw_20261103`
- ❌ 缺失 `data/debug/sim2f_fov_hw_20261103_210641`
- ❌ 缺失 `data/debug/sim2f_fov_hw_refine_ring_20261103_091657`
- ❌ 缺失 `data/debug/sim2f_fov_refine_<target`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_$(Get-Date`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_eff_1103_210858`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_effalign_1103_211304`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_gsringcentre_1103`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_raw16_1103_211433`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_{raw16`
- ❌ 缺失 `data/debug/sim2f_physical_residual/calib_20261102`
- ❌ 缺失 `data/debug/sim2f_shape_trials_production_20261102_supported`
- ❌ 缺失 `data/debug/sim2f_zero_order_diag_20261103_215142`
- ❌ 缺失 `data/debug/sim_calib_abba_20261001_163743/sim_calib_abba_`
- ❌ 缺失 `data/debug/sim_vs_hw_20261022`
- ❌ 缺失 `data/debug/sim_vs_hw_20261023_v2`
- ✅ 存在 `data/debug/slm_bench_calibration/20261026_091101/panel_scan`
- ❌ 缺失 `data/debug/slm_disturbance_compare/20261013_165039`
- ❌ 缺失 `data/debug/slm_disturbance_compare/20261013_165039/disturbance.json`
- ❌ 缺失 `data/debug/slm_disturbance_compare/20261013_165039/disturbance_panel_rad.npy`
- ❌ 缺失 `data/debug/slm_exposure_analysis/20261013_1935`
- ❌ 缺失 `data/debug/slm_exposure_analysis/20261013_1935/analysis_pixelwise.json`
- ❌ 缺失 `data/debug/slm_exposure_analysis/20261013_1935/analysis_with_repeat.json`
- ❌ 缺失 `data/debug/slm_flat_stability/20261015_152929`
- ❌ 缺失 `data/debug/slm_flat_stability/20261016_model_in_loop_preflight`
- ❌ 缺失 `data/debug/slm_gs_refine`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_173710`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_174456`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_174627`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_175632`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_175810`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_175929`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222/forward_diagnostic.json`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_100441/replay/00_flat.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_100441/replay/02_best.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_143035/replay/00_flat.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_143035/replay/02_best.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_{100441`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205654/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205654/slm_gs_refine_20261015_205654.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205848/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205848/slm_gs_refine_20261015_205848.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210048/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210048/slm_gs_refine_20261015_210048.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210155/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210155/slm_gs_refine_20261015_210155.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_211345/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_211345/best_phase.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_211345/slm_gs_refine_20261015_211345.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_213818`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_213818/replay_uniformity`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_issue_comparison`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_issue_comparison/summary.json`
- ❌ 缺失 `data/debug/slm_gs_refine/<ts`
- ❌ 缺失 `data/debug/slm_gs_refine/<时间戳`
- ❌ 缺失 `data/debug/slm_gs_refine/<运行时间`
- ❌ 缺失 `data/debug/slm_gsnet_square_20261001_160808`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_1943_seed_20261013`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_2015_new_session/phase_bandwidth_paired.csv`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_2015_new_session/psf_paired.csv`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_phase_bandwidth_trial/paired_holdouts.csv`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_psf_trial/paired_observable_holdouts.csv`
- ❌ 缺失 `data/debug/slm_model_compare/20261014_5shape_seed_20261013_verified`
- ❌ 缺失 `data/debug/slm_model_in_loop`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_105911/bench_geometry.json`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_110921`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_111258`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_112034`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_113152`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650/best_far_field.png`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_142415`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_145819/best_far_field.png`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_145819/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341/best_far_field.png`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341/panel_scan`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152831`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_173039`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_173230`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_174628`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_174740`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_201100`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_201229`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_202804`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203426`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203553`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203702`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203905`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_204410`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_210403/preflight`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105041/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105205/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105339/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105438/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105535/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_110203/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_110305/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_170820/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171043/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171219/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171301/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171340/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_refit_analysis/paired_holdouts.json`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261016_173002`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261016_174330`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_094121`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_094121/panel_scan`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_100334`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_100334/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103208`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103208/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103259/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103347/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_110323`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_110323/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_111359/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_111941`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_111941/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/<ts`
- ❌ 缺失 `data/debug/slm_model_in_loop/<时间戳`
- ❌ 缺失 `data/debug/slm_model_in_loop/exposure_drift_20261013_1547`
- ❌ 缺失 `data/debug/slm_model_in_loop/exposure_flat_20261013_191614`
- ❌ 缺失 `data/debug/slm_model_in_loop/panel_scan_20261013_2003`
- ❌ 缺失 `data/debug/slm_model_in_loop/panel_scan_fine_20261013_2005`
- ❌ 缺失 `data/debug/slm_model_in_loop/panel_scan_vertical_20261013_2007`
- ❌ 缺失 `data/debug/slm_model_in_loop/short_exposure_20261013_1553`
- ❌ 缺失 `data/debug/slm_model_in_loop/short_exposure_shaped_20261013_1558`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_154143`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_160630_fixed040`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_1733_four_vs_two`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_1748_disturbed_four_vs_two`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_2013_warm_vs_cold`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/05_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/05_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/05_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/05_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1745_soft_edge_abba`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/<ts`
- ❌ 缺失 `data/debug/slm_panel_locate/20261015_152101`
- ❌ 缺失 `data/debug/slm_pib_`
- ❌ 缺失 `data/debug/slm_pib_hw_20260929`
- ❌ 缺失 `data/debug/slm_pib_online`
- ❌ 缺失 `data/debug/slm_pib_online/<ts`
- ❌ 缺失 `data/debug/slm_pib_pearson`
- ❌ 缺失 `data/debug/slm_pib_shape_20260926_175334`
- ❌ 缺失 `data/debug/slm_transfer`
- ❌ 缺失 `data/debug/slm_transfer/$(Get-Date`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/capture`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/fit`
- ❌ 缺失 `data/debug/slm_transfer/20261104_192122/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/20261105_173655`
- ❌ 缺失 `data/debug/slm_transfer/20261105_173655/rounds.json`
- ❌ 缺失 `data/debug/slm_transfer/20261107_135252`
- ❌ 缺失 `data/debug/slm_transfer/20261107_focus_scan/focus.json`
- ❌ 缺失 `data/debug/slm_transfer/20261117_202916/journal.json`
- ❌ 缺失 `data/debug/slm_transfer/20261118_transfer_mil_zernike_probe_v1`
- ❌ 缺失 `data/debug/slm_transfer/20261120_220546/anchored`
- ❌ 缺失 `data/debug/slm_transfer/20261124_200949`
- ❌ 缺失 `data/debug/slm_transfer/20261124_200949/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_period192_holdout_v1`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/arm_A`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/evaluate_geometry.py`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/fit_baseline/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/geometry_evaluation.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/make_geometry_figures.py`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/arm_psf`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/evaluate_psf.py`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/make_psf_figures.py`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/psf_evaluation.json`
- ❌ 缺失 `data/debug/slm_transfer/20261208_210217_best_phase_similarity_calib_pos`
- ❌ 缺失 `data/debug/slm_transfer/20261211_205924`
- ❌ 缺失 `data/debug/slm_transfer/<dir`
- ❌ 缺失 `data/debug/slm_transfer/<run`
- ❌ 缺失 `data/debug/slm_transfer/<s1e_postfix_run`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2/{summary.json`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/capture`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/journal.json`
- ❌ 缺失 `data/debug/slm_transfer/absolute_fidelity_12bit_fixed_20261116`
- ❌ 缺失 `data/debug/slm_transfer/airy_sameexposure_20261201`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_20261116`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_20261116/iterations/0_square.jsonl`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_rs15_20261116`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_rs15_20261116/iterations/0_square.jsonl`
- ❌ 缺失 `data/debug/slm_transfer/axial_plane_20261026/capture`
- ❌ 缺失 `data/debug/slm_transfer/axial_plane_20261026/new_scan`
- ❌ 缺失 `data/debug/slm_transfer/axis_mismatch_validation_20261118`
- ❌ 缺失 `data/debug/slm_transfer/axis_mismatch_validation_20261118/capture`
- ❌ 缺失 `data/debug/slm_transfer/axis_mismatch_validation_20261118/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/evidence.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/fig_candidate_matrix.png`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/phase_b_decisions.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_R_20261203`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_forward_20261207/dataset`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/manifest.json`
- ❌ 缺失 `data/debug/slm_transfer/carrier_probe_20261028/carrier_probe.json`
- ❌ 缺失 `data/debug/slm_transfer/cold_start_20261026_1004`
- ❌ 缺失 `data/debug/slm_transfer/cold_start_20261026_1004/random_no_abba/square_best.npy`
- ❌ 缺失 `data/debug/slm_transfer/cold_start_20261026_1004/selected_final/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_20261118`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_20261118、输出`
- ❌ 缺失 `data/debug/slm_transfer/debug_weights_real_force_20261121`
- ❌ 缺失 `data/debug/slm_transfer/debug_weights_real_force_20261121/fit/debug_weights`
- ❌ 缺失 `data/debug/slm_transfer/debug_weights_real_force_20261121/fit/debug_weights/weights_history.jsonl`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/checkpoints/M3_illumination/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json`
- ❌ 缺失 `data/debug/slm_transfer/diffopt_dispatch_20261110/results_{head`
- ❌ 缺失 `data/debug/slm_transfer/diffopt_efficiency_20261108/results.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_abba_20261201_r2`
- ❌ 缺失 `data/debug/slm_transfer/direction_abba_20261201_r2/device_lock.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/attribution.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/results.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/{results`
- ❌ 缺失 `data/debug/slm_transfer/dyn_phase_matrix_20261120`
- ❌ 缺失 `data/debug/slm_transfer/dyn_phase_matrix_20261120/manifest.json`
- ❌ 缺失 `data/debug/slm_transfer/extend_b_20261118`
- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107`
- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107/REPORT.md`
- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107/results.json`
- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107/weights.pt`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp02_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp05_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp{02`
- ❌ 缺失 `data/debug/slm_transfer/issue234_single_mode_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue235_parity_20261107/parity_registration_scan.json`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926/anchored`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_20261024`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024_analysis`
- ❌ 缺失 `data/debug/slm_transfer/loss_compare_20261107_phase_sign_m1`
- ❌ 缺失 `data/debug/slm_transfer/loss_compare_20261107_phase_sign_m1/results.json`
- ❌ 缺失 `data/debug/slm_transfer/measured_forward_hw_probe_20261107`
- ❌ 缺失 `data/debug/slm_transfer/multishape1200_20261027`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/lanes`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_analytic_init_s600/circle_powerA_20261029`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/mono12_continue/recording/process.csv`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/mono12_cv/recording/process.csv`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/mono12_dense/recording/process.csv`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/transport_cv/recording/process.csv`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/axial_conditional_NEW`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/square1000_diff_experiment_NEW`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/square1000_diff_preview_NEW`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/square1000_model_diagnostic_20261030_v7/defect_sim`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model640/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model_wide640/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/{capture`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/r2_next`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200/common_replay`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s200`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s600`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/zero_ref`
- ❌ 缺失 `data/debug/slm_transfer/new_synthetic_session`
- ❌ 缺失 `data/debug/slm_transfer/no_gs_ccd_moved_20261027_2106`
- ❌ 缺失 `data/debug/slm_transfer/no_gs_ccd_moved_20261027_2106/local_shape1200`
- ❌ 缺失 `data/debug/slm_transfer/no_gs_ccd_moved_20261027_2106/model640/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/no_gs_next`
- ❌ 缺失 `data/debug/slm_transfer/p3_fit_20261120/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/p3_gate_20261120/{strength_gate`
- ❌ 缺失 `data/debug/slm_transfer/p3_zernike_20261120`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107/REPORT.md`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107/checkpoint_command/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107/results.json`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107/run.log`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes/{manifest.json`
- ❌ 缺失 `data/debug/slm_transfer/pretrain`
- ❌ 缺失 `data/debug/slm_transfer/registration_eval_20261108/checkpoint_registered/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/registration_eval_20261108/direction_gate.json`
- ❌ 缺失 `data/debug/slm_transfer/registration_eval_20261108/results.json`
- ❌ 缺失 `data/debug/slm_transfer/registration_eval_20261108/{direction_gate.json`
- ❌ 缺失 `data/debug/slm_transfer/repro1200_20261109`
- ❌ 缺失 `data/debug/slm_transfer/repro1200_aperture_closed_20261109_1910`
- ❌ 缺失 `data/debug/slm_transfer/s1_verify_20261126_retry/plan.json`
- ❌ 缺失 `data/debug/slm_transfer/session`
- ❌ 缺失 `data/debug/slm_transfer/shape_transition_20261107_randseed`
- ❌ 缺失 `data/debug/slm_transfer/shape_transition_20261108_anchored_reg`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120_INVALID_firstrun`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120_v2`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_plan_20261120.json`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/model_wide640/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/mono12_continue`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/mono12_cv`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/mono12_dense`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/transport_cv_r2`
- ❌ 缺失 `data/debug/slm_transfer/square1200_explore_20261026_1435`
- ❌ 缺失 `data/debug/slm_transfer/square1200_new_session`
- ❌ 缺失 `data/debug/slm_transfer/synthetic_20261024_shapes`
- ❌ 缺失 `data/debug/slm_transfer/synthetic_20261024_shift`
- ❌ 缺失 `data/debug/slm_transfer/transfer_plane_20261027`
- ❌ 缺失 `data/debug/slm_transfer/transfer_square1200_20261027_r2`
- ❌ 缺失 `data/debug/slm_transfer/transfer_tri_star_20261027`
- ❌ 缺失 `data/debug/slm_transfer/zernike_direction_lr_diagnosis.json`
- ✅ 存在 `data/debug/slm_wakeup_20261204`
- ✅ 存在 `data/debug/slm_wakeup_20261204/restore_memory_mode_20261204T145139Z.json`
- ❌ 缺失 `data/debug/slm_zernike_`
- ❌ 缺失 `data/debug/slm_zernike_shaping_rms_pib_20260926_162917/20260926_162917`
- ❌ 缺失 `data/debug/slm_zernike_shaping_rmse_out_20260926_163121/20260926_163121`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741（不占设备）`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117b_amp03`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117b_amp10`
- ❌ 缺失 `data/debug/square1000_model_diag_win0_20261117`
- ❌ 缺失 `data/debug/square1000_model_diag_win163_20261117`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/camera_xy.npy`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/phases`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/run_<UTC`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ/analysis.json`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261210/multi_20261210`
- ✅ 存在 `data/debug/target_phase_existing_analysis_20261215/halfplane_curve.png`
- ✅ 存在 `data/debug/target_phase_existing_analysis_20261215/v4_zeroorder.png`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R135`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R262`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R487`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf/R487`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf_steps120`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf_steps400`
- ✅ 存在 `data/debug/target_phase_inversion_bench_capture_20261211_dryrun`
- ✅ 存在 `data/debug/target_phase_inversion_origin_20261211/summary.json`
- ✅ 存在 `data/debug/target_phase_net_20261214/r3`
- ✅ 存在 `data/debug/target_phase_net_20261214/r3/generator.pt`
- ✅ 存在 `data/debug/target_phase_net_20261214/r3_eval_tto450`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/REPORT_v4.md`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/figures/farfield_v4_comparison.gif`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/net_tto_replay/gifs/net_tto_cross_iterations_small.gif`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/net_tto_replay/gifs/net_tto_star_iterations_small.gif`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/knife_v3_device_ready_dryrun_retry_20261216.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/knife_v3_verify_retry_20261216.md`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_pair_device`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_pair_device/device_release.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261216/fit_diagnosis/fit_diagnosis.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261216/raw_verify/raw_verify_evidence.json`
- ✅ 存在 `data/debug/target_phase_offzero_20261211`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/dry_run`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/dry_run_verified`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/capture_manifest.json`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/flat/exposure_flat.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/plan/cross_transfer_frame.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/reproduction_phases`
- ✅ 存在 `data/debug/target_phase_tool_20261211`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/capture`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/capture/device_release.json`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/capture_retry`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/exposure_probe_live`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/exposure_review`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/exposure_review/review_exposure.py`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212/extrapolated_verdict.json`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_converged_retry`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212/{capture_manifest`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_live`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_retry`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/plate_audit.json`
- ❌ 缺失 `data/debug/three_shape_reproduction/$tag`
- ❌ 缺失 `data/debug/three_shape_reproduction/offline_bootstrap_20261023`
- ✅ 存在 `data/debug/time_to_target_20261127`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix/r1_hist`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix/r1_hist/phase`
- ❌ 缺失 `data/debug/transfer_candidates_gpu_bench_20261117/results.json`
- ❌ 缺失 `data/debug/transfer_integration/live_20261023`
- ❌ 缺失 `data/debug/transfer_integration/replay_20261023`
- ❌ 缺失 `data/debug/transfer_multishape_experiment/capture_20261023_1905`
- ❌ 缺失 `data/debug/transfer_multishape_experiment/capture_20261023_1938`
- ❌ 缺失 `data/debug/transfer_repro_no_gs/block0`
- ❌ 缺失 `data/debug/transfer_repro_no_gs/block1`
- ❌ 缺失 `data/debug/transfer_repro_no_gs/block{0`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/active/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/baseline/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/historical/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/ideal/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/ideal_fit/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/random/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/uncertainty_probes_hw`
- ❌ 缺失 `data/debug/uncertainty_probes_sim`
- ❌ 缺失 `data/debug/uncertainty_selector_sweep`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/probe_meta.json`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/00_ramp_x.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/00_ramp_y.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/01_ramp_x.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/01_ramp_y.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_analysis`
- ✅ 存在 `data/debug/unified_missing_20261127_analysis/analysis_20261127.json`
- ✅ 存在 `data/debug/unified_missing_20261127_dark_window`
- ✅ 存在 `data/debug/unified_missing_20261127_dark_window/stage_b_dark_signal/raw/00_dark.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_signal_window`
- ✅ 存在 `data/debug/unified_missing_20261127_signal_window/pairing.json`
- ✅ 存在 `data/debug/unified_missing_20261127_signal_window/stage_b_dark_signal/raw/01_signal.npy`
- ❌ 缺失 `data/debug/unified_missing_20261127_{dark`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002/artifact_audit.json`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002/manifest.json`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002/summary.json`
- ❌ 缺失 `data/debug/validate_transfer_shapes/paired_20261023_1942`
- ❌ 缺失 `data/debug/validate_transfer_shapes/paired_20261023_1942/manifest.json`
- ❌ 缺失 `data/debug/worktrees/model-in-loop-20261014`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/measurement.json`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/00_flat_scale993_f00.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/00_flat_scale993_f01.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/00_flat_scale993_f02.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/01_grating_x_p128_scale993_f00.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/01_grating_x_p128_scale993_f01.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/01_grating_x_p128_scale993_f02.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/02_grating_y_p128_scale993_f00.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/02_grating_y_p128_scale993_f01.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/02_grating_y_p128_scale993_f02.npy`
- ✅ 存在 `data/debug/yan2026_phase_retrieval`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/_recon`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/datasets/PhaseGAN_data`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/evidence_index.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/panel_atomic`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/panel_atomic/summary_20261218.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/repro/migration`
- ❌ 缺失 `data/debug/yan2026_phase_retrieval/repro/phasegan/<算法`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/upstream/FourierGSNet`
- ❌ 缺失 `data/debug/zernike_probe_hardware/issue229/analysis/_harness_task2_run02.py`
- ❌ 缺失 `data/debug/zernike_probe_hardware/issue229/analysis/twin_gap`
- ❌ 缺失 `data/debug_dedup_quarantine`
- ❌ 缺失 `data/device_lock.json`
- ❌ 缺失 `data/diff_beam/backprop_square_20260910_212934`
- ❌ 缺失 `data/diff_beam/flat_tiff_20260911/flat_1200us.tiff/.npy`
- ❌ 缺失 `data/diff_beam/run_<ts`
- ❌ 缺失 `data/diff_shaping_circle`
- ❌ 缺失 `data/diff_shaping_hw`
- ❌ 缺失 `data/diff_shaping_spot`
- ❌ 缺失 `data/diffraction_efficiency/fine_newoptics_20261023_1415`
- ❌ 缺失 `data/diffraction_efficiency/gifscan_20261023_1420`
- ❌ 缺失 `data/diffraction_efficiency/gs_ceiling_20261023_151229`
- ✅ 存在 `data/diffraction_efficiency/probe_real_20261123_gate/summary.json`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_01`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_03_postfix`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_05_postfix`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01/INVALID_no_light.md`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_02`
- ✅ 存在 `data/experiments/optical_probe_20261119/s0_window_2pi_fix_20261119/20261119_123642Z/optical_path_record.json`
- ❌ 缺失 `data/fouriergsnet_sim/native_w4b`
- ❌ 缺失 `data/fouriergsnet_sim/native_w4b/config.json`
- ❌ 缺失 `data/gs_refine_live_20261012/gs_refine_12_005ms/slm_gs_refine/20261012_163615`
- ❌ 缺失 `data/gs_refine_live_20261012/panel_locate_23020027_005ms`
- ❌ 缺失 `data/gs_refine_live_20261012/replay_23020027_005ms`
- ❌ 缺失 `data/gs_refine_live_20261012/weighted_gs_005ms`
- ❌ 缺失 `data/gsnet_train/run-`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/comparison.png`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/fourier_gsnet_best.pt`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/summary.json`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/train_history.png`
- ✅ 存在 `data/hmws_zernike_probe`
- ✅ 存在 `data/hmws_zernike_probe/20261124_141243Z`
- ✅ 存在 `data/hmws_zernike_probe/20261126_053859Z`
- ✅ 存在 `data/hmws_zernike_probe/20261126_053859Z/summary.json`
- ✅ 存在 `data/hw_index_cache.json`
- ❌ 缺失 `data/hw_index_snapshot.json`
- ❌ 缺失 `data/md_test.zip`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.114/192.168.0.114-000.png`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.114/192.168.0.114-001.png`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.114/192.168.0.114-002.png`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.124/192.168.0.124-002.png`
- ✅ 存在 `data/model_in_loop_hw`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ❌ 缺失 `data/model_in_loop_hw/calibration_records.npz`
- ✅ 存在 `data/model_in_loop_hw/frames/shape`
- ✅ 存在 `data/model_in_loop_hw/hw_before_20261203_201728.npy`
- ✅ 存在 `data/model_in_loop_hw/hw_phase_20261203_201728.npy`
- ✅ 存在 `data/model_in_loop_hw/hw_phase_20261203_230621.npy`
- ✅ 存在 `data/model_in_loop_hw/hw_shaped_20261203_201728.npy`
- ❌ 缺失 `data/model_in_loop_hw/hw_{before`
- ❌ 缺失 `data/model_in_loop_hw/model_vs_measured.png`
- ✅ 存在 `data/model_in_loop_hw/shape_retest_20261203.log`
- ❌ 缺失 `data/model_in_loop_hw/sweep_records.npz`
- ❌ 缺失 `data/model_in_loop_hw/{s`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202/sweep_records.npz`
- ✅ 存在 `data/model_in_loop_hw_shortloop_20261203/bench_geometry.json`
- ❌ 缺失 `data/shape_trials/blackbox_path_`
- ❌ 缺失 `data/shape_trials/blackbox_path_20261029_194837`
- ❌ 缺失 `data/shape_trials/blackbox_path_gs_20261029_201406`
- ❌ 缺失 `data/shape_trials/blackbox_replay_20261029_212302`
- ❌ 缺失 `data/shape_trials/blackbox_replay_20261029_212830`
- ❌ 缺失 `data/sim_calib/freeform_transfer_hw.npz`
- ✅ 存在 `data/slm_configs`
- ❌ 缺失 `data/slm_configs/slm/22030102.json`
- ❌ 缺失 `data/slm_corrections/run_n5_attempt3.log`
- ❌ 缺失 `data/slm_corrections/run_n5_attempt4.log;`
- ❌ 缺失 `data/slm_corrections/wfs_probe.log`
- ❌ 缺失 `data/slm_corrections/wfs_probe.log;`
- ✅ 存在 `data/slm_geometry_calib.npz`
- ✅ 存在 `data/slm_geometry_calib_20261023.npz`
- ✅ 存在 `data/slm_geometry_calib_20261111.npz`
- ✅ 存在 `data/slm_models`
- ✅ 存在 `data/slm_models/22030090/latest`
- ✅ 存在 `data/slm_models/22030108/latest`
- ✅ 存在 `data/slm_models/22030108/latest/frozen_parameters.json`
- ✅ 存在 `data/slm_square/20260910_203509`
- ✅ 存在 `data/slm_square/20260910_204311`
- ❌ 缺失 `data/snapshots`
- ❌ 缺失 `data/turb_matrix`
- ❌ 缺失 `data/turb_matrix_m4b`
- ❌ 缺失 `data/turb_matrix_m5b`
- ❌ 缺失 `data/turb_matrix_m5b_dyn`
- ❌ 缺失 `data/twin_snapshot_demo/run`
- ❌ 缺失 `data/wfs_configs/wfs/M01219666.json`
- ❌ 缺失 `data/zernike_correction/debug_<ts`
- ❌ 缺失 `data/zernike_correction/raw_scan_`
- ❌ 缺失 `data/zernike_correction/raw_scan_20260915_235549.json`
- ❌ 缺失 `data/zernike_correction/report_20260915_235549.json`
- ❌ 缺失 `data/zernike_response_matrix/zm_recal_532_20260916.h5`
- ❌ 缺失 `data/zernike_response_matrix/zm_recal_532_20260916.json`
- ❌ 缺失 `data/zernike_response_matrix/zm_slm22030102_wfsM01219666_532nm_20260915_235207.h5`
- ❌ 缺失 `data/zernike_response_matrix_n5`

### report/dev_history/capture_timing_compression_20261203.md

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/manifest.json`

### report/dev_history/closed_loop_offline_analysis_20261128.md

- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation`

### report/dev_history/closed_loop_r02_regression_attribution_20261128.md

- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/capture`

### report/dev_history/historical_measured_shape_metrics_reanalysis_20261119.md

- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200/common_replay`

### report/dev_history/hw_window_20261120b_issue247_238_results.md

- ✅ 存在 `data/debug/.device.lock`
- ✅ 存在 `data/debug/hw_window_20261120b`
- ❌ 缺失 `data/debug/hw_window_20261120b/issue238_sweep`
- ❌ 缺失 `data/debug/hw_window_20261120b/issue238_sweep/analysis`
- ❌ 缺失 `data/debug/hw_window_20261120b/issue247_geometry`

### report/dev_history/issue247_tilt_defocus_zero_order_report_20261214.md

- ✅ 存在 `data/debug/issue247_zero_order_calib_20261212`

### report/dev_history/issue247_tilt_defocus_zero_order_report_20261214.provenance.json

- ✅ 存在 `data/debug/issue247_zero_order_calib_20261212`

### report/dev_history/issue_validity_verdict_20261119.md

- ✅ 存在 `data/slm_geometry_calib.npz`

### report/dev_history/issue_validity_verdict_20261127.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128`
- ✅ 存在 `data/debug/issue247_panel_20261128`
- ❌ 缺失 `data/debug/panel_state_dump_20261128/20261128T082157Z`
- ❌ 缺失 `data/debug/slm_transfer/s1_verify_20261126_retry/plan.json`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z`
- ✅ 存在 `data/debug/unified_missing_20261127_analysis/analysis_20261127.json`
- ✅ 存在 `data/debug/unified_missing_20261127_dark_window`
- ✅ 存在 `data/debug/unified_missing_20261127_signal_window`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/measurement.json`

### report/dev_history/offline_analysis_20261130_summary.md

- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/capture`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json`

### report/dev_history/refit_acceleration_profile_20261128.md

- ✅ 存在 `data/debug/closed_loop_timing_20261127_refit1b`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/capture`

### report/dev_history/train_split_forward_model_refit_20261203.md

- ❌ 缺失 `data/debug/slm_transfer`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_R_20261203`

### report/device-calibration/logs/archive/efficiency_match_offaxis_prereg_20261127.md

- ❌ 缺失 `data/debug/efficiency_match/20261127_effmatch_unified_0p04`
- ❌ 缺失 `data/debug/efficiency_match/<fresh_run_dir`
- ❌ 缺失 `data/debug/efficiency_match/<same_exposure_dark_dir`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261127_prep/preregistration.json`
- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261127_prep_P32/preregistration.json`
- ✅ 存在 `data/debug/efficiency_match/shaping_target_offaxis_carrier_P32_20261127.json`
- ✅ 存在 `data/debug/efficiency_match/shaping_target_offaxis_carrier_P32_20261127.npy`
- ✅ 存在 `data/debug/efficiency_match/shaping_target_offaxis_carrier_P84_20261127.json`
- ✅ 存在 `data/debug/efficiency_match/shaping_target_offaxis_carrier_P84_20261127.npy`
- ✅ 存在 `data/debug/efficiency_match/shaping_target_panel_20261123.npy`

### report/device-calibration/logs/archive/hw_window_20261119_execution_checklist.md

- ❌ 缺失 `data/debug/slm_transfer/axis_mismatch_validation_20261118/capture`
- ❌ 缺失 `data/debug/slm_transfer/axis_mismatch_validation_20261118/fit/frozen_parameters.json`
- ✅ 存在 `data/experiments/issue238_binary_phase_20261119/run3_period_sweep`
- ✅ 存在 `data/experiments/issue238_binary_phase_20261119/run4_period_sweep`
- ✅ 存在 `data/experiments/transfer_window_20261119`

### report/device-calibration/logs/archive/hw_window_20261119_preregistration.md

- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks/dark-exp-0.08ms.npz`
- ❌ 缺失 `data/debug/slm_transfer/axis_mismatch_validation_20261118/fit/frozen_parameters.json`
- ✅ 存在 `data/experiments/hw_window_20261119/hw_window_20261119_score.json`
- ✅ 存在 `data/experiments/hw_window_20261119/validate_pairs`
- ✅ 存在 `data/experiments/optical_probe_20261119/s0_window_2pi_fix_20261119/20261119_123642Z`
- ✅ 存在 `data/experiments/optical_probe_20261119/s1_laser_on_recheck_20261119/20261119_132412Z`
- ✅ 存在 `data/experiments/optical_probe_20261119/s1_laser_on_recheck_20261119/20261119_132412Z/exposure_0.08ms.npz`

### report/device-calibration/logs/archive/hw_window_20261121b_issue247_prereg.md

- ✅ 存在 `data/debug/.device.lock`
- ✅ 存在 `data/debug/hw_window_20261121`
- ❌ 缺失 `data/debug/hw_window_20261121/issue247_axis`
- ❌ 缺失 `data/debug/hw_window_20261121b`

### report/device-calibration/logs/archive/hw_window_20261123_attribution_prereg.md

- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_probe/WAVEFORM_PROBE_REPORT.md`
- ❌ 缺失 `data/debug/slm_transfer/<window`
- ❌ 缺失 `data/debug/slm_transfer/attribution_20261123/s3_direction.json`
- ❌ 缺失 `data/debug/slm_transfer/p3_fit_20261120/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/p3_gate_20261120/{resolvability`
- ❌ 缺失 `data/experiments/<experiment`
- ❌ 缺失 `data/experiments/attribution_20261123/<segment`
- ✅ 存在 `data/experiments/attribution_20261123/s0`
- ❌ 缺失 `data/experiments/attribution_20261123/s1a`
- ❌ 缺失 `data/experiments/attribution_20261123/s3_pass1`
- ❌ 缺失 `data/experiments/attribution_20261123/s3_pass2`
- ❌ 缺失 `data/experiments/attribution_20261123/s4`

### report/device-calibration/logs/archive/hw_window_20261123_efficiency_match_prereg.md

- ✅ 存在 `data/calib/dark/FJB24112232.npz`
- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks/dark-exp-0.04ms.npz`
- ✅ 存在 `data/debug/.device.lock`
- ✅ 存在 `data/debug/differentiable_opt/20261117_022658/phase_final.npy`
- ✅ 存在 `data/debug/efficiency_match/20261123_050735Z`
- ❌ 缺失 `data/debug/efficiency_match/<UTC`
- ✅ 存在 `data/debug/efficiency_match/shaping_target_panel_20261123.npy`

### report/device-calibration/logs/archive/hw_window_20261123_issue247_waveform_attribution_prereg.md

- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_attribution`
- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_probe`

### report/device-calibration/logs/archive/hw_window_20261123_issue247_waveform_prereg.md

- ❌ 缺失 `data/debug/hw_window_20261121/issue247_axis_b2d`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis`
- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_probe`
- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_probe/WAVEFORM_PROBE_REPORT.md`
- ❌ 缺失 `data/debug/optical_path_probe/issue247_waveform_20261123/20261123_051615Z`

### report/device-calibration/logs/archive/hw_window_20261128_panel_state_dump_prereg.md

- ✅ 存在 `data/debug/panel_state_dump_20261128`

### report/device-calibration/logs/archive/hw_window_20261130_direction_freeze_prereg.md

- ❌ 缺失 `data/debug/_plan_only_w1130`
- ❌ 缺失 `data/debug/hw_window_20261120b/issue247_geometry`
- ❌ 缺失 `data/debug/hw_window_20261130_${R`
- ✅ 存在 `data/debug/hw_window_20261130_dir_full`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r1`
- ❌ 缺失 `data/debug/hw_window_20261130_dir_r1_aborted_20261130T1239Z`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r1_flat`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r2`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r2_flat`
- ✅ 存在 `data/debug/hw_window_20261130_panel_state`
- ❌ 缺失 `data/debug/hw_window_20261130_panel_state/20261130T052205Z`
- ❌ 缺失 `data/debug/hw_window_20261130_panel_state/<UTC`
- ❌ 缺失 `data/debug/hw_window_20261130_retry<N`
- ✅ 存在 `data/debug/hw_window_20261130_route`
- ❌ 缺失 `data/debug/hw_window_20261130_route/stage_p_panel_routing`
- ❌ 缺失 `data/debug/hw_window_20261130_route_r2`
- ✅ 存在 `data/debug/issue247_panel_20261128/analysis.json`
- ❌ 缺失 `data/debug/issue247_panel_20261128/stage_p_panel_routing`

### report/device-calibration/logs/archive/issue238_issue247_capture_scripts_20261120.md

- ✅ 存在 `data/slm_geometry_calib.npz`

### report/device-calibration/logs/archive/nuisance_prereg_20261208.md

- ✅ 存在 `data/analysis/direction_refit_20261208`
- ❌ 缺失 `data/analysis/direction_refit_20261208/direction_refit.{json`
- ✅ 存在 `data/analysis/nuisance_model_20261208/nuisance_diagnosis_and_preregistration_20261208.md`
- ✅ 存在 `data/capture/run7_e1_20261207T015906Z`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/device-calibration/logs/archive/nuisance_recapture_c1_c4_preflight_20261208.md

- ✅ 存在 `data/analysis`
- ❌ 缺失 `data/capture/<SEGMENT_SUBDIR`

### report/device-calibration/logs/archive/open_issue_offline_followup_20261119.md

- ❌ 缺失 `data/debug/lut_checker_modulation_20261118b/summary.json`
- ❌ 缺失 `data/debug/slm_transfer/20261103_`
- ❌ 缺失 `data/experiments/issue238_binary_phase_20261119/run4_period_sweep/{period32`
- ✅ 存在 `data/slm_geometry_calib.npz`

### report/device-calibration/logs/archive/pupil_b_rerun_checklist_20261203.md

- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202`

### report/device-calibration/logs/archive/pupil_b_retest_checklist_20261203.md

- ✅ 存在 `data/model_in_loop_hw`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`

### report/device-calibration/logs/archive/pupil_b_shortloop_checklist_20261203.md

- ✅ 存在 `data/model_in_loop_hw`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json.bak_20261203`
- ✅ 存在 `data/model_in_loop_hw/frames/shape/before_ccd.png`
- ✅ 存在 `data/model_in_loop_hw_shortloop_20261203/shortloop_check.json`

### report/device-calibration/logs/archive/s1e_postfix_prereg_20261126.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_03_postfix`

### report/device-calibration/logs/archive/s1f_jitter_attribution_prereg_20261127.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01`

### report/device-calibration/logs/archive/slm200_performance_test_20261211.md

- ✅ 存在 `data/debug/slm200_perf_20261211`
- ✅ 存在 `data/debug/slm200_perf_20261211/_2026-12-11_19_32_20_887.avi`
- ✅ 存在 `data/debug/slm200_perf_20261211/anchored_phase_tsne.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/beam_20261211_193410.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/beam_20261211_193410_section.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/beam_20261211_194415.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/beam_20261211_194415_section.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/image-20261211195107148.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/image-20261211195146102.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/image-20261211200212289.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/image-20261211200622708.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/image-20261211201106489.png`
- ✅ 存在 `data/debug/slm200_perf_20261211/性能测试-1_original.md`

### report/device-calibration/logs/archive/train_split_capture_checklist_20261203.md

- ✅ 存在 `data/debug/grid1920_recalibration_20261203/session_20261203_132059/optical_path_record.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203`

### report/device-calibration/logs/archive/transfer_geometry_adaptation_prereg_20261124.md

- ❌ 缺失 `data/debug/optical_path_probe/transfer_geometry_20261124/20261124_031312Z/optical_path_probe.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_period192_holdout_v1`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1`

### report/device-calibration/logs/archive/transfer_multishape_acceptance_prereg_20261128.md

- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_20261024`

### report/device-calibration/logs/archive/transfer_psf_adaptation_prereg_20261124.md

- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_observation_diagnostics_v1`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/psf_evaluation.json`

### report/device-calibration/logs/daily/20261119.md

- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/issue238_binary_phase_20261119/run1`
- ❌ 缺失 `data/debug/issue238_gray_phase_20261119/run1`
- ❌ 缺失 `data/debug/slm_transfer/strength_gate_eval_20261119/{replicate_a`
- ❌ 缺失 `data/device_lock.json`
- ✅ 存在 `data/experiments`
- ✅ 存在 `data/experiments/hw_window_20261119/validate_pairs`
- ✅ 存在 `data/experiments/issue238_binary_phase_20261119/run4_period_sweep`

### report/device-calibration/logs/daily/20261222_onsite_prereq_exposure_pupil.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`
- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/onsite_prereq_20261222T2125`
- ✅ 存在 `data/debug/onsite_prereq_20261222T2129`
- ✅ 存在 `data/debug/onsite_prereq_20261222T2129.log`
- ✅ 存在 `data/debug/onsite_prereq_20261222T2129/record.json`
- ✅ 存在 `data/debug/onsite_prereq_20261222_knifeT2140`
- ✅ 存在 `data/debug/onsite_prereq_20261222_knifeT2140.log`
- ✅ 存在 `data/debug/onsite_prereq_20261222_knifeT2140/record.json`
- ✅ 存在 `data/debug/onsite_prereq_20261222_knifeT2248`
- ✅ 存在 `data/debug/onsite_prereq_20261222_knifeT2252`
- ✅ 存在 `data/debug/pupil_d2_20261221/a_steps64/illumination_pupil_20261221_103623.derived.json`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_final_phase_rad.npy`

### report/device-calibration/logs/daily/20261223_onsite_prereq_criterion3_4.md

- ✅ 存在 `data/debug/onsite_prereq_20261222T2129/record.json`
- ✅ 存在 `data/debug/onsite_prereq_20261223_criterion3`
- ✅ 存在 `data/debug/onsite_prereq_20261223_criterion3/record.json`
- ✅ 存在 `data/debug/onsite_prereq_20261223_criterion4`
- ✅ 存在 `data/debug/onsite_prereq_20261223_criterion4/record.json`
- ✅ 存在 `data/debug/onsite_prereq_20261223_knifeA_0p025`
- ✅ 存在 `data/debug/onsite_prereq_20261223_knifeA_0p025/record.json`
- ✅ 存在 `data/debug/pinn_onsite_adapter_20261220/comparison_plan.json`
- ❌ 缺失 `data/debug/pinn_onsite_adapter_20261220/plates/{dt_pinn`

### report/device-calibration/logs/daily/20261223_onsite_prereq_onsite_retest.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/onsite_geometry_diag_20261223_dryrun/record.json`
- ✅ 存在 `data/debug/onsite_prereq_20261223_criterion3`
- ✅ 存在 `data/debug/onsite_prereq_20261223_knifeA_0p025`
- ✅ 存在 `data/debug/onsite_prereq_20261223_mask_redesign_v1`
- ✅ 存在 `data/debug/onsite_retest_20261223_full1`
- ✅ 存在 `data/debug/onsite_retest_20261223_full2`
- ✅ 存在 `data/debug/onsite_retest_20261223_knife_recal1`

### report/device-calibration/logs/daily/20261225_offaxis_stage0_bitdepth_fix.md

- ✅ 存在 `data/debug/identity_baseline_20261224/record.json`
- ✅ 存在 `data/debug/offaxis_size_20261225/selftest3`
- ✅ 存在 `data/debug/offaxis_size_20261225/stage0_20261225T115258Z`

### report/device-calibration/slm_old_new_modulate_probe_20261224/README.md

- ✅ 存在 `data/debug/new_slm_recalib_20261224/probe_20261224T142100Z`
- ❌ 缺失 `data/debug/new_slm_recalib_20261224/probe_20261224T142100Z/（gitignored`
- ✅ 存在 `data/debug/new_slm_recalib_20261224/probe_modulate_20261224.py`
- ❌ 缺失 `data/debug/new_slm_recalib_20261224/probe_modulate_20261224.py（gitignored`

### report/diff_beam/diff_beam_frame_analysis/README.md

- ❌ 缺失 `data/diff_beam/backprop_square_20260910_212934`
- ❌ 缺失 `data/diff_beam/flat_tiff_20260911/flat_1200us.tiff/.npy`
- ❌ 缺失 `data/diff_beam/run_<ts`

### report/fouriergsnet_pipeline/hardware_run_20261001.md

- ❌ 缺失 `data/debug/slm_gsnet_square_20261001_160808`

### report/fouriergsnet_pipeline/offline_training/report.md

- ❌ 缺失 `data/debug/slm_pib_`
- ❌ 缺失 `data/debug/slm_zernike_`
- ❌ 缺失 `data/gsnet_train/run-`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/comparison.png`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/fourier_gsnet_best.pt`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/summary.json`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/train_history.png`

### report/fouriergsnet_pipeline/TODO.md

- ✅ 存在 `data`

### report/fouriergsnet_sim/fouriergsnet_sim_report/report.md

- ❌ 缺失 `data/fouriergsnet_sim/native_w4b`
- ❌ 缺失 `data/fouriergsnet_sim/native_w4b/config.json`

### report/hwdataset_corpus/hwdataset_corpus_report/report.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/hw_index_cache.json`

### report/inverse_shaping_unet/inverse_shaping_model_report/model.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/hw_index_snapshot.json`

### report/inverse_shaping_unet/inverse_shaping_report/report.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/hw_index_snapshot.json`

### report/loss_defects/PROCESS.md

- ✅ 存在 `data/debug`

### report/micro_deformable_mirror/voltage_test.md

- ✅ 存在 `data/1300-5-enriched.csv`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.114/192.168.0.114-000.png`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.114/192.168.0.114-001.png`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.114/192.168.0.114-002.png`
- ❌ 缺失 `data/md_test/md_img-100v/192.168.0.124/192.168.0.124-002.png`

### report/model_free_ao_survey/report.md

- ❌ 缺失 `data/debug/bench_stability`

### report/papers/jepa_wfless_ao/jepa_wfless_ao_20261221.md

- ✅ 存在 `data/debug/jepa`
- ✅ 存在 `data/debug/jepa/budget_scaling_task_b`
- ✅ 存在 `data/debug/jepa/sim2real_20261221`
- ❌ 缺失 `data/debug/jepa/supplement_`
- ✅ 存在 `data/debug/jepa/supplement_task_a_disturbances`
- ✅ 存在 `data/debug/jepa/supplement_task_b_disturbances`
- ❌ 缺失 `data/debug/jepa/task_a_`
- ✅ 存在 `data/debug/jepa/task_b_data/splits.json`
- ❌ 缺失 `data/debug/jepa/task_b_seed{0..4`

### report/papers/paper_gs_refine_experiment.md

- ❌ 缺失 `data/debug/slm_disturbance_compare/20261013_165039`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222_replay_best`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_183900`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_190400`
- ❌ 缺失 `data/debug/slm_model_in_loop`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_210403/preflight`

### report/README.md

- ✅ 存在 `data/capture/closed_loop_shaping_ab_20261207_g1`
- ❌ 缺失 `data/capture/hwverify_s1b_20261209T043438Z、halfplane_boundary_20261214、hwverify_s1b_rerun_20261214`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knee`
- ❌ 缺失 `data/capture/pupil_geom_rotation_20261214_c/（C`
- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/attrib_ee_mismatch_20261204/attribution.json`
- ❌ 缺失 `data/debug/continuous_shaping_20261128/session_20261128_101201（9`
- ✅ 存在 `data/debug/daheng_trigger_causality_20261208T143229Z`
- ✅ 存在 `data/debug/differentiable_opt`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/session_20261203_132059`
- ❌ 缺失 `data/debug/issue235_center_20261117`
- ❌ 缺失 `data/debug/new_slm_recalib_20261224/probe_20261224T142100Z/（gitignored`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221`
- ❌ 缺失 `data/debug/slm_gs_refine`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_{100441`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_issue_comparison`
- ❌ 缺失 `data/debug/slm_pib_online`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/capture`
- ❌ 缺失 `data/debug/slm_transfer/20261107_135252`
- ❌ 缺失 `data/debug/slm_transfer/20261208_210217_best_phase_similarity_calib_pos`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_20261118、输出`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/{results`
- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107/results.json`
- ❌ 缺失 `data/debug/slm_transfer/loss_compare_20261107_phase_sign_m1/results.json`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120_v2`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/measurement.json`
- ✅ 存在 `data/debug/zernike_correction_20261224`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02`
- ❌ 缺失 `data/gsnet_train/run-`
- ✅ 存在 `data/model_in_loop_hw`
- ❌ 缺失 `data/shape_trials/blackbox_path_`
- ✅ 存在 `data/slm_configs`
- ✅ 存在 `data/slm_geometry_calib.npz`
- ❌ 缺失 `data/zernike_correction/raw_scan_`

### report/shape_trials/ab_236_maskcv_20261209/ab_236_maskcv_20261209.md

- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/fit_baseline/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_forward_20261207/dataset`

### report/shape_trials/airy_scale_20261201/airy_scale.json

- ❌ 缺失 `data/debug/slm_transfer/airy_sameexposure_20261201`
- ✅ 存在 `data/slm_geometry_calib_20261111.npz`

### report/shape_trials/airy_scale_20261201/airy_scale.md

- ❌ 缺失 `data/debug/slm_transfer/airy_sameexposure_20261201`
- ✅ 存在 `data/slm_geometry_calib_20261111.npz`

### report/shape_trials/airy_scale_20261201/airy_shape_20261201.md

- ❌ 缺失 `data/debug/slm_transfer/direction_abba_20261201_r2`

### report/shape_trials/analytic_init_evidence_20261226/README.md

- ✅ 存在 `data/debug/analytic_init_evidence_20261226/20261226T072136152518Z/wfs_scope.json`
- ✅ 存在 `data/debug/analytic_init_evidence_20261226/20261226T073858398509Z`
- ❌ 缺失 `data/debug/analytic_init_evidence_20261226/20261226T073858398509Z/（E1`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json`
- ✅ 存在 `data/debug/identity_baseline_20261224/record.json`
- ✅ 存在 `data/debug/zernike_correction_20261224`

### report/shape_trials/aperture_closed_20261109/aperture_closed_shaping_20261109.md

- ❌ 缺失 `data/debug/optical_path_validity/aperture_closed_retry_20261109_20261109_190027/20261109_110034Z/optical_path_probe.json`
- ❌ 缺失 `data/debug/slm_transfer/diffopt_dispatch_20261110/results_{head`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200`
- ❌ 缺失 `data/debug/slm_transfer/repro1200_aperture_closed_20261109_1910`

### report/shape_trials/axial_plane/axial_plane_20261026.md

- ❌ 缺失 `data/debug/slm_transfer/axial_plane_20261026/capture`
- ❌ 缺失 `data/debug/slm_transfer/axial_plane_20261026/new_scan`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/model_wide640/frozen_parameters.json`

### report/shape_trials/best_phase_reuse_threshold_20261208/best_phase_reuse_threshold_20261208.md

- ❌ 缺失 `data/debug/slm_transfer/20261208_210217_best_phase_similarity_calib_pos`

### report/shape_trials/blackbox_path/analysis_20261029.md

- ❌ 缺失 `data/shape_trials/blackbox_path_`

### report/shape_trials/blackbox_path/artifacts/execution_blackbox_path.json

- ❌ 缺失 `data/shape_trials/blackbox_path_20261029_194837`

### report/shape_trials/blackbox_path/artifacts/execution_blackbox_path_gs.json

- ❌ 缺失 `data/shape_trials/blackbox_path_gs_20261029_201406`

### report/shape_trials/blackbox_path/artifacts/live_acquisition_20261029.md

- ❌ 缺失 `data/shape_trials/blackbox_replay_20261029_212302`
- ❌ 缺失 `data/shape_trials/blackbox_replay_20261029_212830`

### report/shape_trials/blackbox_path/live_20261029.md

- ❌ 缺失 `data/shape_trials/blackbox_path_20261029_194837`
- ❌ 缺失 `data/shape_trials/blackbox_path_gs_20261029_201406`

### report/shape_trials/c0_paired_baseline_20261130/c0_paired_baseline.json

- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2`

### report/shape_trials/c0_paired_baseline_20261130/c0_paired_baseline.md

- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2`

### report/shape_trials/candidate_parallelism_20261117.md

- ❌ 缺失 `data/debug/parallel_candidates_20261117`

### report/shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md

- ✅ 存在 `data/debug/citl_validation_20261225`
- ❌ 缺失 `data/debug/citl_validation_20261225/<UTC`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage2_modules/constants.py`

### report/shape_trials/closed_loop_decision_replay_20261128/decision_replay.json

- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation/rounds.jsonl`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/capture`

### report/shape_trials/closed_loop_gain_attribution_20261208/summary.md

- ✅ 存在 `data/capture/closed_loop_shaping_ab_20261207_g1`

### report/shape_trials/closed_loop_gain_calibration_20261130/gain_calibration.json

- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation/rounds.jsonl`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/capture`

### report/shape_trials/closed_loop_r02_attribution_20261128/attribution.json

- ✅ 存在 `data/debug/closed_loop_timing_20261128_fix_validation`

### report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md

- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq`
- ✅ 存在 `data/model_in_loop_hw`

### report/shape_trials/closed_loop_speed_tsne_20261125/closed_loop_speed_analysis_20261125.md

- ❌ 缺失 `data/debug/slm_transfer/20261124_200949`

### report/shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md

- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda/promoted_0016`
- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda/promoted_0016_reg20261128/frozen_parameters.json`
- ✅ 存在 `data/debug/continuous_shaping_20261128/session_20261128_101201`
- ✅ 存在 `data/debug/continuous_shaping_20261128/session_20261128_101201/analysis`
- ❌ 缺失 `data/debug/continuous_shaping_20261128/session_20261128_101201（9`
- ✅ 存在 `data/debug/continuous_shaping_20261128/session_20261130_010137`
- ❌ 缺失 `data/debug/continuous_shaping_<日期`

### report/shape_trials/crosstalk_20261128/crosstalk.json

- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/crosstalk_meta.json`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/00_block3_pi.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/00_flat.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/00_single_pi.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/01_block3_pi.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/01_flat.npy`
- ✅ 存在 `data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/raw/01_single_pi.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_analysis/analysis_20261127.json`
- ✅ 存在 `data/debug/unified_missing_20261127_dark_window/stage_b_dark_signal/raw/00_dark.npy`

### report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/daheng_first_frame_timeout_20261208T1117Z.md

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/manifest.json`
- ✅ 存在 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`
- ❌ 缺失 `data/device_lock.json`

### report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/evidence.json

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/camera_serial_preverify.json`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/manifest.json`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/run8_capture_stats.json`
- ✅ 存在 `data/ccd_configs/ccd/FJB24112232/darks/dark-exp-0.08ms.npz`

### report/shape_trials/daheng_probe_p0p4_20261208/daheng_probe_p0p4_20261208.md

- ✅ 存在 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`
- ✅ 存在 `data/debug/daheng_probe_20261208T134354Z`

### report/shape_trials/daheng_probe_p0p4_20261208/evidence.json

- ✅ 存在 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`
- ✅ 存在 `data/debug/daheng_probe_20261208T134354Z`

### report/shape_trials/daheng_trigger_causality_20261208/daheng_trigger_causality_20261208.md

- ✅ 存在 `data/debug/daheng_first_frame_timeout_probe_20261208/probe.json`
- ✅ 存在 `data/debug/daheng_trigger_causality_20261208T141800Z`
- ✅ 存在 `data/debug/daheng_trigger_causality_20261208T143229Z`

### report/shape_trials/debug_weights_real_verification_20261121.md

- ❌ 缺失 `data/debug/slm_transfer/<run`
- ❌ 缺失 `data/debug/slm_transfer/debug_weights_real_force_20261121`
- ❌ 缺失 `data/debug/slm_transfer/debug_weights_real_force_20261121/fit/debug_weights`
- ❌ 缺失 `data/debug/slm_transfer/zernike_direction_lr_diagnosis.json`
- ✅ 存在 `data/slm_models`

### report/shape_trials/defocus_differentiable/defocus_differentiable_20261023.md

- ❌ 缺失 `data/debug/defocus_differentiable/20261023_101822`
- ❌ 缺失 `data/debug/defocus_differentiable/20261023_101822/manifest_checksums.json`

### report/shape_trials/defocus_differentiable/defocus_differentiable_20261023_r2.md

- ❌ 缺失 `data/debug/physical_forward_defocus/alignment_20261022_1812/focus.json`

### report/shape_trials/defocus_differentiable/diffopt_efficiency_20261108.md

- ❌ 缺失 `data/debug/slm_transfer/diffopt_efficiency_20261108/results.json`

### report/shape_trials/defocus_differentiable/multishape_forward_plan_20261023.md

- ❌ 缺失 `data/debug/multishape_forward/<会话时间戳`

### report/shape_trials/defocus_differentiable_test_plan_20261023.md

- ❌ 缺失 `data/debug/defocus_differentiable/20261023_101822`

### report/shape_trials/diff_phase_monotonicity_replay_20261121.md

- ✅ 存在 `data/debug/differentiable_opt/20261116_114424`
- ❌ 缺失 `data/debug/differentiable_opt/phase_monotonicity_20261116.{json`

### report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.json

- ❌ 缺失 `data/debug/slm_transfer/direction_abba_20261201_r2`

### report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.md

- ❌ 缺失 `data/debug/slm_transfer/direction_abba_20261201_r2`

### report/shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`
- ❌ 缺失 `data/debug/slm_transfer/direction_abba_20261201_r2`
- ❌ 缺失 `data/debug/slm_transfer/direction_abba_20261201_r2/device_lock.json`

### report/shape_trials/direction_abba_20261201/direction_design.json

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`

### report/shape_trials/direction_amplitude_abba_20261201/frame_judgement_20261203/judgement_report_20261203.md

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`

### report/shape_trials/direction_amplitude_abba_20261201/run1_dark/plan.json

- ❌ 缺失 `data/calib/dark/<camera_sn`

### report/shape_trials/direction_amplitude_abba_20261201/run1_dark/summary.json

- ✅ 存在 `data/calib/dark/FJB24112232.npz`

### report/shape_trials/direction_amplitude_abba_20261201/run2/amplitude_abba_analysis.md

- ✅ 存在 `data/calib/dark/FJB24112232.npz`

### report/shape_trials/direction_amplitude_abba_20261201/run3/amplitude_abba_analysis.md

- ✅ 存在 `data/calib/dark/FJB24112232.npz`

### report/shape_trials/direction_amplitude_abba_20261201/run4/amplitude_abba_analysis.md

- ✅ 存在 `data/calib/dark/FJB24112232.npz`

### report/shape_trials/direction_amplitude_abba_20261201/run6/amplitude_abba_analysis.md

- ✅ 存在 `data/calib/dark/FJB24112232.npz`

### report/shape_trials/direction_amplitude_abba_20261201/run6_verdict_20261203.json

- ✅ 存在 `data/calib/dark/FJB24112232.npz`

### report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md

- ❌ 缺失 `data/calib/dark/<CCD`

### report/shape_trials/direction_diagnosis_20261112/direction_diagnosis_20261112.md

- ❌ 缺失 `data/debug/slm_transfer`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/attribution.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/results.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/{results`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp{02`

### report/shape_trials/dual_weight_frozen_verify_20261217/README.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z`
- ✅ 存在 `data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json`
- ✅ 存在 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z`
- ✅ 存在 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z/report.json`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/capture`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/fit`

### report/shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md

- ✅ 存在 `data/debug/dual_weight_loop_20261214`
- ✅ 存在 `data/debug/dual_weight_loop_full_20261214`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/capture`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555/fit`
- ✅ 存在 `data/slm_models`
- ✅ 存在 `data/slm_models/22030090/latest`
- ✅ 存在 `data/slm_models/22030108/latest`
- ✅ 存在 `data/slm_models/22030108/latest/frozen_parameters.json`

### report/shape_trials/dual_weight_offline_20261215/README.md

- ✅ 存在 `data/debug/dual_weight_offline_20261215/20261215T154325Z`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555`

### report/shape_trials/dual_weight_offline_20261216/README.md

- ✅ 存在 `data/debug/dual_weight_offline_20261216/20261216T031600Z`
- ✅ 存在 `data/debug/forward_baseline_20261210`

### report/shape_trials/dynamic_closed_loop_shaping_review_20261223/README.md

- ✅ 存在 `data/debug/mil_transfer_audit_20261222/report.md`
- ✅ 存在 `data/debug/pupil_geometry_criterion_review_20261223/REPORT.md`
- ✅ 存在 `data/debug/pupil_geometry_criterion_review_20261223/recompute.py`
- ✅ 存在 `data/debug/sim_pretrain_transfer_gap_20261222/sim_pretrain_transfer_gap_20261222.md`
- ✅ 存在 `data/debug/sisprnet_offline_20261222/报告.md`
- ✅ 存在 `data/debug/target_phase_net_offline_audit_20261222/AUDIT_REPORT.md`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/live/、data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/、data/debug/sim2f_issue272_onsite_20261222/、data/debug/pupil_geometry_criterion_review_20261223/、data/debug/pupil_recheck_collection_fix_20261223`
- ✅ 存在 `data/debug/transfer_v4_offline_audit_20261222/transfer_v4_offline_audit_20261222.md`
- ✅ 存在 `data/debug/yan2026_deep_cdi_prebench_20261222/audit_report.md`

### report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md

- ✅ 存在 `data/debug/dynamic_closed_loop_20261223`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/REPORT.md`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/STAGE1B_REPORT.md`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/acq_20261223T075214Z`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/analysis_20261223T084930Z.json`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/analyze_pupil_repath_20261223.py`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/analyze_stage1b_carrier_20261223.py`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/analyze_stage2_aborted_20261223.py`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/collect_pupil_repath_20261223.py`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/collect_stage1b_carrier_20261223.py`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/maskrescan_20261223T084023Z`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/maskrescan_pupil_20261223.py`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage0_20261223T074550Z`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage0_20261223T075012Z`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage0_selfcheck_20261223.py`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage1b_20261223T094034Z`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage2_20261223T115431Z`

### report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json`
- ❌ 缺失 `data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/、data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z`

### report/shape_trials/e1e2e3_offline_recheck_20261212/e1e2e3_recheck_20261212.md

- ✅ 存在 `data/capture/run8_e1e2e3_deviceverify_r3_20261208`
- ✅ 存在 `data/capture/run8_e1e2e3_deviceverify_r3_20261208/amplitude_abba_analysis.json`

### report/shape_trials/experience_review/artifacts/source_inventory.json

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/<脚本名`
- ❌ 缺失 `data/debug/analyze_transfer_response/ladder_20261023_1952`
- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956`
- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956/frozen_parameters.json`
- ❌ 缺失 `data/debug/continuous_cone_scan_20261103/scan.json`
- ✅ 存在 `data/debug/differentiable_opt`
- ✅ 存在 `data/debug/differentiable_opt/20261116_114424`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02`
- ❌ 缺失 `data/debug/direction_fresh_checkpoint_20261118、data/debug/hybrid_intensity_gate_20261118`
- ❌ 缺失 `data/debug/fit_transfer_multishape/current_20261023_1933`
- ✅ 存在 `data/debug/forward_review_20261202/panel_preflight/20261202T050446Z`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_092934`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_093042`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_100342`
- ❌ 缺失 `data/debug/gsnet_hybrid_infer/20261013_100454_477105`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r1_flat`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r2_flat`
- ❌ 缺失 `data/debug/knife_block_20261111`
- ❌ 缺失 `data/debug/light_level_probe`
- ❌ 缺失 `data/debug/local_forward_cone_20261103_2242b`
- ❌ 缺失 `data/debug/local_forward_ring_20261103_2230`
- ✅ 存在 `data/debug/mil_transfer_rounds_20261202_corrected_01`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_164549/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/baseline_a/slm_model_in_loop/20261021_170726/panel_scan/summary.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/failure.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/handoff_summary.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/large_1000/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_133250`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_{133250`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/<会话`
- ✅ 存在 `data/debug/model_in_loop_hw_collect`
- ✅ 存在 `data/debug/model_refit_20261127/anchor_normalization_audit_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/b_validation_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/fit_full_1`
- ✅ 存在 `data/debug/model_refit_20261127/fit_full_2`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_recapture_1`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep`
- ✅ 存在 `data/debug/opt_path_diag/run2_20261110_231255/summary.json`
- ✅ 存在 `data/debug/optical_path_probe`
- ✅ 存在 `data/debug/optical_path_probe/20261022_084725Z/optical_path_probe.json`
- ✅ 存在 `data/debug/optical_path_probe/20261028_083057Z`
- ✅ 存在 `data/debug/optical_path_probe/model_refit_gate_20261127/20261127_090658Z`
- ❌ 缺失 `data/debug/physical_forward_defocus/sampling_followup_evidence_20261022.json`
- ❌ 缺失 `data/debug/registration_replay_20261103/replay_2d_registration_1103.json`
- ❌ 缺失 `data/debug/sim2f_fov`
- ❌ 缺失 `data/debug/sim2f_fov_calib`
- ❌ 缺失 `data/debug/sim2f_fov_hw_20261102`
- ❌ 缺失 `data/debug/sim2f_shape_trials_production_20261102_supported`
- ❌ 缺失 `data/debug/slm_flat_stability/20261015_152929`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_174456`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_174627`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_issue_comparison`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_1943_seed_20261013`
- ❌ 缺失 `data/debug/slm_model_compare/20261014_5shape_seed_20261013_verified`
- ❌ 缺失 `data/debug/slm_model_in_loop`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_refit_analysis/paired_holdouts.json`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103208`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_110323`
- ❌ 缺失 `data/debug/slm_pib_online/<ts`
- ❌ 缺失 `data/debug/slm_transfer/20261107_135252`
- ❌ 缺失 `data/debug/slm_transfer/20261107_focus_scan/focus.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/evaluate_geometry.py`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_geometry_v1/make_geometry_figures.py`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/evaluate_psf.py`
- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/make_psf_figures.py`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2`
- ❌ 缺失 `data/debug/slm_transfer/absolute_fidelity_12bit_fixed_20261116`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_20261116/iterations/0_square.jsonl`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_rs15_20261116/iterations/0_square.jsonl`
- ❌ 缺失 `data/debug/slm_transfer/axis_mismatch_validation_20261118`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_20261118、输出`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/{results`
- ❌ 缺失 `data/debug/slm_transfer/extend_b_20261118`
- ❌ 缺失 `data/debug/slm_transfer/issue234_single_mode_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue235_parity_20261107/parity_registration_scan.json`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_20261024`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024_analysis`
- ❌ 缺失 `data/debug/slm_transfer/loss_compare_20261107_phase_sign_m1/results.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes`
- ❌ 缺失 `data/debug/slm_transfer/registration_eval_20261108/direction_gate.json`
- ❌ 缺失 `data/debug/slm_transfer/registration_eval_20261108/{direction_gate.json`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120_INVALID_firstrun`
- ❌ 缺失 `data/debug/slm_zernike_`
- ❌ 缺失 `data/debug/three_shape_reproduction/offline_bootstrap_20261023`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002/artifact_audit.json`
- ❌ 缺失 `data/debug_dedup_quarantine`
- ❌ 缺失 `data/diff_beam/backprop_square_20260910_212934`
- ❌ 缺失 `data/gs_refine_live_20261012/panel_locate_23020027_005ms`
- ❌ 缺失 `data/gs_refine_live_20261012/replay_23020027_005ms`
- ❌ 缺失 `data/gs_refine_live_20261012/weighted_gs_005ms`
- ✅ 存在 `data/hmws_zernike_probe/20261126_053859Z`
- ❌ 缺失 `data/shape_trials/blackbox_replay_20261029_212302`
- ❌ 缺失 `data/sim_calib/freeform_transfer_hw.npz`
- ✅ 存在 `data/slm_geometry_calib.npz`
- ❌ 缺失 `report/data/debug/slm_disturbance_compare/20261013_165039`
- ❌ 缺失 `report/data/debug/slm_exposure_analysis/20261013_1935/analysis_pixelwise.json`
- ❌ 缺失 `report/data/debug/slm_model_compare/20261013_psf_trial/paired_observable_holdouts.csv`
- ❌ 缺失 `report/data/debug/slm_model_in_loop/20261013_114650`
- ❌ 缺失 `report/data/debug/slm_model_in_loop/20261013_152341/panel_scan`
- ❌ 缺失 `report/data/debug/slm_model_in_loop/20261013_210403/preflight`
- ❌ 缺失 `report/data/debug/slm_model_in_loop/exposure_drift_20261013_1547`
- ❌ 缺失 `report/data/debug/slm_model_in_loop/panel_scan_20261013_2003`
- ❌ 缺失 `report/data/debug/slm_model_in_loop/panel_scan_fine_20261013_2005`
- ❌ 缺失 `report/data/debug/slm_model_in_loop/panel_scan_vertical_20261013_2007`
- ❌ 缺失 `report/data/debug/slm_model_in_loop_replay/20261013_154143`
- ❌ 缺失 `report/data/debug/slm_model_in_loop_replay/20261013_1733_four_vs_two`
- ❌ 缺失 `report/data/debug/slm_model_in_loop_replay/20261013_1748_disturbed_four_vs_two`
- ❌ 缺失 `report/data/debug/slm_model_in_loop_replay/20261013_2013_warm_vs_cold`

### report/shape_trials/experience_review/artifacts/source_inventory.md

- ✅ 存在 `data/debug`

### report/shape_trials/experience_review/shaping_experience_20261103.md

- ❌ 缺失 `data/debug/local_forward_cone_20261103_2242b`
- ❌ 缺失 `data/debug/local_forward_cone_full_hw_20261104_1130`
- ❌ 缺失 `data/debug/local_forward_cone_hw_20261104_1115`
- ❌ 缺失 `data/debug/local_forward_ring_20261103_2230`

### report/shape_trials/experiment_summary_20261016.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/gs_phase_uniformity/20261015_gradient_probe_1`
- ❌ 缺失 `data/debug/slm_exposure_analysis/20261013_1935`
- ❌ 缺失 `data/debug/slm_flat_stability/20261015_152929`
- ❌ 缺失 `data/debug/slm_gs_refine/<ts`
- ❌ 缺失 `data/debug/slm_model_in_loop/<ts`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/<ts`
- ❌ 缺失 `data/debug/uncertainty_probes_hw`

### report/shape_trials/experiment_summary_20261022.md

- ❌ 缺失 `data/debug/light_level_probe`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_133250`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_164859/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261022_{133250`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/<会话`
- ✅ 存在 `data/debug/optical_path_probe`
- ✅ 存在 `data/debug/optical_path_probe/20261022_084725Z`
- ✅ 存在 `data/debug/optical_path_probe/20261022_084725Z/optical_path_probe.json`

### report/shape_trials/flip_gray_sweep_20261203/flip_gray_sweep_report_20261204.md

- ✅ 存在 `data/debug/flip_gray_sweep_20261203_bitdepth12/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_delta512/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_roi200/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_windowsum/flip_gray_sweep_summary.csv`
- ✅ 存在 `data/debug/flip_gray_sweep_20261203_windowsum_c/flip_gray_sweep_summary.csv`

### report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.md

- ✅ 存在 `data/capture/multishape_20261210`
- ❌ 缺失 `data/capture/multishape_20261210/holdout`
- ✅ 存在 `data/capture/multishape_20261210/split.json`
- ✅ 存在 `data/debug/forward_baseline_20261210/bench_verify`
- ✅ 存在 `data/debug/forward_baseline_20261210/pilot`
- ✅ 存在 `data/debug/forward_baseline_20261210/stage3`
- ✅ 存在 `data/debug/forward_baseline_20261210/stage3/per_sample.json`
- ✅ 存在 `data/debug/forward_baseline_20261210/stage3_diag`
- ❌ 缺失 `data/debug/forward_baseline_20261210/{pilot`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ`
- ✅ 存在 `data/slm_models/22030090/latest`

### report/shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md

- ❌ 缺失 `data/capture/<新批次`

### report/shape_trials/forward_baseline_20261210/pupil_plus1_boundary_offline_20261211.md

- ✅ 存在 `data/capture/pupil_gate_20261211/occlude_scan_knee_r2/knee/frames`
- ✅ 存在 `data/capture/pupil_gate_20261211/occlude_scan_knee_r2/knee/phases`

### report/shape_trials/forward_model_gap_attribution_20261221/README.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/forward_model_gap_attribution_20261221/round3_bg15_psf_shape_and_step2_candidates.md`
- ❌ 缺失 `data/debug）`

### report/shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md

- ✅ 存在 `data/capture/multishape_20261210`
- ✅ 存在 `data/capture/multishape_20261210/stage3_manifest.json`
- ✅ 存在 `data/debug/forward_baseline_20261210/diag_main_ckpt_20261210.md`
- ✅ 存在 `data/debug/gate_psf_matrix_20261210/matrix.json`
- ✅ 存在 `data/slm_models/22030108/latest`
- ✅ 存在 `data/slm_models/22030108/latest/frozen_parameters.json`

### report/shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md

- ✅ 存在 `data/capture/multishape_20261210`
- ✅ 存在 `data/debug/forward_origin_20261211/verification.json`
- ✅ 存在 `data/debug/pupil_geometry/20261211`
- ✅ 存在 `data/debug/pupil_geometry/20261211/pupil_geometry_decision.json`

### report/shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md

- ✅ 存在 `data/debug/forward_recalib_apply_20261210/validation.json`

### report/shape_trials/fouriergsnet_offline_audit_20261222/README.md

- ✅ 存在 `data/debug/gsnet_single_model_entry_20261222`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13`

### report/shape_trials/g3_interpolation_20261128/compare.json

- ✅ 存在 `data/debug/sim2f_defocus_zoom_scan_20261102.json`

### report/shape_trials/gated_recurrent_20261107/gated_recurrent_20261107.md

- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107/REPORT.md`
- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107/results.json`
- ❌ 缺失 `data/debug/slm_transfer/gated_recurrent_20261107/weights.pt`

### report/shape_trials/gs_family_frozen_audit_20261222/README.md

- ✅ 存在 `data/debug/gs_family_frozen_audit_20261222`

### report/shape_trials/gs_refine/gs_issue_live_20261015.md

- ❌ 缺失 `data/debug/slm_gs_refine/20261015_issue_comparison`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_issue_comparison/summary.json`

### report/shape_trials/gs_refine/gs_refine_live_20261012.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/<脚本名`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_173710`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_174456`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_174627`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_175632`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_175810`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_175929`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222`
- ❌ 缺失 `data/debug/slm_gs_refine/<运行时间`
- ❌ 缺失 `data/debug_dedup_quarantine`
- ❌ 缺失 `data/gs_refine_live_20261012/gs_refine_12_005ms/slm_gs_refine/20261012_163615`
- ❌ 缺失 `data/gs_refine_live_20261012/panel_locate_23020027_005ms`
- ❌ 缺失 `data/gs_refine_live_20261012/replay_23020027_005ms`
- ❌ 缺失 `data/gs_refine_live_20261012/weighted_gs_005ms`

### report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md

- ✅ 存在 `data/debug`

### report/shape_trials/gs_refine/gs_uniformity_live_20261015.md

- ❌ 缺失 `data/debug/gs_phase_uniformity/20261015_gradient_probe_1`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_211345/best_phase.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_213818`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_213818/replay_uniformity`

### report/shape_trials/gs_refine/gsnet_hybrid_offline_20261013.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_092934`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_093042`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_093916`
- ❌ 缺失 `data/debug/gsnet_hybrid/20261013_100342`
- ❌ 缺失 `data/debug/gsnet_hybrid_camera/20261013_101118_581856`
- ❌ 缺失 `data/debug/gsnet_hybrid_camera/20261013_101248_554998`
- ❌ 缺失 `data/debug/gsnet_hybrid_infer/20261013_094228_032239`
- ❌ 缺失 `data/debug/gsnet_hybrid_infer/20261013_094258_729530`
- ❌ 缺失 `data/debug/gsnet_hybrid_infer/20261013_100454_477105`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222`
- ❌ 缺失 `data/debug/slm_gs_refine/20261012_180222/forward_diagnostic.json`
- ❌ 缺失 `data/gsnet_train/run-20260929_225847/fourier_gsnet_best.pt`

### report/shape_trials/gs_refine_fwdmodel/gs_refine_fwdmodel_calibration.md

- ❌ 缺失 `data/debug/slm_gs_refine`

### report/shape_trials/gs_refine_zernike/gs_refine_zernike_uniformity.md

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b`

### report/shape_trials/gsnet_hybrid_audit_20261222/README.md

- ✅ 存在 `data/capture/halfplane_boundary_20261215_y/summary.json`
- ✅ 存在 `data/debug/gsnet_single_entry_20261222`
- ✅ 存在 `data/debug/gsnet_single_entry_20261222/config.json`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/analysis_v4.json`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases`

### report/shape_trials/gui_closed_loop_energy_efficiency_20261125.md

- ✅ 存在 `data/debug/efficiency_match/20261123_050735Z/analysis.json`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2`
- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2/{summary.json`
- ✅ 存在 `data/diffraction_efficiency/probe_real_20261123_gate/summary.json`

### report/shape_trials/gui_closed_loop_shaping/gui_closed_loop_shaping_20261014.md

- ❌ 缺失 `data/debug/slm_gs_refine/20261014_100441/replay/00_flat.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_100441/replay/02_best.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_143035/replay/00_flat.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_143035/replay/02_best.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_{100441`
- ❌ 缺失 `data/debug/slm_gs_refine/<时间戳`

### report/shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.md

- ✅ 存在 `data/capture/halfplane_boundary_20261215_y`
- ✅ 存在 `data/capture/halfplane_boundary_20261216_y_dense1`
- ✅ 存在 `data/debug/target_phase_next_capture_20261216/fit_diagnosis/fit_diagnosis.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261216/raw_verify/raw_verify_evidence.json`

### report/shape_trials/hmws_zernike_probe/artifacts/optical_path_record.json

- ❌ 缺失 `data/debug/optical_path_probe/hmws_zernike_probe_20261124/20261124_140809Z/optical_path_probe.json`
- ✅ 存在 `data/slm_geometry_calib.npz`

### report/shape_trials/hmws_zernike_probe/artifacts/probe_config.json

- ✅ 存在 `data/hmws_zernike_probe`

### report/shape_trials/hmws_zernike_probe/hmws_zernike_probe_20261124.md

- ✅ 存在 `data/hmws_zernike_probe`
- ✅ 存在 `data/hmws_zernike_probe/20261124_141243Z`
- ✅ 存在 `data/hmws_zernike_probe/20261126_053859Z`
- ✅ 存在 `data/hmws_zernike_probe/20261126_053859Z/summary.json`

### report/shape_trials/hw_defocus_zernike/artifacts/plan_20261021.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_groups_20261021/focus_calibration`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/plan_20261022.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/README.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/_quarantine_20261022_mixed`
- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/dz_noise_hw_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/dz_scan_hw_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/dz_scan_model_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261020`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/groups_manifest.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_noise_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/n`
- ❌ 缺失 `data/debug/hw_groups_20261020/plan_all.json`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax11`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax11/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax15`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax15/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax20`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax20/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax25`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax25/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax3`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax4`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax6`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax6/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax8`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield_nmax8/n变量组`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/plan.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/plan_all.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/plan_zernike_farfield.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax8.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/zernike_farfield_nmax3/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax3.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_groups_20261020/zernike_farfield_nmax4/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round1_20261020/hw_zernike_sweep_20261020b/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/dz_noise_hw_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/dz_scan_hw_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/dz_scan_model_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/groups_manifest.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_noise_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_noise_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/focus_calibration`
- ❌ 缺失 `data/debug/hw_groups_20261021/manifest.json/n`
- ❌ 缺失 `data/debug/hw_groups_20261021/n曝光`
- ❌ 缺失 `data/debug/hw_groups_20261021/plan.json`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8/n变量组`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.json/n[done`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz/n`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/groups_manifest_failed_round.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_noise_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_noise_hw_gs/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/n`
- ❌ 缺失 `data/debug/hw_groups_20261021/plan.json`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield/phases/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax11/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax15/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax20/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax25/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax3/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax4/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax6/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8`
- ❌ 缺失 `data/debug/hw_groups_20261021/zernike_farfield_nmax8/n变量组`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/manifest.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/plan.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_groups_20261021/focus_calibration`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax11/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11/phase_nmax11.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax15/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15/phase_nmax15.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax20/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20/phase_nmax20.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax25/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25/phase_nmax25.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax3/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3/phase_nmax3.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax4/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax6/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6/phase_nmax6.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_groups_20261021/zernike_farfield_nmax8/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8/phase_nmax8.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax11/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax15/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax20/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax25/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax3/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax4/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax6/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_order_nmax8/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_stage_a/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`

### report/shape_trials/hw_defocus_zernike/artifacts/round2_20261021/hw_zernike_sweep_20261021/zernike_stage_a_1/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/archive_manifest.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_002.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_003.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_004.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_005.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_006.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_007.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_008.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/frame_009.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_002.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_003.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_004.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_005.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_006.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_007.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_008.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_009.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_010.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_011.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_012.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_013.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_014.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_015.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_016.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_017.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_018.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_019.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_020.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_021.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_022.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/frame_023.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_002.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_003.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_004.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_005.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_006.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_007.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_008.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_009.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_010.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_011.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_012.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_013.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_014.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_015.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_016.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_017.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_018.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_019.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_020.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_021.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_022.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_023.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_024.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_025.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_026.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_027.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_028.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/frame_029.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration/slm1_20261022_105213.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration/slm1_20261022_115811.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration/slm1_20261022_142207.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/groups_manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/plan.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/run_config.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/frame_000.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/frame_001.npz`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/hw_summary.png`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/measurements.csv`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/measurements.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/run_config.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/manifest.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/after_nmax11.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/before_nmax11.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/best_phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/fit_coefficients_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/spgd_nmax11.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/after_nmax15.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/before_nmax15.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/best_phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/fit_coefficients_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/spgd_nmax15.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/after_nmax20.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/before_nmax20.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/best_phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/fit_coefficients_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/spgd_nmax20.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/after_nmax25.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/before_nmax25.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/best_phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/fit_coefficients_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/spgd_nmax25.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/after_nmax3.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/before_nmax3.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/best_phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/fit_coefficients_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/spgd_nmax3.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/after_nmax4.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/before_nmax4.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/fit_coefficients_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/spgd_nmax4.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/after_nmax6.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/before_nmax6.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/best_phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/fit_coefficients_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/spgd_nmax6.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/after_nmax8.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/baseline_flat.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/baseline_gs_freeform.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/before_nmax8.png`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/best_phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/fit_coefficients_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/spgd_nmax8.csv`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/summary.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/summary.json`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/dz_noise_hw_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/dz_scan_hw_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/dz_scan_model_gs/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/groups_manifest.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_noise_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration`
- ❌ 缺失 `data/debug/hw_groups_20261022/manifest.json/n`
- ❌ 缺失 `data/debug/hw_groups_20261022/n曝光`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax11/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax15/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax20/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax25/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax3/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax4/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax6/n变量组`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/n分组清单`
- ❌ 缺失 `data/debug/hw_groups_20261022/zernike_farfield_nmax8/n变量组`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/summary.json/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/summary.json/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/summary.json/n`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/manifest.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/plan.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax11/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/phase_nmax11.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax15/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/phase_nmax15.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax20/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/phase_nmax20.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax25/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/phase_nmax25.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax3/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/phase_nmax3.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax4/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/phase_nmax4.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax6/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/phase_nmax6.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_groups_20261022/zernike_farfield_nmax8/run_config.json

- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/phase_nmax8.npy`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax11/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax15/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax20/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax25/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax3/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax4/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax6/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_order_nmax8/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_1/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_2/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_3/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_4/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_5/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_6/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/artifacts/round3_20261022/hw_zernike_sweep_20261022/zernike_stage_a_7/summary.json

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_6/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md

- ❌ 缺失 `data/debug/bench_settings/focus_probe/slm1_20261020_093932.json`
- ❌ 缺失 `data/debug/hw_groups_20261020`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261020/groups_manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261020/plan_all.json`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_groups_20261020/zernike_farfield/phases/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261020b`

### report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md

- ❌ 缺失 `data/debug/hw_groups_20261021`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261021/focus_calibration`
- ❌ 缺失 `data/debug/hw_groups_20261021/focus_calibration/slm1_20261021_154749.json`
- ❌ 缺失 `data/debug/hw_groups_20261021/groups_manifest.json`
- ❌ 缺失 `data/debug/hw_groups_20261021/plan.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_1/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_2/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_3/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_4/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_5/stage_a.npz`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261021/zernike_stage_a_6/stage_a.npz`

### report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261022.md

- ❌ 缺失 `data/debug/_quarantine_20261022_mixed/hw_zernike_sweep_20261022/zernike_order_nmax3/summary.json`
- ❌ 缺失 `data/debug/hw_groups_20261022`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_hw_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/dz_scan_model_gs`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration`
- ❌ 缺失 `data/debug/hw_groups_20261022/focus_calibration/slm1_20261022_142207.json`
- ❌ 缺失 `data/debug/hw_groups_20261022/groups_manifest.json`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax11/phase_nmax11.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax15/phase_nmax15.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax20/phase_nmax20.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax25/phase_nmax25.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax3/phase_nmax3.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/phase_nmax4.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax6/phase_nmax6.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax8/phase_nmax8.npy`
- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_stage_a_7/stage_a.npz`

### report/shape_trials/hw_depth_matched/hw_depth_matched_20261105.md

- ❌ 缺失 `data/debug/zernike_probe_hardware/issue229/analysis/twin_gap`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_atomic_full/frames_selection.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_128/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_16/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_32/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_64/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1000/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1200/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1500/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1700/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_200/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_600/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_12/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_19/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_30/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_7/frame_000.npz`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_atomic_full/PROVENANCE.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_128/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_16/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_24/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_32/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_40/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_48/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_64/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/blaze_96/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/blaze/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/selected.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_100/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1000/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1100/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1200/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1300/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1400/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1500/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1600/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1700/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_200/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_300/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_400/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_500/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_600/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_700/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_800/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_900/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_10/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_11/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_12/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_13/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_14/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_15/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_16/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_17/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_18/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_19/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_20/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_21/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_22/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_23/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_24/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_25/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_26/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_27/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_28/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_29/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_30/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_7/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_8/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/nmax_9/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/zernike/run_config.json`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_gs_square/blaze/run_config.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_gs_square/frames_selection.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_002.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_005.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_007.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_001.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_005.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_008.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_009.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_011.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_014.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_017.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_011.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_018.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_023.npz`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_gs_square/PROVENANCE.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/run_config.json`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_gs_square/sides/run_config.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_gs_square/zernike/run_config.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_retest_frozen/PROVENANCE.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/blaze_32/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/blaze_40/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/blaze_48/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/blaze/run_config.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/nmax_17/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/nmax_18/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/nmax_19/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen/zernike/run_config.json`

### report/shape_trials/hw_gs_square_scans/artifacts/20261023_retest_power_changed/PROVENANCE.json

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/blaze_32/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/blaze_40/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/blaze_48/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/blaze/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/manifest.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/measurements.csv`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/measurements.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/nmax_17/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/nmax_18/metrics.json`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed/zernike/nmax_19/metrics.json`

### report/shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_atomic_full/sides/side_1200/pupil_phase.npy`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_002.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_005.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/blaze/frame_007.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_001.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_005.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_008.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_009.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_011.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_014.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/sides/frame_017.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_000.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_011.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_018.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_gs_square/zernike/frame_023.npz`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_frozen`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261023_retest_power_changed`

### report/shape_trials/hw_window_20261130_direction_freeze/route/axis_route_assert.json

- ✅ 存在 `data/debug/hw_window_20261130_panel_state_retry1/20261201T021432Z/panel_state_dump.json`
- ✅ 存在 `data/debug/hw_window_20261130_route_retry1/stage_p_panel_routing`
- ❌ 缺失 `data/debug/issue247_panel_20261128/stage_p_panel_routing`

### report/shape_trials/hw_window_20261130_direction_freeze/route/axis_route_assert.md

- ✅ 存在 `data/debug/hw_window_20261130_route_retry1/stage_p_panel_routing`
- ❌ 缺失 `data/debug/issue247_panel_20261128/stage_p_panel_routing`

### report/shape_trials/hw_window_20261130_direction_freeze/verdict/direction_verdict.json

- ✅ 存在 `data/debug/hw_window_20261130_dir_full`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r1_flat`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r2_flat`

### report/shape_trials/hw_window_20261130_direction_freeze/verdict/direction_verdict.md

- ✅ 存在 `data/debug/hw_window_20261130_dir_full`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r1_flat`
- ✅ 存在 `data/debug/hw_window_20261130_dir_r2_flat`
- ✅ 存在 `data/debug/issue247_panel_20261128/analysis.json`

### report/shape_trials/hwverify_20261209/hwverify_20261209.md

- ✅ 存在 `data/capture/hwverify_20261209T014150Z`
- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z/manifest.json`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq`
- ✅ 存在 `data/slm_configs`

### report/shape_trials/ideal_path_static_test_20261117/README.md

- ❌ 缺失 `data/debug/ideal_path_static_test/20261117_195803`
- ✅ 存在 `data/debug/optical_path_probe/ideal_path_static_test/20261117_114249Z`

### report/shape_trials/issue230_refeed/issue230_refeed_20261105.md

- ❌ 缺失 `data/debug/issue230_refeed/analysis/_refeed_models.py`
- ❌ 缺失 `data/debug/issue230_refeed/run01`
- ❌ 缺失 `data/debug/zernike_probe_hardware/issue229/analysis/_harness_task2_run02.py`

### report/shape_trials/issue235_model_fill_diagnostic_20261117/diagnostic.json

- ❌ 缺失 `data/debug/issue235_model_fill_20261117`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741`
- ✅ 存在 `data/slm_geometry_calib.npz`

### report/shape_trials/issue235_model_fill_diagnostic_20261117/issue235_model_fill_diagnostic_20261117.md

- ❌ 缺失 `data/debug/issue235_model_fill_20261117`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741`

### report/shape_trials/issue235_model_fill_diagnostic_20261117/summary.md

- ❌ 缺失 `data/debug/issue235_model_fill_20261117`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741`

### report/shape_trials/issue235_zero_order_four_method_20261120/issue235_zero_order_four_method_20261120.md

- ❌ 缺失 `data/debug/issue235_center_20261117`
- ❌ 缺失 `data/debug/issue235_center_20261117/flat.npy`
- ❌ 缺失 `data/debug/issue235_center_20261117/summary.json`

### report/shape_trials/issue247_waveform_attribution_20261123/issue247_waveform_attribution_20261123.md

- ❌ 缺失 `data/debug/hw_window_20261123_issue247_waveform_attribution`
- ✅ 存在 `data/debug/optical_path_probe/issue247_attribution_20261123/20261124_011148Z/optical_path_record.json`

### report/shape_trials/issue247_zero_order_20261117/issue247_zero_order_20261117.md

- ❌ 缺失 `data/debug/issue247_analysis_20261117`
- ❌ 缺失 `data/debug/issue247_tilt_20261117`

### report/shape_trials/issue270_gsnet_bench_physics_fixes_20261221/README.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/gsnet_bench_full_20261221/20261221T070008Z`
- ❌ 缺失 `data/debug/gsnet_bench_full_20261221/<UTC`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13`

### report/shape_trials/jepa_budget_scaling_20261221/analysis.json

- ✅ 存在 `data/debug/jepa/budget_scaling_task_b`

### report/shape_trials/jepa_budget_scaling_20261221/README.md

- ✅ 存在 `data/debug/jepa/budget_scaling_task_b`
- ✅ 存在 `data/debug/jepa/budget_scaling_task_b/anchor_check.json`

### report/shape_trials/jepa_budget_scaling_20261221/tables.md

- ✅ 存在 `data/debug/jepa/budget_scaling_task_b`

### report/shape_trials/jepa_frozen_alignment_audit_20261222/README.md

- ✅ 存在 `data/debug/jepa_offline_audit_20261222`
- ✅ 存在 `data/debug/jepa_offline_audit_20261222/_config_threshold_drift.json`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/phases/{cross`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/phases/{cross`

### report/shape_trials/jepa_offline_supplement_20261219/analysis.json

- ✅ 存在 `data/debug/jepa/supplement_task_a_disturbances`
- ✅ 存在 `data/debug/jepa/supplement_task_b_disturbances`

### report/shape_trials/jepa_offline_supplement_20261219/README.md

- ✅ 存在 `data/debug/jepa/supplement_task_a_disturbances`
- ✅ 存在 `data/debug/jepa/supplement_task_b_disturbances`

### report/shape_trials/jepa_offline_task_a_slm_shaping_20261218.md

- ❌ 缺失 `data/debug/jepa/task_a_arms_seed{0..4`
- ✅ 存在 `data/debug/jepa/task_a_baseline`
- ✅ 存在 `data/debug/jepa/task_a_baseline_frozen`
- ✅ 存在 `data/debug/jepa/task_a_baseline_frozen/baseline_metrics.json`

### report/shape_trials/jepa_offline_task_b_dm_wfless_20261218.md

- ✅ 存在 `data/debug/jepa/task_b_data/oracle_check.json`
- ✅ 存在 `data/debug/jepa/task_b_data/solvable_subset.json`
- ✅ 存在 `data/debug/jepa/task_b_data/splits.json`
- ❌ 缺失 `data/debug/jepa/task_b_seed{0..4`

### report/shape_trials/jepa_offline_verification_20261219/README.md

- ✅ 存在 `data/debug/jepa`

### report/shape_trials/jepa_offline_verification_20261219/verification_metrics.json

- ✅ 存在 `data/debug/jepa`

### report/shape_trials/jepa_sim2real_20261221/README.md

- ✅ 存在 `data/debug/bench_forward_calib_20261208/replay`
- ✅ 存在 `data/debug/jepa/sim2real_20261221`
- ✅ 存在 `data/debug/jepa/sim2real_20261221/dm.json`
- ❌ 缺失 `data/debug/jepa/sim2real_20261221/{probe`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z`

### report/shape_trials/joint_refit_20261128/joint_refit.json

- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/axis_mapping_status.json`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0000_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0001_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0002_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0003_flat.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0044_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0045_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0046_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0047_blaze2d_px128_py192_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0048_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0049_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0050_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0051_blaze2d_px128_py192_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0052_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0053_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0054_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0055_blaze2d_px192_py128_sx+1_sy+1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0056_blaze2d_px192_py128_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0057_blaze2d_px192_py128_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0058_blaze2d_px192_py128_sx+1_sy-1.npy`
- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis/frames/0059_blaze2d_px192_py128_sx+1_sy-1.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/probe_meta.json`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/00_ramp_x.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/00_ramp_y.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/01_ramp_x.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z/stage_c_direction_probe/raw/01_ramp_y.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_analysis/analysis_20261127.json`
- ✅ 存在 `data/debug/unified_missing_20261127_dark_window/stage_b_dark_signal/raw/00_dark.npy`
- ✅ 存在 `data/debug/unified_missing_20261127_signal_window/pairing.json`
- ✅ 存在 `data/debug/unified_missing_20261127_signal_window/stage_b_dark_signal/raw/01_signal.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/measurement.json`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/00_flat_scale993_f00.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/00_flat_scale993_f01.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/00_flat_scale993_f02.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/01_grating_x_p128_scale993_f00.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/01_grating_x_p128_scale993_f01.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/01_grating_x_p128_scale993_f02.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/02_grating_y_p128_scale993_f00.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/02_grating_y_p128_scale993_f01.npy`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z/raw/02_grating_y_p128_scale993_f02.npy`

### report/shape_trials/joint_refit_20261128/summary.md

- ❌ 缺失 `data/debug/hw_window_20261121b/issue247_axis`
- ✅ 存在 `data/debug/unified_missing_20261127_1412Z`
- ✅ 存在 `data/debug/unified_missing_20261127_analysis`
- ❌ 缺失 `data/debug/unified_missing_20261127_{dark`
- ✅ 存在 `data/debug/xy_grating_scale/20261127_2030Z`

### report/shape_trials/light_field_shaping_weekly_20261211/light_field_shaping_weekly_20261211.md

- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ/analysis.json`

### report/shape_trials/local_forward/artifacts/results.json

- ❌ 缺失 `data/debug/local_forward_cone_20261103_2242b`

### report/shape_trials/loss_compare_20261107/loss_compare_20261107.md

- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json`
- ❌ 缺失 `data/debug/slm_transfer/loss_compare_20261107_phase_sign_m1`
- ❌ 缺失 `data/debug/slm_transfer/loss_compare_20261107_phase_sign_m1/results.json`

### report/shape_trials/magnification_alignment_20261128/alignment.json

- ✅ 存在 `data/slm_geometry_calib.npz`

### report/shape_trials/mil_transfer_loop_20261130/artifacts/fault_session_20261130.json

- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda`
- ❌ 缺失 `data/debug/mil_transfer_rounds_20261130_square_autoexp/session`
- ✅ 存在 `data/slm_models/22030108/latest/frozen_parameters.json`

### report/shape_trials/mil_transfer_loop_20261130/artifacts/real_run_session_20261201.json

- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda`
- ❌ 缺失 `data/debug/mil_transfer_rounds_20261201_square_autoexp/session`
- ✅ 存在 `data/slm_models/22030108/latest/frozen_parameters.json`

### report/shape_trials/mil_transfer_loop_20261130/artifacts/real_run_session_20261202_windowed.json

- ✅ 存在 `data/debug/closed_loop_timing_20261128_cuda`
- ✅ 存在 `data/debug/mil_transfer_rounds_20261202_corrected_01/session`

### report/shape_trials/model_direction_hw_20261117/diagnostic_analysis.json

- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741`

### report/shape_trials/model_direction_hw_20261117/diagnostic_analysis_win0.json

- ❌ 缺失 `data/debug/square1000_model_diag_win0_20261117`

### report/shape_trials/model_direction_hw_20261117/diagnostic_analysis_win163.json

- ❌ 缺失 `data/debug/square1000_model_diag_win163_20261117`

### report/shape_trials/model_direction_hw_20261117/model_direction_hw_20261117.md

- ❌ 缺失 `data/debug/issue235_beam_center/diff_20261117_170647_v2/summary.json`
- ❌ 缺失 `data/debug/knife_block_20261111`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741（不占设备）`
- ❌ 缺失 `data/debug/square1000_model_diag_win0_20261117`
- ✅ 存在 `data/slm_geometry_calib.npz`

### report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md

- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_164549/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_164549/manifest.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170435/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/baseline_a/slm_model_in_loop/20261021_170726/panel_scan/summary.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/baseline_a/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_170646/manifest.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/large_1000/stage.log`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/manifest.json`

### report/shape_trials/model_in_loop/model_in_loop_live_20261013.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/slm_disturbance_compare/20261013_165039`
- ❌ 缺失 `data/debug/slm_disturbance_compare/20261013_165039/disturbance.json`
- ❌ 缺失 `data/debug/slm_exposure_analysis/20261013_1935/analysis_pixelwise.json`
- ❌ 缺失 `data/debug/slm_exposure_analysis/20261013_1935/analysis_with_repeat.json`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_1943_seed_20261013`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_2015_new_session/phase_bandwidth_paired.csv`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_2015_new_session/psf_paired.csv`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_phase_bandwidth_trial/paired_holdouts.csv`
- ❌ 缺失 `data/debug/slm_model_compare/20261013_psf_trial/paired_observable_holdouts.csv`
- ❌ 缺失 `data/debug/slm_model_in_loop`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_105911/bench_geometry.json`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_110921`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_111258`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_112034`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_113152`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_142415`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341/panel_scan`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152831`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_173039`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_173230`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_174628`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_174740`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_201100`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_201229`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_202804`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203426`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203553`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203702`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_203905`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_204410`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_210403/preflight`
- ❌ 缺失 `data/debug/slm_model_in_loop/<时间戳`
- ❌ 缺失 `data/debug/slm_model_in_loop/exposure_drift_20261013_1547`
- ❌ 缺失 `data/debug/slm_model_in_loop/exposure_flat_20261013_191614`
- ❌ 缺失 `data/debug/slm_model_in_loop/panel_scan_20261013_2003`
- ❌ 缺失 `data/debug/slm_model_in_loop/panel_scan_fine_20261013_2005`
- ❌ 缺失 `data/debug/slm_model_in_loop/panel_scan_vertical_20261013_2007`
- ❌ 缺失 `data/debug/slm_model_in_loop/short_exposure_20261013_1553`
- ❌ 缺失 `data/debug/slm_model_in_loop/short_exposure_shaped_20261013_1558`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_154143`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_160630_fixed040`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_1733_four_vs_two`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_1748_disturbed_four_vs_two`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261013_2013_warm_vs_cold`

### report/shape_trials/model_in_loop/model_in_loop_live_20261014.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/slm_disturbance_compare/20261013_165039/disturbance_panel_rad.npy`
- ❌ 缺失 `data/debug/slm_model_compare/20261014_5shape_seed_20261013_verified`
- ❌ 缺失 `data/debug/slm_model_in_loop`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_refit_analysis/paired_holdouts.json`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit`
- ❌ 缺失 `data/debug/worktrees/model-in-loop-20261014`

### report/shape_trials/model_in_loop/model_in_loop_live_20261015.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/slm_flat_stability/20261015_152929`
- ❌ 缺失 `data/debug/slm_panel_locate/20261015_152101`

### report/shape_trials/model_in_loop/model_in_loop_live_20261016.md

- ❌ 缺失 `data/debug/slm_flat_stability/20261016_model_in_loop_preflight`
- ❌ 缺失 `data/debug/slm_model_in_loop`

### report/shape_trials/model_in_loop/model_in_loop_live_20261019.md

- ❌ 缺失 `data/debug/alignment_probe/20261019_focus_coma`
- ❌ 缺失 `data/debug/alignment_probe/20261019_focus_coma_verify`
- ❌ 缺失 `data/debug/alignment_probe/20261019_realign`
- ❌ 缺失 `data/debug/model_in_loop_auto/20261019_camera_reposition`
- ❌ 缺失 `data/debug/model_in_loop_hw_runbook/20261019_corrected_geometry`
- ✅ 存在 `data/debug/model_in_loop_hw_sweep/20261019_105952`
- ❌ 缺失 `data/debug/slm_model_in_loop`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_094121`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_094121/panel_scan`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_100334`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103208`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_110323`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_111941`

### report/shape_trials/model_in_loop/model_in_loop_next_steps_20261013.md

- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_210403/preflight`
- ❌ 缺失 `data/debug/slm_model_in_loop/<时间戳`

### report/shape_trials/model_in_loop/model_in_loop_pause_handoff_20261013.md

- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650`
- ❌ 缺失 `data/debug/slm_model_in_loop/<时间戳`

### report/shape_trials/model_in_loop/model_in_loop_record_20261021_172309.md

- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/bench_geometry.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/best_phase.npy`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/failure.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/fitted_coefficients.npy`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/handoff_summary.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/model_error_terms.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/preflight/flat.npz`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/probes/manifest.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/run_config.json`
- ❌ 缺失 `data/debug/model_in_loop_hw_ab/20261021_172236/baseline_a/slm_model_in_loop/20261021_172309/source_amplitude.npy`

### report/shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md

- ❌ 缺失 `data/debug/beam_extent`
- ❌ 缺失 `data/debug/bench_settings`
- ❌ 缺失 `data/debug/bench_settings/20261017_ladder_diag.log`
- ❌ 缺失 `data/debug/bench_settings/exposure_probe/20261024_110551.json`
- ✅ 存在 `data/debug/slm_bench_calibration/20261026_091101/panel_scan`
- ❌ 缺失 `data/debug/slm_model_in_loop`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261016_173002`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261016_174330`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1745_soft_edge_abba`

### report/shape_trials/model_in_loop/physical_forward_defocus_live_20261022.md

- ❌ 缺失 `data/debug/physical_forward_defocus`

### report/shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md

- ❌ 缺失 `data/debug/physical_forward_defocus`
- ❌ 缺失 `data/debug/physical_forward_defocus/sampling_followup_evidence_20261022.json`

### report/shape_trials/model_in_loop/uncertainty_probe_hw_20261016.md

- ❌ 缺失 `data/debug/uncertainty_probes_hw`
- ❌ 缺失 `data/debug/uncertainty_probes_sim`
- ❌ 缺失 `data/debug/uncertainty_selector_sweep`

### report/shape_trials/model_optim_efficiency_20261116/model_optim_efficiency_20261116.md

- ❌ 缺失 `data/debug/slm_transfer/absolute_fidelity_12bit_fixed_20261116`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_20261116`
- ❌ 缺失 `data/debug/slm_transfer/anchored_m3_rs15_20261116`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/checkpoints/M3_illumination/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/{results`

### report/shape_trials/mosquito_tracker_dynamic_gate_ABC_20261218.md

- ✅ 存在 `data/capture/motivation`

### report/shape_trials/multishape1200/wall_clock_budget_20261111.md

- ❌ 缺失 `data/debug/slm_transfer/diffopt_dispatch_20261110/results_{head`
- ❌ 缺失 `data/debug/slm_transfer/multishape1200_20261027`
- ❌ 缺失 `data/debug/slm_transfer/repro1200_20261109`

### report/shape_trials/multishape_capability/artifacts/no_gs_20261024/anchored_cv_config.json

- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926/anchored`

### report/shape_trials/multishape_capability/artifacts/no_gs_20261024/anchored_cv_direction.json

- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024`

### report/shape_trials/multishape_capability/artifacts/no_gs_20261024/combined.json

- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926/anchored`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_20261024`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024`

### report/shape_trials/multishape_capability/artifacts/no_gs_20261024/initial_direction_recovered.json

- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926/anchored`

### report/shape_trials/multishape_capability/artifacts/reproduction_20261023/figure_data.json

- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956/frozen_parameters.json`
- ❌ 缺失 `data/debug/fit_transfer_multishape/exact_grid_20261023_1935/iterations.pkl`
- ❌ 缺失 `data/debug/fit_transfer_multishape/exact_grid_20261023_1935/result.json`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002/manifest.json`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002/summary.json`

### report/shape_trials/multishape_capability/capability_rectangle_20261023_191444.md

- ❌ 缺失 `data/debug/multishape_forward/rectangle08_20261023_191444`

### report/shape_trials/multishape_capability/capability_square_20261023_182153.md

- ❌ 缺失 `data/debug/multishape_forward/square_20261023_182153`

### report/shape_trials/multishape_capability/capability_star_20261023_191213.md

- ❌ 缺失 `data/debug/multishape_forward/star08_20261023_191213`

### report/shape_trials/multishape_capability/capability_triangle_20261023_191105.md

- ❌ 缺失 `data/debug/multishape_forward/triangle08_20261023_191105`

### report/shape_trials/multishape_capability/diagnosis_and_transfer_20261023.md

- ❌ 缺失 `data/debug/analyze_transfer_direction/anchored_20261023_2002`
- ❌ 缺失 `data/debug/analyze_transfer_response/ladder_20261023_1952`
- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956`
- ❌ 缺失 `data/debug/capture_transfer_response/ladder_20261023_1952`
- ❌ 缺失 `data/debug/fit_transfer_multishape/current_20261023_1933`
- ❌ 缺失 `data/debug/fit_transfer_multishape/exact_grid_20261023_1935`
- ❌ 缺失 `data/debug/fit_transfer_multishape/history_20261023_1925`
- ❌ 缺失 `data/debug/fit_transfer_multishape/history_20261023_1935_r2`
- ❌ 缺失 `data/debug/multishape_forward/square_20261023_181846`
- ❌ 缺失 `data/debug/transfer_multishape_experiment/capture_20261023_1905`
- ❌ 缺失 `data/debug/transfer_multishape_experiment/capture_20261023_1938`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002/artifact_audit.json`
- ❌ 缺失 `data/debug/validate_transfer_shapes/paired_20261023_1942`

### report/shape_trials/multishape_capability/physical_multishape_reproduction_20261023.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/analyze_transfer_direction/anchored_20261023_2002`
- ❌ 缺失 `data/debug/analyze_transfer_response/ladder_20261023_1952`
- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956`
- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956/frozen_parameters.json`
- ❌ 缺失 `data/debug/capture_transfer_response/ladder_20261023_1952`
- ❌ 缺失 `data/debug/fit_transfer_multishape/current_20261023_1933/frozen_parameters.json`
- ❌ 缺失 `data/debug/fit_transfer_multishape/exact_grid_20261023_1935`
- ❌ 缺失 `data/debug/slm_transfer/$(Get-Date`
- ❌ 缺失 `data/debug/slm_transfer/20261026_094555`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926/anchored`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_20261024_0926/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_20261024`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024`
- ❌ 缺失 `data/debug/slm_transfer/live_no_gs_cv_anchored_20261024_analysis`
- ❌ 缺失 `data/debug/slm_transfer/new_synthetic_session`
- ❌ 缺失 `data/debug/slm_transfer/synthetic_20261024_shapes`
- ❌ 缺失 `data/debug/slm_transfer/synthetic_20261024_shift`
- ❌ 缺失 `data/debug/three_shape_reproduction/$tag`
- ❌ 缺失 `data/debug/three_shape_reproduction/offline_bootstrap_20261023`
- ❌ 缺失 `data/debug/transfer_integration/live_20261023`
- ❌ 缺失 `data/debug/transfer_integration/replay_20261023`
- ❌ 缺失 `data/debug/transfer_multishape_experiment/capture_20261023_1938`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002`
- ❌ 缺失 `data/debug/validate_transfer_shapes/paired_20261023_1942`

### report/shape_trials/multishape_capability/shape_comparison_20261023.md

- ❌ 缺失 `data/debug/multishape_forward`
- ❌ 缺失 `data/debug/multishape_forward/rectangle08_20261023_191444`
- ❌ 缺失 `data/debug/multishape_forward/square_20261023_182153`
- ❌ 缺失 `data/debug/multishape_forward/star08_20261023_191213`
- ❌ 缺失 `data/debug/multishape_forward/triangle08_20261023_191105`
- ❌ 缺失 `data/debug/physical_forward_defocus/capture_after_focus_20261023_145446/seed_probe000.npy`

### report/shape_trials/multishape_scale/artifacts/plan_20261028.json

- ❌ 缺失 `data/debug/slm_transfer/carrier_probe_20261028/carrier_probe.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s200`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s600`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/zero_ref`
- ❌ 缺失 `data/debug/slm_transfer/no_gs_ccd_moved_20261027_2106/model640/frozen_parameters.json`

### report/shape_trials/multishape_scale/artifacts/star_stage_traces_20261029.json

- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/mono12_continue/recording/process.csv`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/mono12_cv/recording/process.csv`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/mono12_dense/recording/process.csv`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_strict_cold_s200/star/shape/star/transport_cv/recording/process.csv`

### report/shape_trials/multishape_scale/live_20261029_device_session.md

- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/lanes`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029_analytic_init_s600/circle_powerA_20261029`

### report/shape_trials/multishape_scale/multishape_scale_analysis_20261028.md

- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200`

### report/shape_trials/multishape_scale/multishape_scale_live_20261028.md

- ✅ 存在 `data/debug/optical_path_probe/retry_20261029/20261029_013227Z/optical_path_probe.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261029/p20261029`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200`

### report/shape_trials/multishape_scale/multishape_scale_planning_20261028.md

- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s1200`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s200`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/s600`

### report/shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md

- ✅ 存在 `data/debug/optical_path_probe/20261028_083057Z`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028/r2_next`

### report/shape_trials/multishape_scale/square_1000_diff_abba_20261030.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/axial_conditional_NEW`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/square1000_diff_experiment_NEW`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/square1000_diff_preview_NEW`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261030/square1000_model_diagnostic_20261030_v7/defect_sim`

### report/shape_trials/multistart_batch_and_cpu_gpu_analysis_20261121.md

- ✅ 存在 `data/debug/differentiable_opt/20261116_114424`
- ❌ 缺失 `data/debug/differentiable_opt/multistart_batch_20261116.{json`

### report/shape_trials/newton_raphson_offline_audit_20261222/README.md

- ✅ 存在 `data/debug/yan2026_newton_raphson_offline_20261222`

### report/shape_trials/no_gs_ccd_moved/analysis_20261027.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/slm_transfer/no_gs_ccd_moved_20261027_2106`
- ❌ 缺失 `data/debug/slm_transfer/no_gs_ccd_moved_20261027_2106/local_shape1200`

### report/shape_trials/no_gs_ccd_moved/live_20261027.md

- ❌ 缺失 `data/debug/slm_transfer/no_gs_ccd_moved_20261027_2106`

### report/shape_trials/offaxis_principle_size_20261224/README.md

- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json`
- ✅ 存在 `data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z`
- ❌ 缺失 `data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z/、data/debug/offaxis_size_20261224/offaxis_size_sweep_20261224.json`
- ✅ 存在 `data/debug/offaxis_size_20261224/offaxis_size_sweep_20261224.json`

### report/shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md

- ❌ 缺失 `data/debug/offline_refit_20261118_freshep`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/ablate_direction_failure_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/cross_mode_match_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/defocus_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/eval_direction_gate_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/eval_intensity_no_residual_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/eval_intensity_zero_step_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/noise_budget_direction_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/pc1_sign_check_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/response_rank_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/scale_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/sigma_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_freshep/window_sweep_20261118.py`
- ❌ 缺失 `data/debug/offline_refit_20261118_geoinit`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_20261118`
- ❌ 缺失 `data/debug/slm_transfer/current_epoch_zernike_direction_20261118、输出`

### report/shape_trials/offline_sota_bench_20261210/README.md

- ✅ 存在 `data/debug/offline_sota_bench_20261210`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/phases`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210`

### report/shape_trials/optical_path_status_20261109.md

- ✅ 存在 `data/calibration/wfs_light_pupil_probe.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_scale_20261028`
- ❌ 缺失 `data/debug/slm_transfer/repro1200_aperture_closed_20261109_1910`

### report/shape_trials/optical_path_status_20261110.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/issue235_beam_center/run_20261110_223351`
- ✅ 存在 `data/debug/opt_path_diag/focus_20261110_230338`
- ✅ 存在 `data/debug/opt_path_diag/run2_20261110_231255`
- ✅ 存在 `data/debug/opt_path_diag/run2_20261110_231255/summary.json`
- ✅ 存在 `data/debug/opt_path_diag/run_20261110_230000`
- ❌ 缺失 `data/debug/registration_replay_20261103/replay_2d_registration_1103.json`
- ❌ 缺失 `data/debug/slm_transfer/20261107_focus_scan/focus.json`

### report/shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md

- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261204T131654Z`
- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261204T134224Z`
- ❌ 缺失 `data/debug/panel_double_read_gate_20261204/20261204T135023Z_after_powercycle`
- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261205T014849Z`
- ✅ 存在 `data/debug/panel_double_read_gate_20261204/20261205T014849Z/panel_gate.json`
- ✅ 存在 `data/debug/panel_raw_after_restart_20261204T142000Z`
- ✅ 存在 `data/debug/panel_raw_after_restart_20261204T142000Z/20261204T142001Z/panel_state_dump.json`
- ✅ 存在 `data/debug/panel_raw_after_wakeup_20261204T145139Z`
- ✅ 存在 `data/debug/panel_raw_after_wakeup_20261204T145139Z/20261204T145914Z`
- ✅ 存在 `data/debug/panel_raw_after_wakeup_20261204T145139Z/20261204T145914Z/panel_state_dump.json`
- ✅ 存在 `data/debug/slm_wakeup_20261204`
- ✅ 存在 `data/debug/slm_wakeup_20261204/restore_memory_mode_20261204T145139Z.json`

### report/shape_trials/phase_gate_ablation_20261217/README.md

- ✅ 存在 `data/debug/amplitude_gate_recalib_20261208/evidence.json`
- ✅ 存在 `data/debug/phase_gate_ablation_20261217`
- ✅ 存在 `data/debug/phase_gate_ablation_20261217/evidence.json`
- ❌ 缺失 `data/debug/slm_transfer/20261124_200949/fit/frozen_parameters.json`

### report/shape_trials/phase_scope_20261107/phase_scope_20261107.md

- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107/REPORT.md`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107/results.json`
- ❌ 缺失 `data/debug/slm_transfer/phase_scope_20261107/run.log`

### report/shape_trials/physical_fidelity_audit_20261214/README.md

- ❌ 缺失 `data/capture/hwverify_s2a_run_20261210T095540/{beam_state.json`
- ✅ 存在 `data/debug/physical_fidelity_20261214/audit.json`
- ✅ 存在 `data/debug/physical_fidelity_20261214/pytest_scoped.xml`
- ❌ 缺失 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes/{manifest.json`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/capture_manifest.json`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212/{capture_manifest`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw_shortloop_20261203/bench_geometry.json`

### report/shape_trials/physical_forward_defocus_plan_20261022.md

- ❌ 缺失 `data/debug/physical_forward_defocus/<YYYYMMDD_HHMMSS`

### report/shape_trials/physical_refine/artifacts/calibrate_sequential_summary.json

- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102/calibration.json`
- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102/calibration.npz`

### report/shape_trials/physical_refine/artifacts/next_hardware_preflight.json

- ❌ 缺失 `data/debug/sim2f_fov/plan.json`
- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102`

### report/shape_trials/physical_refine/artifacts/offline_diagnostics_20261103.json

- ❌ 缺失 `data/debug/sim2f_fov_hw_20261103`
- ❌ 缺失 `data/debug/sim2f_fov_hw_refine_ring_20261103_091657`

### report/shape_trials/physical_refine/artifacts/physical_residual_calib_20261102.json

- ❌ 缺失 `data/debug/sim2f_fov_calib`
- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102`
- ❌ 缺失 `data/debug/sim2f_physical_residual/calib_20261102`

### report/shape_trials/physical_refine/artifacts/production_analysis_aligned3_summary.json

- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102`

### report/shape_trials/physical_refine/artifacts/production_analysis_old_summary.json

- ❌ 缺失 `data/debug/sim2f_fov_calib/calibration`

### report/shape_trials/physical_refine/artifacts/production_analysis_seq_summary.json

- ❌ 缺失 `data/debug/sim2f_fov_calib_seq_20261102`

### report/shape_trials/physical_refine/artifacts/refine_gains_20261103.json

- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_eff_1103_210858`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_effalign_1103_211304`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_gsringcentre_1103`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_raw16_1103_211433`

### report/shape_trials/physical_refine/artifacts/zero_order_diagnosis_20261103.json

- ❌ 缺失 `data/debug/sim2f_fov_hw_20261103_210641`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_raw16_1103_211433`
- ❌ 缺失 `data/debug/sim2f_zero_order_diag_20261103_215142`

### report/shape_trials/physical_refine/device_session_reuse_20261124.md

- ❌ 缺失 `data/debug/slm_transfer/ab_session_20261124/journal.json`
- ❌ 缺失 `data/debug/slm_transfer/session`

### report/shape_trials/physical_refine/fit_compare_m3_20261118.md

- ✅ 存在 `data/debug`

### report/shape_trials/physical_refine/physical_refine_plan_20261102.md

- ❌ 缺失 `data/debug/sim2f_fov`
- ❌ 缺失 `data/debug/sim2f_fov_calib`
- ❌ 缺失 `data/debug/sim2f_fov_calib/calibration_transfer`
- ❌ 缺失 `data/debug/sim2f_fov_refine_<target`

### report/shape_trials/physical_refine/physical_refine_results_20261103.md

- ❌ 缺失 `data/debug/sim2f_fov_hw_20261103`
- ❌ 缺失 `data/debug/sim2f_fov_hw_20261103_210641`
- ❌ 缺失 `data/debug/sim2f_fov_hw_refine_ring_20261103_091657`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_gsringcentre_1103`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_{raw16`
- ❌ 缺失 `data/debug/sim2f_zero_order_diag_20261103_215142`

### report/shape_trials/pinn_onsite_adapter_20261220/README.md

- ✅ 存在 `data/debug/pinn_upstream_repro_20261216`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/probe_plate`

### report/shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/pinn_onsite_adapter_20261220/comparison_plan.json`
- ✅ 存在 `data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate`
- ✅ 存在 `data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate/offline_result.json`
- ✅ 存在 `data/debug/pinn_single_model_onsite_entry_20261222/dry_run`
- ✅ 存在 `data/debug/pinn_single_model_onsite_entry_20261222/dry_run/dry_run_manifest.json`
- ✅ 存在 `data/debug/pinn_single_model_onsite_entry_20261222/simulate`
- ✅ 存在 `data/debug/pinn_single_model_onsite_entry_20261222/simulate/simulate_manifest.json`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/comparison_plan_v4.json`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/analysis_v4.json`
- ✅ 存在 `data/debug/target_phase_offline_audit_20261222/preflight.json`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/camera_xy.npy`

### report/shape_trials/pinn_sim2f_pupil_gate_offline_20261220/README.md

- ✅ 存在 `data/debug/pinn_sim2f_pupil_gate_offline_20261220/offline_result.json`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/{cross`

### report/shape_trials/pinn_upstream_repro_20261216/README.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry/pupil_knife_v3_device_result.json`
- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/pinn_shaper_preflight_20261216.json`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/REPORT_v4.md`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/figures/farfield_v4_comparison.gif`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/net_tto_replay/gifs/net_tto_cross_iterations_small.gif`
- ❌ 缺失 `data/debug/target_phase_net_machine_20261214/comparison_v4/net_tto_replay/gifs/net_tto_star_iterations_small.gif`

### report/shape_trials/pupil_b_calibration_20261203/in_experiment_20261203.md

- ✅ 存在 `data/model_in_loop_hw_pupil_20261202`

### report/shape_trials/pupil_b_calibration_20261203/planning_20261203.md

- ✅ 存在 `data/model_in_loop_hw_pupil_20261202`

### report/shape_trials/pupil_b_calibration_20261203/post_experiment_20261203.md

- ✅ 存在 `data/model_in_loop_hw_pupil_20261202`

### report/shape_trials/pupil_b_shortloop_20261203/analysis.json

- ✅ 存在 `data/model_in_loop_hw/hw_before_20261203_201728.npy`
- ✅ 存在 `data/model_in_loop_hw/hw_phase_20261203_201728.npy`
- ✅ 存在 `data/model_in_loop_hw/hw_shaped_20261203_201728.npy`

### report/shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md

- ✅ 存在 `data/debug/attrib_ee_mismatch_20261204/attribution.json`
- ✅ 存在 `data/model_in_loop_hw`

### report/shape_trials/pupil_b_shortloop_20261203/ee_mismatch_attribution_20261209.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/attrib_ee_mismatch_20261204/attribution.json`
- ✅ 存在 `data/model_in_loop_hw`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw/hw_phase_20261203_201728.npy`
- ✅ 存在 `data/model_in_loop_hw/hw_phase_20261203_230621.npy`
- ❌ 缺失 `data/model_in_loop_hw/{s`

### report/shape_trials/pupil_b_shortloop_20261203/evidence_20261203.md

- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`

### report/shape_trials/pupil_b_shortloop_20261203/retest_20261203.md

- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ❌ 缺失 `data/model_in_loop_hw/hw_{before`
- ✅ 存在 `data/model_in_loop_hw/shape_retest_20261203.log`

### report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.md

- ✅ 存在 `data/model_in_loop_hw`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw/frames/shape`

### report/shape_trials/pupil_extent_20261202/pupil_extent_20261202.md

- ❌ 缺失 `data/debug/optical_path_probe/pupil_b_20261203b/optical_path_record.json`
- ✅ 存在 `data/debug/pupil_size_20261202`
- ✅ 存在 `data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202/bench_geometry.json`
- ✅ 存在 `data/model_in_loop_hw_pupil_20261202/sweep_records.npz`

### report/shape_trials/pupil_geom_rotation_20261216/README.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261211`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261216`

### report/shape_trials/pupil_knife_r1_diagnosis_20261215/README.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215/knife_r1_diagnosis.json`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`

### report/shape_trials/pupil_knife_v3_capture_20261216/README.md

- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261216`
- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261216.log`
- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261216/panel_gate.json`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216/config.json`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216/device_release.json`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216/pupil_knife_v3_device_ready_run.log`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_exit.txt`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_stdout.log`

### report/shape_trials/pupil_knife_v3_capture_20261216_retry/README.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`

### report/shape_trials/pupil_knife_v3_design_20261215/README.md

- ❌ 缺失 `data/analysis/pupil_knife_v3_sim`
- ❌ 缺失 `data/analysis/pupil_knife_v3_sim_fast`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`

### report/shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/knife_v3_device_ready_dryrun_retry_20261216.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/knife_v3_verify_retry_20261216.md`

### report/shape_trials/pupil_knife_v4_replan_abort_20261218/README.md

- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z`

### report/shape_trials/pupil_knife_v4_resume_gap_20261219/README.md

- ✅ 存在 `data/debug/optical_path_probe/pupil_knife_v4_resume_20261219/20261219_072950Z/optical_path_record.json`
- ✅ 存在 `data/debug/pupil_knife_v4_equivcheck_20261219T060856Z`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v8/probe_exposure_plan.json`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/attribution_diagnostic.json`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/merged_diagnostic_v2_replay.json`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_analysis.json`
- ✅ 存在 `data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_profiles.json`

### report/shape_trials/pupil_pair_20261221/README.md

- ✅ 存在 `data/debug/pupil_pair_20261221T101340Z/issue270_pupil_pair_20261221.log`
- ✅ 存在 `data/debug/pupil_pair_20261221T101340Z/record.json`

### report/shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md

- ✅ 存在 `data/capture/multishape_20261210`
- ✅ 存在 `data/debug/r1_sampling_convergence/20261218`
- ❌ 缺失 `data/debug/r1_sampling_convergence/20261218/figures/zero_fill_fft`
- ✅ 存在 `data/debug/r1_sampling_convergence/20261218/figures/zero_fill_fft1024.png`
- ✅ 存在 `data/debug/r1_sampling_convergence/20261218/measurements.json`

### report/shape_trials/r2_r3_contract_20261218/r2_r3_contract_20261218.md

- ✅ 存在 `data/calib/dark/FJB24112232.npz`
- ✅ 存在 `data/calib/lut`
- ✅ 存在 `data/capture/pupil_gate_20261211/dark_baselines`
- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/r2_r3_r6_offline/20261218`
- ✅ 存在 `data/debug/r2_r3_r6_offline/20261218/axis_swap_investigation.json`
- ✅ 存在 `data/debug/r2_r3_r6_offline/20261218/candidate_observation_equation.json`
- ❌ 缺失 `data/debug/slm_transfer/20261211_205924`

### report/shape_trials/r5_psf_criteria_design_20261218/r5_psf_criteria_design_20261218.md

- ✅ 存在 `data/debug/r5_psf_design_20261218`
- ✅ 存在 `data/debug/r5_psf_design_20261218/r5_psf_criteria_design.json`

### report/shape_trials/readds_investigation_20261215/README.md

- ✅ 存在 `data/capture/hwverify_s1b_rerun_20261214/d0_devices.json`
- ❌ 缺失 `data/capture/hwverify_s2a_run_ext_20261210T130130.plog.txt:85`
- ✅ 存在 `data/capture/panel_gate_readonly_recheck_20261215`
- ❌ 缺失 `data/capture/slm_readonly_recheck_20261215`
- ✅ 存在 `data/capture/slm_readonly_status_20261215/20261215T022221Z`
- ✅ 存在 `data/capture/slm_readonly_status_20261215_disp2/20261215T023055Z`

### report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.json

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.md

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/run8_e1e2e3_20261207/binned_decimate/amplitude_abba_analysis.json

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/run8_e1e2e3_20261207/binned_decimate/amplitude_abba_analysis.md

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.json

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.md

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.json

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md

- ✅ 存在 `data/capture/run8_e1e2e3_20261207T130948Z`

### report/shape_trials/s1b_20261209/s1b_report_20261209.md

- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d0_devices.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d1/d1_figure.png`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d1/d1_summary.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d2/d2_summary.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/d3/d3_summary.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/s1b_run.json`
- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/s1b_run.log`

### report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127.json

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_05_postfix`

### report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127_tables.md

- ❌ 缺失 `data/debug/slm_transfer/<s1e_postfix_run`

### report/shape_trials/s1e_postfix_20261126/s1e_postfix_offline_prep_20261126.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_03_postfix`

### report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126.json

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02`

### report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02`

### report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126_tables.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02`

### report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_d5_20261126.json

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_01`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02`

### report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126.json

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_01`

### report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_01`

### report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/README.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01`
- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01/INVALID_no_light.md`

### report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/s1f_jitter_attribution_judgment.json

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01`

### report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/s1f_jitter_attribution_judgment_tables.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01`

### report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_judgment.json

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_02`

### report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_judgment_tables.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_02`

### report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_prep_20261127.md

- ✅ 存在 `data/experiments/attribution_20261123/s1/s1f_jitter_attribution_20261127/run_01`

### report/shape_trials/shape_transition/shape_transition_timing_20261107.md

- ❌ 缺失 `data/debug/slm_transfer/<dir`

### report/shape_trials/shaping_conclusion_20261225/README.md

- ❌ 缺失 `data/debug/gs_dl_routes_20261225/evaluate.py`
- ✅ 存在 `data/debug/gs_dl_routes_20261225/gen_dataset.py`
- ✅ 存在 `data/debug/gs_dl_routes_20261225/train_dl.py`
- ❌ 缺失 `data/debug/target_phase_offzero_20261211/、data/debug/target_phase_net_20261214/、data/debug/target_phase_next_capture_20261215/zero_order_pair_device/、data/debug/dynamic_closed_loop_20261223/、data/debug/offaxis_size_20261224/、data/debug/gs_dl_routes_20261225/、data/debug/pupil_anchor_recalib_20261223`

### report/shape_trials/shaping_issues_review/shaping_issues_review_20261103.md

- ❌ 缺失 `data/debug/slm_zernike_`
- ❌ 缺失 `data/fouriergsnet_sim/native_w4b`

### report/shape_trials/shared_lut_crosstalk_20261107/shared_lut_crosstalk_20261107.md

- ❌ 缺失 `data/debug/slm_transfer/20261107_focus_scan/focus.json`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp02_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp05_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue234_single_mode_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue235_parity_20261107/parity_registration_scan.json`

### report/shape_trials/sim_pretrain_transfer/sim_pretrain_transfer_20261024.md

- ❌ 缺失 `data/debug/calibrate_transfer_blur/shapes_20261023_1956/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/pretrain`
- ❌ 缺失 `data/debug/transfer_repro_no_gs/block0`
- ❌ 缺失 `data/debug/transfer_repro_no_gs/block1`
- ❌ 缺失 `data/debug/transfer_repro_no_gs/block{0`
- ❌ 缺失 `data/debug/validate_transfer_shapes/anchored_20261023_2002`
- ❌ 缺失 `data/debug/validate_transfer_shapes/paired_20261023_1942/manifest.json`

### report/shape_trials/sim_vs_hw/artifacts/run_config_20261023_015046.json

- ❌ 缺失 `data/calib.npz`
- ❌ 缺失 `data/debug/differentiable_opt/rep_1_20261023_095038`

### report/shape_trials/sim_vs_hw/artifacts/run_config_20261023_015046b.json

- ❌ 缺失 `data/calib.npz`
- ❌ 缺失 `data/debug/differentiable_opt/rep_0_20261023_095038`

### report/shape_trials/sim_vs_hw/artifacts/run_config_20261023_020125.json

- ❌ 缺失 `data/calib.npz`
- ❌ 缺失 `data/debug/differentiable_opt/rep_2_20261023_095038`

### report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261022.md

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/sim_vs_hw_20261022`

### report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261023.md

- ❌ 缺失 `data/debug/hw_zernike_sweep_20261022/zernike_order_nmax4/best_phase_nmax4.npy`
- ❌ 缺失 `data/debug/sim_vs_hw_20261023_v2`

### report/shape_trials/sim_vs_hw/compare_v1_v2_20261023.md

- ❌ 缺失 `data/debug/sim_vs_hw_20261023_v2`

### report/shape_trials/sim_vs_hw/sim_vs_hw_20261022.md

- ❌ 缺失 `data/debug/sim_vs_hw_20261022`

### report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md

- ❌ 缺失 `data/debug/sim_vs_hw_20261023_v2`

### report/shape_trials/single_mode_abba_20261130/abba_analysis.json

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`

### report/shape_trials/single_mode_abba_20261130/abba_registered_analysis.json

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`

### report/shape_trials/single_mode_abba_20261130/abba_sampling_design.json

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`

### report/shape_trials/single_mode_abba_20261130/abba_summary.json

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`

### report/shape_trials/single_mode_abba_20261130/single_mode_abba_20261130.md

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_20261130`

### report/shape_trials/single_mode_response_ratio_20261130/response_ratio.json

- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp02_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp05_screen_20261107`
- ❌ 缺失 `data/debug/slm_transfer/issue234_single_mode_screen_20261107`

### report/shape_trials/slides_ppt_20261023.json

- ✅ 存在 `data/debug/differentiable_opt`

### report/shape_trials/speed_decouple_capture_20261120.md

- ❌ 缺失 `data/debug/slm_transfer/dyn_phase_matrix_20261120`
- ❌ 缺失 `data/debug/slm_transfer/dyn_phase_matrix_20261120/manifest.json`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120_INVALID_firstrun`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_capture_20261120_v2`
- ❌ 缺失 `data/debug/slm_transfer/speed_decouple_plan_20261120.json`

### report/shape_trials/square1200/artifacts/20261026/results.json

- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/mono12_continue`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/mono12_cv`
- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/transport_cv_r2`

### report/shape_trials/square1200/square1200_20261026.md

- ❌ 缺失 `data/debug/slm_transfer/square1200_new_session`

### report/shape_trials/square1200_exploration/artifacts/20261026/evidence.json

- ❌ 缺失 `data/debug/slm_transfer/square1200_20261026_1350/mono12_dense`

### report/shape_trials/square1200_exploration/exploration_20261026.md

- ❌ 缺失 `data/debug/slm_transfer/square1200_explore_20261026_1435`

### report/shape_trials/star_farfield/star_farfield_20261107.md

- ❌ 缺失 `data/debug/slm_transfer/20261107_135252`

### report/shape_trials/stepC_closed_loop_acceptance_20261203.md

- ✅ 存在 `data/debug/grid1920_recalibration_20261203`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/session_20261203_132059`

### report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md

- ✅ 存在 `data/debug/target_phase_bench_capture_20261209`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/camera_xy.npy`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/phases`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z`
- ❌ 缺失 `data/debug/target_phase_bench_capture_20261209/run_<UTC`

### report/shape_trials/target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md

- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ`

### report/shape_trials/target_phase_direction_20261210/artifacts/recompute.json

- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ`

### report/shape_trials/target_phase_direction_20261210/target_phase_direction_20261210.md

- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ`

### report/shape_trials/target_phase_direction_v2_20261210/artifacts/summary.json

- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R135`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R262`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R487`

### report/shape_trials/target_phase_direction_v2_20261210/target_phase_direction_v2_20261210.md

- ✅ 存在 `data/debug/target_phase_bench_capture_20261210/multi_20261210`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R135`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R262`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_multi/R487`

### report/shape_trials/target_phase_existing_analysis_20261215/README.md

- ✅ 存在 `data/debug/target_phase_existing_analysis_20261215/halfplane_curve.png`
- ✅ 存在 `data/debug/target_phase_existing_analysis_20261215/v4_zeroorder.png`

### report/shape_trials/target_phase_inversion_20261210/target_phase_inversion_20261210.md

- ✅ 存在 `data/capture/hwverify_s2a_run_20261210T095540`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench`

### report/shape_trials/target_phase_matrix_20261120.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/slm_transfer/dyn_phase_matrix_20261120`
- ❌ 缺失 `data/debug/slm_transfer/p3_fit_20261120/frozen_parameters.json`

### report/shape_trials/target_phase_net_20261214/README.md

- ✅ 存在 `data/debug/target_phase_net_20261214/r3`
- ✅ 存在 `data/debug/target_phase_net_20261214/r3/generator.pt`
- ✅ 存在 `data/debug/target_phase_net_20261214/r3_eval_tto450`

### report/shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md

- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222`
- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222/diag_phys_sign.py`
- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222/next_round_config.json`
- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222/next_round_dryrun_final.txt`
- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222/next_round_simulate_final.txt`
- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222/pytest_final.txt`
- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222/replay_frozen_metrics.json`
- ✅ 存在 `data/debug/citl_nuisance_calibration_20261222/replay_frozen_metrics.py`

### report/shape_trials/target_phase_offzero_20261211/commands.md

- ✅ 存在 `data/debug/target_phase_offzero_20261211/dry_run`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/dry_run_verified`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/reproduction_phases`

### report/shape_trials/target_phase_offzero_20261211/evidence/capture_manifest.json

- ✅ 存在 `data/debug/target_phase_offzero_20261211/live`

### report/shape_trials/target_phase_offzero_20261211/README.md

- ✅ 存在 `data/debug/target_phase_offzero_20261211`

### report/shape_trials/target_phase_origin_inversion_20261211/README.md

- ✅ 存在 `data/debug/target_phase_inversion_origin_20261211/summary.json`

### report/shape_trials/target_phase_predicted_figures_20261211/README.md

- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf/R487`
- ✅ 存在 `data/debug/target_phase_inversion_bench_capture_20261211_dryrun`

### report/shape_trials/target_phase_robustness_scan_20261211/README.md

- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf_steps120`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210/phases_bench_psf_steps400`
- ✅ 存在 `data/debug/target_phase_inversion_bench_capture_20261211_dryrun`

### report/shape_trials/target_phase_single_preflight_20261222/target_phase_single_preflight_20261222.md

- ✅ 存在 `data/capture/halfplane_boundary_20261215_y/summary.json`
- ✅ 存在 `data/debug/offline_sota_bench_20261210/results.json`
- ✅ 存在 `data/debug/target_phase_offline_audit_20261222`
- ✅ 存在 `data/debug/target_phase_offline_audit_20261222/offline_verify.json`
- ✅ 存在 `data/debug/target_phase_offline_audit_20261222/preflight.json`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/capture_manifest.json`

### report/shape_trials/target_phase_tool_20261211/commands.md

- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/flat/exposure_flat.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live/plan/cross_transfer_frame.npy`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/capture`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/capture/device_release.json`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/capture_retry`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/exposure_probe_live`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/exposure_review`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/exposure_review/review_exposure.py`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212/extrapolated_verdict.json`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_converged_retry`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_live`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/pair_capture_retry`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases`
- ❌ 缺失 `data/debug/target_phase_tool_20261211/plate_audit.json`

### report/shape_trials/target_phase_tool_20261211/README.md

- ❌ 缺失 `data/debug/slm_transfer/20261211_205924`
- ✅ 存在 `data/debug/target_phase_offzero_20261211/live`
- ✅ 存在 `data/debug/target_phase_tool_20261211`

### report/shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md

- ✅ 存在 `data/debug/model_refit_20261127`
- ✅ 存在 `data/debug/model_refit_20261127/anchor_normalization_audit_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/b_validation_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/fit_full_1`
- ✅ 存在 `data/debug/model_refit_20261127/short_chain_1`
- ✅ 存在 `data/debug/model_refit_20261127/short_chain_1/model_refit_capture_record.json`
- ✅ 存在 `data/debug/model_refit_20261127/short_chain_1_fit`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_exposure_diag_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_20261127_displayed.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_compat_check.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_judgement_retry_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_recapture_1`
- ✅ 存在 `data/debug/model_refit_20261127/zero_phase_recapture_retry_1`
- ✅ 存在 `data/debug/optical_path_probe/model_refit_gate_20261127/20261127_090658Z`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model640/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/{capture`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix/r1_hist/phase`

### report/shape_trials/time_to_target_20261127/recapture_checklist_originfix_20261127.md

- ❌ 缺失 `data/debug/slm_transfer/shape_transition_20261107_randseed`
- ✅ 存在 `data/debug/time_to_target_20261127`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix/r1_hist`

### report/shape_trials/time_to_target_20261127/time_to_target_report_20261127.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/model_refit_20261127/b_validation_20261127.json`
- ✅ 存在 `data/debug/model_refit_20261127/fit_full_1`
- ✅ 存在 `data/debug/model_refit_20261127/fit_full_2`
- ✅ 存在 `data/debug/model_refit_20261127/short_chain_1`
- ✅ 存在 `data/debug/optical_path_probe/model_refit_gate_20261127/20261127_090658Z`
- ✅ 存在 `data/debug/optical_path_probe/originfix_gate_20261127/20261127_074958Z`
- ✅ 存在 `data/debug/time_to_target_20261127`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix`
- ✅ 存在 `data/debug/time_to_target_20261127_originfix/r1_hist`

### report/shape_trials/time_to_target_20261127/timing_summary.json

- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model640/frozen_parameters.json`
- ❌ 缺失 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model_wide640/frozen_parameters.json`

### report/shape_trials/transfer_candidates_timing_20261117/transfer_candidates_timing_20261117.md

- ❌ 缺失 `data/debug/transfer_candidates_gpu_bench_20261117/results.json`

### report/shape_trials/transfer_online_params/artifacts/transfer_online_params_summary.json

- ❌ 缺失 `data/debug/slm_transfer/20261105_173655`
- ❌ 缺失 `data/debug/slm_transfer/debug_weights_real_force_20261121/fit/debug_weights/weights_history.jsonl`

### report/shape_trials/transfer_online_params/transfer_online_params_20261121.md

- ❌ 缺失 `data/debug/slm_transfer/20261105_173655`
- ❌ 缺失 `data/debug/slm_transfer/20261105_173655/rounds.json`
- ❌ 缺失 `data/debug/slm_transfer/debug_weights_real_force_20261121/fit/debug_weights/weights_history.jsonl`

### report/shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.md

- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/evidence.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/fig_candidate_matrix.png`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/phase_b_candidates_20261209/phase_b_decisions.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203/derived/refit_forward_20261207/dataset`

### report/shape_trials/transfer_speedup_analysis_20261202/transfer_speedup_analysis_20261202.md

- ❌ 缺失 `data/debug/slm_transfer/20261117_202916/journal.json`

### report/shape_trials/transfer_square1200/transfer_square1200_20261027.md

- ❌ 缺失 `data/debug/slm_transfer/transfer_square1200_20261027_r2`

### report/shape_trials/transfer_twin_snapshot_demo_20261127/report.md

- ❌ 缺失 `data/debug/slm_transfer`
- ❌ 缺失 `data/snapshots`
- ❌ 缺失 `data/twin_snapshot_demo/run`

### report/shape_trials/transfer_uncertainty/artifacts/analysis_execution_20261104.json

- ❌ 缺失 `data/debug/slm_transfer/20261104_192122/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104`

### report/shape_trials/transfer_uncertainty/artifacts/experiment_20261104.json

- ❌ 缺失 `data/debug/slm_transfer/20261104_192122/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104`

### report/shape_trials/transfer_uncertainty/artifacts/summary_20261104.json

- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/active/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/baseline/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/historical/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/ideal/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/ideal_fit/fit/frozen_parameters.json`
- ❌ 缺失 `data/debug/transfer_uncertainty_20261104/random/fit/frozen_parameters.json`

### report/shape_trials/tri_plane_20261027/tri_plane_20261027.md

- ❌ 缺失 `data/debug/slm_transfer/transfer_plane_20261027`
- ❌ 缺失 `data/debug/slm_transfer/transfer_tri_star_20261027`

### report/shape_trials/weekly_shaping_20261211/figures_manifest.json

- ✅ 存在 `data/capture/multishape_20261210`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ`

### report/shape_trials/weekly_shaping_summary_20261214_20261218.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261216`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/debug/jepa`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T050059Z`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T062558Z`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_pair_device`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/panel_atomic`

### report/shape_trials/window3_clip_review_20261214/analysis.json

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knee`

### report/shape_trials/window3_clip_review_20261214/precheck_ratio_ruling_20261214.md

- ✅ 存在 `data/capture/hwverify_s1b_20261209T043438Z/s1b_run.json`
- ❌ 缺失 `data/capture/hwverify_s1b_20261209T043438Z、halfplane_boundary_20261214、hwverify_s1b_rerun_20261214`

### report/shape_trials/window3_clip_review_20261214/window3_clip_review_20261214.md

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knee`
- ❌ 缺失 `data/capture/pupil_geom_rotation_20261214_c/（C`

### report/shape_trials/wirtinger_complexops_20261225/README.md

- ✅ 存在 `data/debug/wirtinger_pytorchcomplexops_20261225`
- ✅ 存在 `data/debug/wirtinger_pytorchcomplexops_20261225/results_bench.json`

### report/shape_trials/xy_profile_manifest.json

- ❌ 缺失 `data/debug/slm_gs_refine/20261014_100441/replay/00_flat.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_100441/replay/02_best.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_143035/replay/00_flat.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261014_143035/replay/02_best.npy`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205654/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205654/slm_gs_refine_20261015_205654.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205848/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_205848/slm_gs_refine_20261015_205848.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210048/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210048/slm_gs_refine_20261015_210048.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210155/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_210155/slm_gs_refine_20261015_210155.pkl`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_211345/best_far_field.png`
- ❌ 缺失 `data/debug/slm_gs_refine/20261015_211345/slm_gs_refine_20261015_211345.pkl`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650/best_far_field.png`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_114650/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_145819/best_far_field.png`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_145819/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341/best_far_field.png`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261013_152341/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105041/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105205/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105339/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105438/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_105535/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_110203/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_110305/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_170820/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171043/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171219/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171301/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261014_171340/probes/round_01_shaped_00.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_100334/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103208/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103259/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103347/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_110323/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_111359/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_111941/preflight/flat.npz`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261014_1115_zero_vs_refit/05_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1044_uniformity_weights/05_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1051_refit_steps/05_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/01_A.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/02_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/04_B.npy`
- ❌ 缺失 `data/debug/slm_model_in_loop_replay/20261016_1053_refit_steps_reverse/05_A.npy`

### report/shape_trials/yan2026_gradient_descent_20261222/README.md

- ✅ 存在 `data/debug/yan2026_gradient_descent_20261222`
- ✅ 存在 `data/debug/yan2026_gradient_descent_20261222/bench_gate_config.json`
- ✅ 存在 `data/debug/yan2026_gradient_descent_20261222/dry_run_20261222`

### report/shape_trials/yan2026_phase_retrieval_20261217/README.md

- ✅ 存在 `data/debug/yan2026_phase_retrieval`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/_recon`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z_derived13`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/datasets/PhaseGAN_data`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/evidence_index.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/panel_atomic`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/panel_atomic/summary_20261218.json`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/repro/migration`
- ❌ 缺失 `data/debug/yan2026_phase_retrieval/repro/phasegan/<算法`
- ✅ 存在 `data/debug/yan2026_phase_retrieval/upstream/FourierGSNet`

### report/shape_trials/zero_order_pair_capture_20261216/README.md

- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_pair_device`
- ✅ 存在 `data/debug/target_phase_next_capture_20261215/zero_order_pair_device/device_release.json`

### report/sim2f_bench/alignment_20261027/report.md

- ✅ 存在 `data/debug/model_in_loop_hw_collect`

### report/sim2f_bench/issue272_effect_20261222/README.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221/experiments.py`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221/experiments_missing.py`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221/plan.md`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221/snapshot_cli.py`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221/stage5/results_stage5.json`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221/stage5/run_stage5.py`
- ✅ 存在 `data/debug/sim2f_issue272_effect_20261221/stage_ablations/run_ablations.py`

### report/sim2f_bench/issue272_onsite_20261222/README.md

- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/analysis_v2.json`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/capture_20261222T0836Z`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/capture_20261222T0836Z/analysis.json`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/capture_20261222T0836Z/manifest.json`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/capture_20261222T141240Z/manifest.json`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/inventory/pnp.json`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/plan.md`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222/preflight_final_993/preflight.json`

### report/sim2f_bench/optical_scale_20261027/artifacts/metrics.json

- ✅ 存在 `data/debug/model_in_loop_hw_collect`
- ❌ 缺失 `data/debug/model_in_loop_hw_collect/20261025`

### report/sim2f_bench/optical_scale_20261027/report.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/model_in_loop_hw_collect/20261025`

### report/sim2f_bench/physical_forward_20261222/README.md

- ✅ 存在 `data/debug/forward_model_20261222/dataset/dataset.npz`
- ❌ 缺失 `data/debug/forward_model_20261222/eval/{holdout`
- ✅ 存在 `data/debug/forward_model_20261222/gradients/gradient.json`
- ✅ 存在 `data/debug/forward_model_20261222/models`
- ✅ 存在 `data/debug/forward_model_20261222/plan.md`
- ✅ 存在 `data/debug/model_in_loop_hw_sweep/20261019_105952`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222`

### report/sim2f_bench/pinn_residual_forward_20261223/README.md

- ✅ 存在 `data/debug/forward_model_20261222/dataset/samples.npz`
- ✅ 存在 `data/debug/forward_model_pinn_20261223`
- ✅ 存在 `data/debug/forward_model_pinn_20261223/plan.md`
- ✅ 存在 `data/debug/model_in_loop_hw_sweep/20261019_105952`
- ✅ 存在 `data/debug/sim2f_issue272_onsite_20261222`

### report/sim2f_bench/twin_vs_hw_corpus/20261027/artifacts/metrics.json

- ✅ 存在 `data/debug/model_in_loop_hw_collect`
- ❌ 缺失 `data/debug/model_in_loop_hw_collect/20261025`

### report/sim2f_bench/twin_vs_hw_corpus/20261027/artifacts/per_record.json

- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123031/model_in_loop_hw_collect_20261025_123031.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123037/model_in_loop_hw_collect_20261025_123037.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123042/model_in_loop_hw_collect_20261025_123042.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123048/model_in_loop_hw_collect_20261025_123048.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123116/model_in_loop_hw_collect_20261025_123116.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123151/model_in_loop_hw_collect_20261025_123151.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123157/model_in_loop_hw_collect_20261025_123157.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123202/model_in_loop_hw_collect_20261025_123202.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123208/model_in_loop_hw_collect_20261025_123208.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123738/model_in_loop_hw_collect_20261025_123738.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123745/model_in_loop_hw_collect_20261025_123745.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123750/model_in_loop_hw_collect_20261025_123750.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123756/model_in_loop_hw_collect_20261025_123756.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123826/model_in_loop_hw_collect_20261025_123826.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123902/model_in_loop_hw_collect_20261025_123902.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123908/model_in_loop_hw_collect_20261025_123908.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123913/model_in_loop_hw_collect_20261025_123913.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123919/model_in_loop_hw_collect_20261025_123919.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150515/model_in_loop_hw_collect_20261025_150515.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150519/model_in_loop_hw_collect_20261025_150519.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150523/model_in_loop_hw_collect_20261025_150523.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150528/model_in_loop_hw_collect_20261025_150528.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150550/model_in_loop_hw_collect_20261025_150550.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150621/model_in_loop_hw_collect_20261025_150621.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150626/model_in_loop_hw_collect_20261025_150626.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150630/model_in_loop_hw_collect_20261025_150630.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_150635/model_in_loop_hw_collect_20261025_150635.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151210/model_in_loop_hw_collect_20261025_151210.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151214/model_in_loop_hw_collect_20261025_151214.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151218/model_in_loop_hw_collect_20261025_151218.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151223/model_in_loop_hw_collect_20261025_151223.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151245/model_in_loop_hw_collect_20261025_151245.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151316/model_in_loop_hw_collect_20261025_151316.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151321/model_in_loop_hw_collect_20261025_151321.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151325/model_in_loop_hw_collect_20261025_151325.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_151329/model_in_loop_hw_collect_20261025_151329.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171033/model_in_loop_hw_collect_20261025_171033.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171036/model_in_loop_hw_collect_20261025_171036.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171040/model_in_loop_hw_collect_20261025_171040.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171044/model_in_loop_hw_collect_20261025_171044.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171106/model_in_loop_hw_collect_20261025_171106.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171135/model_in_loop_hw_collect_20261025_171135.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171139/model_in_loop_hw_collect_20261025_171139.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171143/model_in_loop_hw_collect_20261025_171143.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_171148/model_in_loop_hw_collect_20261025_171148.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172907/model_in_loop_hw_collect_20261025_172907.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172911/model_in_loop_hw_collect_20261025_172911.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172915/model_in_loop_hw_collect_20261025_172915.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172920/model_in_loop_hw_collect_20261025_172920.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_172942/model_in_loop_hw_collect_20261025_172942.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173012/model_in_loop_hw_collect_20261025_173012.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173017/model_in_loop_hw_collect_20261025_173017.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173021/model_in_loop_hw_collect_20261025_173021.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_173026/model_in_loop_hw_collect_20261025_173026.pkl`

### report/sim2f_bench/twin_vs_hw_corpus/20261027/report.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/model_in_loop_hw_collect/20261025`

### report/simulation/bench_twin/bench_twin_fidelity_20261021.md

- ❌ 缺失 `data/debug/slm_model_in_loop/20261019_103208`

### report/simulation/sim_credibility/artifacts/direction_corpus_20261030.json

- ✅ 存在 `data/debug/model_in_loop_hw_collect`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123031/model_in_loop_hw_collect_20261025_123031.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123151/model_in_loop_hw_collect_20261025_123151.pkl`
- ✅ 存在 `data/debug/model_in_loop_hw_collect/20261025_123208/model_in_loop_hw_collect_20261025_123208.pkl`

### report/simulation/sim_credibility/sim_credibility_20261030.md

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/model_in_loop_hw_collect`

### report/slm/bench/bench_calibration_20261001.md

- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/bench_stability_20261001_164458/bench_stability_`
- ❌ 缺失 `data/debug/sim_calib_abba_20261001_163743/sim_calib_abba_`
- ❌ 缺失 `data/sim_calib/freeform_transfer_hw.npz`

### report/slm/bench_probe/report.md

- ❌ 缺失 `data/debug/model_in_loop_hw_sweep_20260930_171003/20260930_171003/model_in_loop_hw_sweep_20260930_171003_20260930_171003.json`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`
- ❌ 缺失 `data/model_in_loop_hw/sweep_records.npz`

### report/slm/daily/daily_2026-09-15.md

- ✅ 存在 `data/calibration`
- ✅ 存在 `data/calibration/WFS_M01219666_MLA150M-5C_3_20260915_232849.ref`
- ✅ 存在 `data/calibration/defocus_radius_diagnostic.json`
- ✅ 存在 `data/calibration/defocus_shift_calib_v3.json`
- ❌ 缺失 `data/slm_configs/slm/22030102.json`
- ❌ 缺失 `data/zernike_correction/raw_scan_20260915_235549.json`
- ❌ 缺失 `data/zernike_correction/report_20260915_235549.json`
- ❌ 缺失 `data/zernike_response_matrix/zm_slm22030102_wfsM01219666_532nm_20260915_235207.h5`

### report/slm/daily/daily_2026-09-16.md

- ❌ 缺失 `data/slm_configs/slm/22030102.json`
- ❌ 缺失 `data/slm_corrections/run_n5_attempt3.log`
- ❌ 缺失 `data/slm_corrections/run_n5_attempt4.log;`
- ❌ 缺失 `data/slm_corrections/wfs_probe.log`
- ❌ 缺失 `data/slm_corrections/wfs_probe.log;`
- ❌ 缺失 `data/wfs_configs/wfs/M01219666.json`
- ❌ 缺失 `data/zernike_response_matrix_n5`

### report/slm/differentiable_opt/artifacts/20261022_091111/run_config.json

- ❌ 缺失 `data/calib.npz`

### report/slm/differentiable_opt/artifacts/20261022_132915/run_config.json

- ❌ 缺失 `data/calib.npz`
- ❌ 缺失 `data/debug/differentiable_opt/20261022_213000`

### report/slm/differentiable_opt/artifacts/20261023_012505/run_config.json

- ❌ 缺失 `data/calib.npz`
- ❌ 缺失 `data/debug/differentiable_opt/gs_20261023_092501`

### report/slm/differentiable_opt/artifacts/20261116_015802/run_config.json

- ❌ 缺失 `data/calib.npz`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01`

### report/slm/differentiable_opt/artifacts/20261116_024048/run_config.json

- ❌ 缺失 `data/calib.npz`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02`

### report/slm/differentiable_opt/artifacts/20261116_024048/step_b_debug.json

- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02`

### report/slm/differentiable_opt/artifacts/20261116_114427/run_config.json

- ❌ 缺失 `data/calib.npz`

### report/slm/differentiable_opt/artifacts/20261117_022701/run_config.json

- ❌ 缺失 `data/calib.npz`

### report/slm/differentiable_opt/artifacts/fidelity_ladder_20261116/README.md

- ❌ 缺失 `data/debug/differentiable_opt/fidelity_ladder_<timestamp`
- ❌ 缺失 `data/debug/differentiable_opt/fidelity_ladder_model`
- ❌ 缺失 `data/debug/differentiable_opt/fidelity_ladder_runtime`

### report/slm/differentiable_opt/artifacts/model_hw_fidelity_20261116/model_hw_fidelity.json

- ✅ 存在 `data/debug/differentiable_opt`
- ✅ 存在 `data/debug/differentiable_opt/20261116_114424`
- ✅ 存在 `data/debug/differentiable_opt/20261116_114424/run_config.json`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01/run_config.json`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02/run_config.json`

### report/slm/differentiable_opt/artifacts/model_hw_fidelity_20261116/model_hw_fidelity.md

- ✅ 存在 `data/debug/differentiable_opt`
- ✅ 存在 `data/debug/differentiable_opt/20261116_114424`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_02`

### report/slm/differentiable_opt/artifacts/stepb_optimizer_lr_20261116/stepb_optimizer_lr.json

- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01/run_config.json`

### report/slm/differentiable_opt/artifacts/stepb_optimizer_lr_20261116/stepb_optimizer_lr.md

- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01/run_config.json`

### report/slm/differentiable_opt/differentiable_opt_animation_20261022.md

- ❌ 缺失 `data/debug/differentiable_opt/20261022_213000`
- ❌ 缺失 `data/debug/differentiable_opt/20261022_213000/animation`
- ❌ 缺失 `data/debug/differentiable_opt/20261022_213000/animation/frames.csv`

### report/slm/differentiable_opt/focus_gate_verification_20261022.md

- ❌ 缺失 `data/debug/focus_gate_check/<UTC戳`

### report/slm/differentiable_opt/kaxis_screening_20261123.md

- ❌ 缺失 `data/debug/differentiable_opt/kaxis_screening_20261123/screening.{json`
- ✅ 存在 `data/debug/differentiable_opt/phys_20261116_01/run_config.json`

### report/slm/differentiable_opt/status_20261117.md

- ✅ 存在 `data/debug/differentiable_opt`
- ✅ 存在 `data/debug/differentiable_opt/20261117_022658`
- ✅ 存在 `data/debug/differentiable_opt/fidelity_ladder_20261117_022400`
- ✅ 存在 `data/slm_geometry_calib.npz`
- ✅ 存在 `data/slm_geometry_calib_20261023.npz`

### report/slm/diffraction_efficiency/hw_blaze_20261023/final_numbers.json

- ❌ 缺失 `data/diffraction_efficiency/gs_ceiling_20261023_151229`

### report/slm/diffraction_efficiency/hw_blaze_20261023/report.md

- ❌ 缺失 `data/diffraction_efficiency/fine_newoptics_20261023_1415`
- ❌ 缺失 `data/diffraction_efficiency/gifscan_20261023_1420`
- ✅ 存在 `data/diffraction_efficiency/probe_real_20261123_gate/summary.json`

### report/slm/focus_plane_report/focus_plane_20261019.md

- ❌ 缺失 `data/debug/bench_settings/focus_probe`

### report/slm/gs_control_1000px/report.md

- ❌ 缺失 `data/debug/hw_gs_square_scans/20261030_gs1000`
- ❌ 缺失 `data/debug/hw_gs_square_scans/20261030_gs1000/blaze/metrics_00X.json`
- ✅ 存在 `data/debug/optical_path_probe/gs_control_1000px/20261030_031154Z`
- ✅ 存在 `data/debug/optical_path_probe/gs_control_1000px/20261030_031154Z/optical_path_probe.json`

### report/slm/lut_checker_20261111/report.md

- ✅ 存在 `data/calib`
- ✅ 存在 `data/calib/lut/22030108`
- ❌ 缺失 `data/calib/lut/<SLM`
- ❌ 缺失 `data/debug/lut_checker_20261111`
- ❌ 缺失 `data/debug/lut_checker_20261111/order_reconstruction_v4.json`
- ❌ 缺失 `data/debug/lut_checker_cells_20261111`

### report/slm/model_in_loop_hw_runbook/model_in_loop_bench_calibration.md

- ❌ 缺失 `data/debug/slm_pib_shape_20260926_175334`
- ❌ 缺失 `data/model_in_loop_hw/calibration_records.npz`
- ❌ 缺失 `data/model_in_loop_hw/model_vs_measured.png`

### report/slm/report2.md

- ❌ 缺失 `data/zernike_correction/debug_<ts`

### report/slm/slm_shaping_diff/readme.md

- ❌ 缺失 `data/diff_shaping_circle`
- ❌ 缺失 `data/diff_shaping_hw`
- ❌ 缺失 `data/diff_shaping_spot`

### report/slm/slm_square_spgd/README.md

- ✅ 存在 `data/slm_square/20260910_203509`
- ✅ 存在 `data/slm_square/20260910_204311`

### report/slm/zernike_linearity/linearity.md

- ❌ 缺失 `data/zernike_correction/raw_scan_`

### report/slm/zernike_response_matrix_report/report3.md

- ❌ 缺失 `data/zernike_response_matrix/zm_recal_532_20260916.h5`
- ❌ 缺失 `data/zernike_response_matrix/zm_recal_532_20260916.json`

### report/slm_pib_bench/explore_delta/delta_scan.md

- ❌ 缺失 `data/debug/slm_pib_pearson`

### report/slm_pib_bench/explore_delta/delta_scan_large.md

- ❌ 缺失 `data/debug/slm_pib_pearson`

### report/slm_pib_bench/explore_delta/delta_scan_small.md

- ❌ 缺失 `data/debug/slm_pib_pearson`

### report/slm_pib_bench/pib_bench_report/EXPERIMENT_REPORT.md

- ❌ 缺失 `data/debug/slm_pib_`
- ❌ 缺失 `data/debug/slm_pib_hw_20260929`
- ❌ 缺失 `data/debug/slm_pib_online`
- ❌ 缺失 `data/debug/slm_pib_online/<ts`

### report/slm_pib_bench/pib_bench_report/report.md

- ✅ 存在 `data/debug`

### report/slm_pib_online/slm_pib_online_report/report.md

- ❌ 缺失 `data/debug/slm_pib_online`

### report/slm_zernike_shaping/slm_zernike_shaping_report/report.md

- ❌ 缺失 `data/debug/slm_zernike_shaping_rms_pib_20260926_162917/20260926_162917`
- ❌ 缺失 `data/debug/slm_zernike_shaping_rmse_out_20260926_163121/20260926_163121`

### report/software-infra/logs/archive/lane3_path_rewrite_excess_slip_20261221.md

- ❌ 缺失 `data/debug/efficiency_match/offaxis_20261127_prep`

### report/software-infra/logs/daily/20261203.md

- ✅ 存在 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq`
- ✅ 存在 `data/debug/grid1920_recalibration_20261203/session_20261203_132059`
- ✅ 存在 `data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json`

### report/software-infra/logs/daily/20261218.md

- ✅ 存在 `data/calib`
- ✅ 存在 `data/capture`
- ✅ 存在 `data/ccd_configs`
- ✅ 存在 `data/debug`
- ❌ 缺失 `data/debug/_dryrun_probe_check`
- ❌ 缺失 `data/debug/_selftest_core_sidecar_20261211`
- ✅ 存在 `data/debug/bench_forward_calib_20261208`
- ✅ 存在 `data/debug/jepa`
- ❌ 缺失 `data/debug/pupil_knife_edge/{20261212_sim`
- ✅ 存在 `data/debug/pupil_knife_v4_20261217`
- ❌ 缺失 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v6`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7`
- ✅ 存在 `data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z`
- ❌ 缺失 `data/debug/slm_transfer`
- ✅ 存在 `data/debug/target_phase_bench_capture_20261209`
- ❌ 缺失 `data/debug/target_phase_inversion_20261210`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214`
- ✅ 存在 `data/debug/target_phase_tool_20261211`
- ✅ 存在 `data/experiments`
- ✅ 存在 `data/slm_models`
- ✅ 存在 `data/zernike_calibration`

### report/software-infra/logs/daily/20261222.md

- ✅ 存在 `data/debug/gs_direct_unrolling_bench_next_20261222`
- ✅ 存在 `data/debug/gs_direct_unrolling_bench_next_20261222/config.json`
- ✅ 存在 `data/debug/gs_direct_unrolling_bench_next_20261222/plates/manifest.json`
- ✅ 存在 `data/debug/phase_recon_census_20261221_115320/census.md`
- ✅ 存在 `data/debug/yan2026_gs_unrolling_prebench_20261222/prebench_gate.json`

### report/software-infra/logs/daily/experiment_backlog_scan_20261209.md

- ✅ 存在 `data/analysis/nuisance_recapture_c1_c4_20261208/c1_stable_adjudication.json`
- ✅ 存在 `data/analysis/nuisance_recapture_c1_c4_20261208/c2_frozen_analysis.json`
- ✅ 存在 `data/capture/nuisance_c1_flat_20261208T070500Z`
- ✅ 存在 `data/capture/nuisance_c2_direction_20261208T081809Z`
- ✅ 存在 `data/capture/run8_e1e2e3_deviceverify_r3_20261208`
- ✅ 存在 `data/debug/daheng_probe_20261208T134354Z`
- ✅ 存在 `data/debug/pupil_size_20261202`
- ✅ 存在 `data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json`
- ❌ 缺失 `data/debug/slm_transfer/b1_single_mode_train_20261203`
- ✅ 存在 `data/model_in_loop_hw/bench_geometry.json`

### report/software-infra/logs/daily/hw_capture_script_inventory_20261124.md

- ❌ 缺失 `data/debug/slm_transfer/20261124_transfer_psf_v1/evaluate_psf.py`

### report/software-infra/logs/daily/todo_archive.md

- ❌ 缺失 `data/debug/slm_square/<ts`
- ✅ 存在 `data/dm_adj.txt`

### report/turbulence_shaping/matrix_20261121/heuristic_cn21e-14/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/heuristic_cn22e-12/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/heuristic_cn22e-13/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/spgd_cn21e-14/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/spgd_cn22e-12/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/spgd_cn22e-13/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/square_cn21e-14/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/square_cn22e-12/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261121/square_cn22e-13/report.md

- ❌ 缺失 `data/turb_matrix`

### report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn21e-14/report.md

- ❌ 缺失 `data/turb_matrix_m5b`

### report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn22e-12/report.md

- ❌ 缺失 `data/turb_matrix_m5b`

### report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn22e-13/report.md

- ❌ 缺失 `data/turb_matrix_m5b`

### report/turbulence_shaping/matrix_20261126_m5b/report.md

- ❌ 缺失 `data/turb_matrix_m5b`

### report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn21e-14/report.md

- ❌ 缺失 `data/turb_matrix_m5b_dyn`

### report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn22e-12/report.md

- ❌ 缺失 `data/turb_matrix_m5b_dyn`

### report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn22e-13/report.md

- ❌ 缺失 `data/turb_matrix_m5b_dyn`

### report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md

- ❌ 缺失 `data/turb_matrix_m5b_dyn`

## 零报告引用的 data 顶层条目（潜在可清理候选）

- `.cache`
- `dm_configs`
- `dm_unit_adj_m.txt`
- `flatten_zernike`
- `layouts`
- `link_to_adj.py`
- `micro_dm_configs`

> 仅“报告引用”维度；清理/移动前需 grep `src/`、`scripts/` 确认运行时依赖。
