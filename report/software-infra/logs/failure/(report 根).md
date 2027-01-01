# (report 根) 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 10 条。

## T-20261216-01 report/beam-shaping/logs/plans/pupil_centre_knife_v3_gate_diagnosis_20261216.md

- **日期**：2026-12-16　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry`
- ✅ 存在 `data/capture/pupil_knife_v3_20261216_retry/pupil_knife_v3_device_result.json`

## T-20261215-01 report/shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.md

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

- ✅ 存在 `data/capture/halfplane_boundary_20261215_y`
- ✅ 存在 `data/capture/halfplane_boundary_20261216_y_dense1`
- ✅ 存在 `data/debug/target_phase_next_capture_20261216/fit_diagnosis/fit_diagnosis.json`
- ✅ 存在 `data/debug/target_phase_next_capture_20261216/raw_verify/raw_verify_evidence.json`

## T-20261214-02 report/shape_trials/pupil_knife_r1_diagnosis_20261215/README.md

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215/knife_r1_diagnosis.json`
- ✅ 存在 `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1`

## T-20261214-01 report/beam-shaping/logs/plans/merged_segments_capture_readonly_diagnostics_20261218.md

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

- ✅ 存在 `data/debug`
- ✅ 存在 `data/debug/merged_segments_capture`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy`
- ✅ 存在 `data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy`

## T-20261117-01 report/shape_trials/issue235_model_fill_diagnostic_20261117/diagnostic.json

- **日期**：2026-11-17　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

- ❌ 缺失 `data/debug/issue235_model_fill_20261117`
- ❌ 缺失 `data/debug/square1000_model_diag_20261117_140741`
- ✅ 存在 `data/slm_geometry_calib.npz`

## T-20261107-01 report/shape_trials/direction_diagnosis_20261112/direction_diagnosis_20261112.md

- **日期**：2026-11-07　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

- ❌ 缺失 `data/debug/slm_transfer`
- ❌ 缺失 `data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/attribution.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/results.json`
- ❌ 缺失 `data/debug/slm_transfer/direction_variants_20261112/{results`
- ❌ 缺失 `data/debug/slm_transfer/issue234_amp{02`

## T-20261103-01 report/shape_trials/physical_refine/artifacts/zero_order_diagnosis_20261103.json

- **日期**：2026-11-03　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

- ❌ 缺失 `data/debug/sim2f_fov_hw_20261103_210641`
- ❌ 缺失 `data/debug/sim2f_fov_refine_ring_raw16_1103_211433`
- ❌ 缺失 `data/debug/sim2f_zero_order_diag_20261103_215142`

## T-20261023-01 report/shape_trials/multishape_capability/diagnosis_and_transfer_20261023.md

- **日期**：2026-10-23　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[data_reference_inventory.md](../../../data_reference_inventory.md)
- **设备任务启动脚本**：`scripts/_common/data_reference_inventory.py`
- **关联排障条目**：T-(report 根)-01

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

## T-undated-02 4.2 NlightDM 电压约束机制

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pib_optimizer_functional_report.md](../../../pib_optimizer_functional_report.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-(report 根)-02

- **电压边界**：强制限制在 `dm.V_Min` 与 `dm.V_Max` 之间。
- **邻域差检测**：`dm.check_dm_unit_grad_safe(candidate)` 防止相邻单元电压跨差超过 `max_neibor_diff`。
- **安全退役**：若不安全则回滚至上一安全状态并记录警告。

**关键代码外链**：`src/ao_shaping/drivers/dm/nlight_dm.py` 中 `check_dm_unit_grad_safe` 与 `V_Min/V_Max` 属性（约行 47‑63）

---

## T-undated-01 2. AdaptiveSearchState 工作机制

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pib_optimizer_functional_report.md](../../../pib_optimizer_functional_report.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-(report 根)-02

- **搜索半径自适应**：通过 `expand_ratio` / `shrink_ratio` 动态改变搜索范围。
- **结束判别**：基于 `improvement_tol` 与 `search_patience` 判断是否触发新一轮搜索。
- **状态更新**：`update_radius()` 方法内部实现收缩/扩张数学模型。

**关键代码外链**：`src/ao_shaping/optimizer/wfless/pib.py` 行 71‑94（`AdaptiveSearchState` 类）

