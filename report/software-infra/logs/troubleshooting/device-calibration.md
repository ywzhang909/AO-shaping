# device-calibration 排障对照条目

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改；
> 每条为「症状 → 根因 → 处置 → 验证」四段，个案证据在 `../failure/{topic}.md`。
> **不作为现行结论依据**——现行结论以正式报告为准。
> 文档状态：历史冻结（条目若被后续报告推翻，重跑脚本即刷新）。

共 11 条。

## T-device-calibrati-01 判据1几何漂移源离线排查

- **症状**：离线
- **支撑个案**：F-20261119-03, F-20261119-05, F-20261119-06, F-20261128-01, F-20261203-02, F-20261203-07, F-20261203-09, F-20261208-01 …
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：修复后重跑**：`data/experiments/issue238_binary_phase_20261119/run4_period_sweep/`（全新目录，不复用 run3）。`lock_mode="segment"` —— 窗口不持锁，`period32`/`period48` 子段各自 acquire/release，段间真实冷却 200 s（`window.json` 的 `cooldowns[].holder_samples` 全为 null）。窗口 `WIN；修复已落盘（`_window.py` 新增 `lock_mode="segment"`，`run_issue238...py` 显式传入），
- **验证入口**：[hw_window_20261119_execution_checklist.md](../../../device-calibration/logs/archive/hw_window_20261119_execution_checklist.md)、[hw_window_20261128_panel_state_dump_prereg.md](../../../device-calibration/logs/archive/hw_window_20261128_panel_state_dump_prereg.md)、[nuisance_prereg_20261208.md](../../../device-calibration/logs/archive/nuisance_prereg_20261208.md)

## T-device-calibrati-02 1. 问题与归因框架

- **症状**：归因
- **支撑个案**：T-20261119-01, T-20261123-01, T-20261123-02, T-20261123-03, T-20261123-04, T-20261127-01, T-20261127-02, T-20261127-04 …
- **根因**：根因只能落在 SDK/固件 `SLM_Disp_Data`（`libs/SLM_DLL_ver.2.51`，仓库外）或面板 10-bit 内部存储路径
- **处置**：修复后送屏字节（H，逻辑 C 序） | `7276d9da3b2a5ea536d56ea944adcfdcb38c98ad1dd01c1433d1b2219ac8218e` | `run_05_postfix` journal；修复前送屏字节（H，F 序裸 buffer） | `b98be9a6…` | `run_02` journal；修复门禁**: [`test_santec_write_to_memory_contiguity.py`](../../../../tests/ao_shaping/drivers/slm/test_santec_write_to_memory_contiguity.py)
- **验证入口**：[hw_window_20261119_preregistration.md](../../../device-calibration/logs/archive/hw_window_20261119_preregistration.md)、[hw_window_20261123_attribution_prereg.md](../../../device-calibration/logs/archive/hw_window_20261123_attribution_prereg.md)、[hw_window_20261123_issue247_waveform_attribution_prereg.md](../../../device-calibration/logs/archive/hw_window_20261123_issue247_waveform_attribution_prereg.md)

## T-device-calibrati-03 预注册：nuisance 诊断收尾 + E2/E3 前向模型方向响应重拟合（2026-12-08）

- **症状**：诊断
- **支撑个案**：T-20261119-03, T-20261208-01, T-20261222-01, T-20261222-02, T-20261223-01, T-20261223-06, T-20261223-07
- **根因**：根因**：GUI 自动派生采样窗只按目标边长留白，未计入倾斜载波位移；启动前只能用名义 `TILT_SHIFT_SCALE` 估算，无法覆盖拟合 `ramp_matrix` 与名义值不一致的情况。实测几何检查虽计算了目标窗口，却只对 `side_offset_overflow` 警告，未对目标 mask 实际触及采样窗边界作与最终 `validate` 相同的硬判定，导致用户在后续整形阶段才遇到 `target intersects camera window boundar
- **处置**：修复**：`transfer_desktop/params.py` 的自动派生半跨现在按 `carrier_offset_px(period, TILT_SHIFT_SCALE)` 计入名义位移；上限取 `DEFAULT_SYSTEM.camera_shape` 短轴一半（当前大恒 MER2-507 为 972 px）。`transfer/preflight.py::check_geometry` 对目标 mask 触及任一采样窗边界新增 error，与 `validate`
- **验证入口**：[nuisance_prereg_20261208.md](../../../device-calibration/logs/archive/nuisance_prereg_20261208.md)、[20261119.md](../../../device-calibration/logs/daily/20261119.md)、[20261222_onsite_prereq_exposure_pupil.md](../../../device-calibration/logs/daily/20261222_onsite_prereq_exposure_pupil.md)

## T-device-calibrati-04 1. 根因与修复（唯一变量）

- **症状**：修复
- **支撑个案**：T-20261126-01, T-20261126-02, T-20261127-03, T-20261225-01, T-20261225-02
- **根因**：根因 | 裸 `memmove` 按物理内存序拷贝，列主序 H 字节被面板按行主序解释 → 图案转置。非 SDK/固件/OS 旋转；`EnumDisplaySettings` 探测无旋转
- **处置**：修复后采集脚本把修复前的 F 序裸 buffer 另行记为 `pre_guard_buffer_sha256`，仅用于审计，`physical_sha256` 一律记实际送屏字节，供冻结 judge 的同字节分组使用。；修复后送屏字节（H，逻辑 C 序） | `7276d9da3b2a5ea536d56ea944adcfdcb38c98ad1dd01c1433d1b2219ac8218e` | `run_05_postfix` journal；修复前送屏字节（H，F 序裸 buffer） | `b98be9a6…` | `run_02` journal
- **验证入口**：[s1e_postfix_prereg_20261126.md](../../../device-calibration/logs/archive/s1e_postfix_prereg_20261126.md)、[s1f_jitter_attribution_prereg_20261127.md](../../../device-calibration/logs/archive/s1f_jitter_attribution_prereg_20261127.md)、[20261225_offaxis_stage0_bitdepth_fix.md](../../../device-calibration/logs/daily/20261225_offaxis_stage0_bitdepth_fix.md)

## T-device-calibrati-05 二、完整复测第一次尝试（full1：判据3曝光扫描失败）

- **症状**：失败
- **支撑个案**：F-20261120-01, F-20261208-02, F-20261223-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[issue238_issue247_capture_scripts_20261120.md](../../../device-calibration/logs/archive/issue238_issue247_capture_scripts_20261120.md)、[nuisance_recapture_c1_c4_preflight_20261208.md](../../../device-calibration/logs/archive/nuisance_recapture_c1_c4_preflight_20261208.md)、[20261223_onsite_prereq_onsite_retest.md](../../../device-calibration/logs/daily/20261223_onsite_prereq_onsite_retest.md)

## T-device-calibrati-06 零级中心与曝光复测 + EE 权重实验清单（2026-12-03）

- **症状**：曝光
- **支撑个案**：F-20261119-01, F-20261203-06, F-20261221-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[hw_window_20261119_execution_checklist.md](../../../device-calibration/logs/archive/hw_window_20261119_execution_checklist.md)、[pupil_b_retest_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_retest_checklist_20261203.md)、[issue270_pupil_pair_20261221.md](../../../device-calibration/logs/plans/issue270_pupil_pair_20261221.md)

## T-device-calibrati-07 结论 12：目标形状配对采集完成，现场几何验证的统计量判断错了（argmax → 能量质心）

- **症状**：采集
- **支撑个案**：F-20261119-07, F-20261124-02, F-20261222-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[transfer_geometry_adaptation_prereg_20261124.md](../../../device-calibration/logs/archive/transfer_geometry_adaptation_prereg_20261124.md)、[20261119.md](../../../device-calibration/logs/daily/20261119.md)、[20261222_onsite_prereq_exposure_pupil.md](../../../device-calibration/logs/daily/20261222_onsite_prereq_exposure_pupil.md)

## T-device-calibrati-08 7. 计划中的偏差记录（本轮实际做了什么、为什么）

- **症状**：本轮
- **支撑个案**：F-20261123-02, F-20261225-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[hw_window_20261123_issue247_waveform_prereg.md](../../../device-calibration/logs/archive/hw_window_20261123_issue247_waveform_prereg.md)、[20261225_offaxis_stage0_bitdepth_fix.md](../../../device-calibration/logs/daily/20261225_offaxis_stage0_bitdepth_fix.md)

## T-device-calibrati-09 4.1 设备枚举

- **症状**：设备
- **支撑个案**：F-20261203-10, F-20261207-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[pupil_b_shortloop_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_shortloop_checklist_20261203.md)、[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)

## T-device-calibrati-10 4. 真机证据（2026-12-07，相机 FJB24112232）

- **症状**：证据
- **支撑个案**：F-20261128-02, F-20261207-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[hw_window_20261128_panel_state_dump_prereg.md](../../../device-calibration/logs/archive/hw_window_20261128_panel_state_dump_prereg.md)、[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)

## T-device-calibrati-11 4.5 自动曝光效率优化真机验证（2026-12-08，相机 FJB24112232）

- **症状**：验证
- **支撑个案**：F-20261203-08, F-20261207-05
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[pupil_b_shortloop_checklist_20261203.md](../../../device-calibration/logs/archive/pupil_b_shortloop_checklist_20261203.md)、[gxiapi_sdk_capability_verification_20261207.md](../../../device-calibration/logs/daily/gxiapi_sdk_capability_verification_20261207.md)

