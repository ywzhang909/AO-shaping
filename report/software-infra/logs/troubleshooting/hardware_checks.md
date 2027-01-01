# hardware_checks 排障对照条目

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改；
> 每条为「症状 → 根因 → 处置 → 验证」四段，个案证据在 `../failure/{topic}.md`。
> **不作为现行结论依据**——现行结论以正式报告为准。
> 文档状态：历史冻结（条目若被后续报告推翻，重跑脚本即刷新）。

共 5 条。

## T-hardwarechecks-01 任务 A：自动曝光状态回读修复

- **症状**：修复
- **支撑个案**：T-20261204-01, T-20261204-02, T-20261204-04
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[daheng_camera_ae_trigger_fix_20261204.md](../../../hardware_checks/daheng_camera_ae_trigger_fix_20261204.md)

## T-hardwarechecks-02 B. 单相机（cam_id=1，相机 B）

- **症状**：相机
- **支撑个案**：F-20261203-04, F-20261203-07, F-20261203-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)

## T-hardwarechecks-03 B.2 复现结果：不是挂起，是 INCOMPLETE 帧

- **症状**：复现
- **支撑个案**：F-20261204-03, F-20261204-04
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[daheng_camera_ae_trigger_fix_20261204.md](../../../hardware_checks/daheng_camera_ae_trigger_fix_20261204.md)

## T-hardwarechecks-04 D. ROI / 曝光 / 自动曝光 / 位深 / 增益（cam_id=1）

- **症状**：曝光
- **支撑个案**：F-20261203-05, F-20261203-11
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)

## T-hardwarechecks-05 设备表

- **症状**：设备
- **支撑个案**：F-20261203-10, F-20261204-01
- **根因**：根因在设备侧（原始 SDK `get_image` 返回 `status=-1` / 时序偶发），无法从 rig
- **处置**：见来源报告
- **验证入口**：[daheng_camera_ae_trigger_fix_20261204.md](../../../hardware_checks/daheng_camera_ae_trigger_fix_20261204.md)、[dual_spot_fsm_camera_ops_20261203.md](../../../hardware_checks/dual_spot_fsm_camera_ops_20261203.md)

