# dev_history 排障对照条目

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改；
> 每条为「症状 → 根因 → 处置 → 验证」四段，个案证据在 `../failure/{topic}.md`。
> **不作为现行结论依据**——现行结论以正式报告为准。
> 文档状态：历史冻结（条目若被后续报告推翻，重跑脚本即刷新）。

共 5 条。

## T-devhistory-01 2.4 修复后实验验收（CUDA 口径，2026-11-28 17:59:11–18:00:40 本地）

- **症状**：修复
- **支撑个案**：F-20261207-06, T-20261119-02, T-20261128-02, T-20261207-01, T-20261207-02
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：修复（对应 issue 推荐档 **A + B**）：脚本按 AST 实测 span **重钉 45 处**，两份 JSON 同步写回，`stale→0`；序列化保持原格式（`ensure_ascii=False, indent=1`、CRLF、尾换行），双文件仍逐字节一致、节点数 215 不变、`git diff` 仅 `lineno`/`end` 两类行（各 89 行）。；修复清单（均离线、无设备占用）：
- **验证入口**：[f02_f04_fit_lane_20261207.md](../../../dev_history/f02_f04_fit_lane_20261207.md)、[issue_validity_verdict_20261119.md](../../../dev_history/issue_validity_verdict_20261119.md)、[refit_acceleration_profile_20261128.md](../../../dev_history/refit_acceleration_profile_20261128.md)

## T-devhistory-02 2. F02：checkpoint 重载、预测一致性与失败闭合

- **症状**：失败
- **支撑个案**：F-20261207-01, F-20261207-02, F-20261207-04, F-20261207-08
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[f02_f04_fit_lane_20261207.md](../../../dev_history/f02_f04_fit_lane_20261207.md)、[transfer_acceptance_wiring_audit_20261207.md](../../../dev_history/transfer_acceptance_wiring_audit_20261207.md)

## T-devhistory-03 7.3 离线程 O1：方向门 + 强度门联合重拟合（#234 / #236）

- **症状**：离线
- **支撑个案**：F-20261127-01, F-20261127-02, F-20261127-03
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[issue_validity_verdict_20261127.md](../../../dev_history/issue_validity_verdict_20261127.md)

## T-devhistory-04 2. 根因：npz 压缩写盘背压，不是硬件等待

- **症状**：根因
- **支撑个案**：T-20261127-02, T-20261203-01
- **根因**：来源正文未写成因果句，见下方处置与个案
- **处置**：见来源报告
- **验证入口**：[capture_timing_compression_20261203.md](../../../dev_history/capture_timing_compression_20261203.md)、[issue_validity_verdict_20261127.md](../../../dev_history/issue_validity_verdict_20261127.md)

## T-devhistory-05 D 候选生成设备错配（A 口径暴露的生产 bug，已修）

- **症状**：设备
- **支撑个案**：F-20261119-01, F-20261128-02
- **根因**：根因：`refine_phase` 有 `device` 参数，但**没有任何调用方传它**。`forward()` 按
- **处置**：见来源报告
- **验证入口**：[issue_validity_verdict_20261119.md](../../../dev_history/issue_validity_verdict_20261119.md)、[refit_acceleration_profile_20261128.md](../../../dev_history/refit_acceleration_profile_20261128.md)

