# MIICAM Hardware Test Report

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线（仿真 MiiCam，无需设备）
> **说明**: 仿真 MiiCam 的测试报告 (2026-10-15 生成, 2026-10-29 随上游 30cac66d 入库)。报告自带的 provenance 块原先指向 `tests/ao_shaping/drivers/ccd/test_miicam_simulation_report.py`, 而该文件**从未入库**（全仓 `git ls-files` 无此路径）——生成器缺失, 故按手工报告登记, 正文与图保留原样; 若要复活可复现性, 需补回该生成器而不是改这一行。
<!-- provenance:end -->

> [!WARNING] 过期历史存根
> 本文件是**仿真 MiiCam** 的测试报告（2026-10-15），正文已压缩，仿真验证已被 2026-10-22 硬件探针替代。引用时以硬件替代报告为准。

## 保留参考点

- **状态**：✅ PASS（仿真通过，无需硬件）。
- **持续时间**：1.78s。
- **可复现性缺口**：生成器 `tests/ao_shaping/drivers/ccd/test_miicam_simulation_report.py` 从未入库；复活可复现性需补回该生成器。

## 权威指向

硬件替代报告：[`../miicam_auto_exposure/miicam_auto_exposure_probe/report.md`](../miicam_auto_exposure/miicam_auto_exposure_probe/report.md)（2026-10-22 起替代本仿真报告；MiiCam auto_exposure 算法硬件验证，28/28 项通过）。
