# AGENTS.md - AO-Shaping Development Guide

**Updated:** 2026-12-27

## 🔴 必读（所有AI工具）

- **全局编码规范**：见 [docs/dev/coding_conventions.md](docs/dev/coding_conventions.md)（Python 3.12+、绝对导入、类型注解、日志等）——**所有代码改动必须遵守**。
- **包/函数放置**：见 [docs/dev/module_inventory.md](docs/dev/module_inventory.md) §WHERE TO LOOK——**新增/移动函数前必查**。
- 其余入口（硬件与实验标定、判定口径、汇报写作、工程纪律、git规程、报告发布、文档分域、graphify）：见 [docs/dev/agent_entry_rules.md](docs/dev/agent_entry_rules.md)。

## 文档写入

创建或续写报告、计划、排障日志，或调整生成器输出路径前，先按[任务查重与归档规则](report/AGENTS.md#任务查重与归档)定位已有入口。同一任务续写原文，禁止按日期、轮次或会话另建副本。

**硬约束共 13 条，全文见 [docs/dev/document_writing_rules.md](docs/dev/document_writing_rules.md)**（自 2026-12-27 由本文件迁移，含检索先行、`docs/` 收口、结论唯一来源、冻结判据不可静默修改、索引与溯源同步等）。写入前另读[文档治理技能](libs/skills/document-governance/SKILL.md)与[文档体系分域](docs/dev/agent_entry_rules.md#文档体系分域)。

## 项目概览

AO-Shaping：自适应光学（AO）系统，RL波前校正与光束整形；集成WFS与无波前传感器方法。
逐文件详解见 [docs/dev/project_structure.md](docs/dev/project_structure.md)。

## 当日注意事项与历史按日记录

最新：[report/software-infra/logs/daily/20261229.md](report/software-infra/logs/daily/20261229.md)；历史按日见 [report/<domain>/logs/](report/software-infra/logs/README.md)（流水账已迁出`docs/`，分域归档，入口存根 [docs/logs/INDEX.md](docs/logs/INDEX.md)）。

## 参考与知识图谱

脚本 / CLI / Zernike / 环境 / pytest / 门禁等参考索引见 [docs/dev/agent_reference_index.md](docs/dev/agent_reference_index.md)；graphify规则见 [docs/dev/agent_entry_rules.md](docs/dev/agent_entry_rules.md)。

<!-- magpie:begin · written by magpie from its Library -->
所有的设备使用任务必须由主Agent执行并关注进度
<!-- magpie:end -->

# tools/slm/transfer/acceptance_rounds.py
# tools/slm/init_ablation.py
# tools/slm/transfer/transfer_gap.py
# tools/slm/ws_opmpc/fast_benchmark.py
# tools/slm/ws_opmpc/fast_geometry.py
# tools/slm/ws_opmpc/fast_hardware.py
# tools/slm/ws_opmpc/fast_loop.py
# tools/slm/ws_opmpc/fast_recheck.py
# tools/slm/ws_opmpc/session_state.py
