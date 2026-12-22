# AGENTS.md - AO-Shaping Development Guide

**Updated:** 2026-12-20

## 🔴 必读（所有AI工具）

- **全局编码规范**：见 [docs/dev/coding_conventions.md](docs/dev/coding_conventions.md)（Python 3.12+、绝对导入、类型注解、日志等）——**所有代码改动必须遵守**。
- **包/函数放置**：见 [docs/dev/module_inventory.md](docs/dev/module_inventory.md) §WHERE TO LOOK——**新增/移动函数前必查**。
- 其余必读入口（硬件与实验标定、判定口径、汇报写作、工程纪律、git规程、报告发布、文档分域、graphify）：见 [docs/dev/agent_entry_rules.md](docs/dev/agent_entry_rules.md)。

## 文档写入硬约束

新增、修订、迁移、删除文档或修改报告生成器前，先读[文档治理技能](libs/skills/document-governance/SKILL.md)与[分域规则](docs/dev/agent_entry_rules.md#文档体系分域)。

1. 写入前必须检索已有同主题文档，优先完善现有权威文档。
2. 禁止仅因一次会话、一次代码修改或一次排查而新增长期文档。
3. `docs/`仅接收现行技术规范、可信手册、参考资料和经过验证的综合评述。
4. 一次性实验计划、预注册、待办、排查记录、实施过程统一写入对应领域的过程日志。
5. 实验结论必须具有唯一正式报告来源，其他文档通过引用复用。
6. 禁止未经验证将推测写成事实，将仿真结果写成实测结果。
7. 禁止创建`final_v2`、`new`、`backup`、`copy`等无明确版本含义的文档副本，历史版本由Git管理。
8. 历史冻结判据和原始实验结论不得静默修改，修订时明确说明替代关系。
9. 不得为了通过检查而删除有效证据、扩大豁免范围或隐藏失效引用。
10. 文档新增、迁移、删除后必须同步索引、溯源登记、生成脚本和有效引用。
11. 正式文档使用简体中文，清理无意义空格，避免内部会话代号、临时编号和无关实施过程。
12. 没有新增可复用知识或实验结论时，允许不生成文档。

## 项目概览

AO-Shaping：自适应光学（AO）系统，RL波前校正与光束整形；集成WFS与无波前传感器方法。
逐文件详解见 [docs/dev/project_structure.md](docs/dev/project_structure.md)。

## 当日注意事项与历史按日记录

最新：[report/software-infra/logs/daily/20261220.md](report/software-infra/logs/daily/20261220.md)；历史按日见 [report/<domain>/logs/](report/software-infra/logs/README.md)（流水账已迁出`docs/`，分域归档，入口存根 [docs/logs/INDEX.md](docs/logs/INDEX.md)）。

## 参考与知识图谱

脚本 / CLI / Zernike / 环境 / pytest / 门禁等参考索引见 [docs/dev/agent_reference_index.md](docs/dev/agent_reference_index.md)；graphify规则见 [docs/dev/agent_entry_rules.md](docs/dev/agent_entry_rules.md)。
