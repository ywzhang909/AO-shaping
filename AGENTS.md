# AGENTS.md - AO-Shaping Development Guide

**Updated:** 2026-12-13

## 🔴 必读（所有 AI 工具）

- **硬件与实验标定**：设备纪律见 [docs/dev/hardware_discipline.md](docs/dev/hardware_discipline.md)（SLM/CCD/激光占用须在回复中明确报告）；实验前光路与设备标定见 [libs/skills/ao-optical-path-calibration/SKILL.md](libs/skills/ao-optical-path-calibration/SKILL.md)（六步探测与 `optical_path_record.json`）。
- **判定口径**：衍射效率与「可搬光」见 [libs/skills/ao-diffraction-efficiency/SKILL.md](libs/skills/ao-diffraction-efficiency/SKILL.md)（三种分母不可互换、窗口采集前冻结）；SLM MIL / 迁移学习见 [libs/skills/slm-mil-transfer/SKILL.md](libs/skills/slm-mil-transfer/SKILL.md)（报告结构口径见 [docs/slm/slm_mil_transfer_methodology.md](docs/slm/slm_mil_transfer_methodology.md) §4）。
- **全局编码规范**：见 [docs/dev/coding_conventions.md](docs/dev/coding_conventions.md)（Python 3.12+、绝对导入、类型注解、日志等）——**所有代码改动必须遵守**。
- **包/函数放置**：见 [docs/dev/module_inventory.md](docs/dev/module_inventory.md) §WHERE TO LOOK——**新增/移动函数前必查**。
- **术语**：见 [docs/terminology_glossary.md](docs/terminology_glossary.md)（新词先在 §3 登记，校验命令见 §5）。
- **汇报写作与细则决策**：见 [docs/dev/agent_rules.md](docs/dev/agent_rules.md) §1–§2（SLM 物理 2π 灰度、渲染层降级等决策记录）；工程纪律见 [docs/dev/engineering_discipline.md](docs/dev/engineering_discipline.md)。
- **共享工作树 git 规程**：见 [docs/dev/shared_worktree_git_playbook.md](docs/dev/shared_worktree_git_playbook.md)（暂存/回滚前必读）。
- **报告发布**：见 [docs/dev/report_artifact.md](docs/dev/report_artifact.md)（渲染 → `publish_artifact`；页面是呈现层，证据仍以报告与 `data/` 为准）。
- **文档体系分域**：采集计划放 [docs/dev/plans/](docs/dev/plans/README.md)（**每份必绑一个 GitHub issue 说明采集目的**）；过程流水账放 [docs/logs/](docs/logs/INDEX.md)（分域纳入 git）；实验结论唯一事实源仍是 [report/](report/)；可反复照做的经验沉淀为 [libs/skills/](libs/skills/)（重组方案见 [docs/dev/reorg_plan_20261206.md](docs/dev/reorg_plan_20261206.md)，搬迁待批准）。

## 项目概览

AO-Shaping：自适应光学（AO）系统，RL 波前校正与光束整形；集成 WFS 与无波前传感器方法。
逐文件详解见 [docs/dev/project_structure.md](docs/dev/project_structure.md)。

## 当日注意事项与历史按日记录

最新：[docs/logs/software-infra/20261213.md](docs/logs/software-infra/20261213.md)；历史按日见 [docs/logs/INDEX.md](docs/logs/INDEX.md)（分域归档）。

## 参考与知识图谱

脚本 / CLI / Zernike / 环境 / pytest / 门禁等参考索引见 [docs/dev/agent_reference_index.md](docs/dev/agent_reference_index.md)。
graphify 规则见 [docs/dev/knowledge_graph_rules.md](docs/dev/knowledge_graph_rules.md)：`graphify-out/graph.json` 存在时，代码问题先 `graphify query` 再 grep/读源；探索代码的 subagent 提示须含此规则；改代码后跑 `graphify update .`。
