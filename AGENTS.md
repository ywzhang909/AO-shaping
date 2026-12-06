# AGENTS.md - AO-Shaping Development Guide

**Updated:** 2026-11-29

## 🔴 必读（所有 AI 工具）

- **硬件设备纪律**：见 [docs/dev/hardware_discipline.md](docs/dev/hardware_discipline.md)（SLM/CCD/激光占用须在回复中明确报告）。
- **实验前光路与设备标定**：见 [libs/skills/ao-optical-path-calibration/SKILL.md](libs/skills/ao-optical-path-calibration/SKILL.md)（六步探测与 `optical_path_record.json` 标准记录）。
- **衍射效率与「可搬光」判定口径**：见 [libs/skills/ao-diffraction-efficiency/SKILL.md](libs/skills/ao-diffraction-efficiency/SKILL.md)（三种分母不可互换、窗口采集前冻结、`+1` 与零级窗交叠边界；离线分析入口 `movable-light`）。
- **SLM MIL / 迁移学习实验与阶段报告**：见 [libs/skills/slm-mil-transfer/SKILL.md](libs/skills/slm-mil-transfer/SKILL.md)（MIL 与 transfer-to-bench 流程、`bench_geometry.json` 几何标定、Zernike sweep 标定、包裹相位与硬边孔径门控；报告结构口径见 [docs/slm/slm_mil_transfer_methodology.md](docs/slm/slm_mil_transfer_methodology.md) §4）。
- **全局编码规范**：见 [docs/dev/coding_conventions.md](docs/dev/coding_conventions.md)（Python 3.12+、绝对导入、类型注解、日志等）——**所有代码改动必须遵守**。
- **包/函数放置**：见 [docs/dev/module_inventory.md](docs/dev/module_inventory.md) §WHERE TO LOOK——**新增/移动函数前必查**。
- 术语：见 [docs/terminology_glossary.md](docs/terminology_glossary.md)（新词先在 §3 登记，校验命令见该文件 §5）。
- **汇报与写作细则**（结论汇报标准 / 改进两栏说明 / 用词约束）：见 [docs/dev/agent_rules.md](docs/dev/agent_rules.md)（该文件分列表达，实际仅 §1–§2，全文 15 行）。所有结论 / 判读 / 审查一律遵守当前实际章节。
- 工程纪律：见 [docs/dev/engineering_discipline.md](docs/dev/engineering_discipline.md)。
- **共享工作树并行会话 git 规程**：见 [docs/dev/shared_worktree_git_playbook.md](docs/dev/shared_worktree_git_playbook.md)（暂存/回滚前必读）。
- **实验报告发布为页面**：见 [docs/dev/report_artifact.md](docs/dev/report_artifact.md)（`scripts/report/render_report_artifact.py` 渲染 → `publish_artifact`；页面是呈现层，证据仍以报告与 `data/` 为准）。
- 细则与决策记录（SLM 物理 2π 灰度、渲染层降级等）：见 [docs/dev/agent_rules.md](docs/dev/agent_rules.md) §1–§2。
- **文档体系分域**：数据采集计划放 [docs/dev/plans/](docs/dev/plans/README.md)（**每份必绑一个 GitHub issue 说明采集目的**）；过程流水账放 [docs/logs/](docs/logs/INDEX.md)（按 adaptive-optics / beam-shaping / device-calibration / software-infra 分域，纳入 git）；实验结论唯一事实源仍是 [report/](report/)；可反复照做的成功/失败经验沉淀为 [libs/skills/](libs/skills/)。重组总方案见 [docs/dev/reorg_plan_20261206.md](docs/dev/reorg_plan_20261206.md)（搬迁待批准）。

## Project Overview

AO-Shaping：自适应光学（AO）系统，RL 波前校正与光束整形；集成 WFS 与无波前传感器方法。
逐文件详解 [docs/dev/project_structure.md](docs/dev/project_structure.md)。

## 当日注意事项与历史按日记录

最新：[docs/logs/beam-shaping/agent_notes_20261129.md](docs/logs/beam-shaping/agent_notes_20261129.md)；历史按日见 `docs/logs/*/agent_notes_*.md`。

## References

脚本 / CLI / Zernike / 环境 / pytest / 门禁等参考索引见 [docs/dev/agent_reference_index.md](docs/dev/agent_reference_index.md)。

## graphify

规则全文见 [docs/dev/knowledge_graph_rules.md](docs/dev/knowledge_graph_rules.md)。`graphify-out/graph.json` 存在时，代码问题先 `graphify query` 再 grep/读源；探索代码的 subagent 提示须含此规则；改代码后跑 `graphify update .`。
