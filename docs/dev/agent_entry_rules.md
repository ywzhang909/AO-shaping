# agent_entry_rules — AI 工具入口须知

本文件汇总根 [AGENTS.md](../../AGENTS.md) 必读清单中、除**全局编码规范**与**包/函数放置**（见根文件，优先级最高）以外的入口规则，全部为索引，细则以被引用文件为准。

## 硬件与实验标定

- **设备纪律**：见 [hardware_discipline.md](hardware_discipline.md)（SLM/CCD/激光占用须在回复中明确报告）。
- **实验前光路与设备标定**：见 [libs/skills/ao-optical-path-calibration/SKILL.md](../../libs/skills/ao-optical-path-calibration/SKILL.md)（六步探测与 `optical_path_record.json`）。

## 判定口径

- **衍射效率与「可搬光」**：见 [libs/skills/ao-diffraction-efficiency/SKILL.md](../../libs/skills/ao-diffraction-efficiency/SKILL.md)（三种分母不可互换、窗口采集前冻结）。
- **SLM MIL / 迁移学习**：见 [libs/skills/slm-mil-transfer/SKILL.md](../../libs/skills/slm-mil-transfer/SKILL.md)（报告结构口径见 [../slm/slm_mil_transfer_methodology.md](../slm/slm_mil_transfer_methodology.md) §4）。

## 汇报写作与工程纪律

- **汇报写作与细则决策**：见 [agent_rules.md](agent_rules.md) §1–§2（SLM 物理 2π 灰度、渲染层降级等决策记录）。
- **工程纪律**：见 [engineering_discipline.md](engineering_discipline.md)。

## 共享工作树 git 规程

- **暂存/回滚前必读**：见 [shared_worktree_git_playbook.md](shared_worktree_git_playbook.md)。

## 报告发布

- **渲染 → `publish_artifact`**：见 [report_artifact.md](report_artifact.md)；页面是呈现层，证据仍以报告与 `data/` 为准。

## 文档体系分域

- **采集计划**放 [plans/](plans/README.md)（**每份必绑一个 GitHub issue 说明采集目的**）。
- **过程流水账/实验计划/预注册归档**现放 [../../report/](../../report/) 下分域 `logs/{daily,plans,archive}/`，不再进 `docs/logs/`。
- **实验结论唯一事实源**仍是 [../../report/](../../report/)。
- **可反复照做的经验**沉淀为 [libs/skills/](../../libs/skills/)（重组方案见 [reorg_plan_20261206.md](reorg_plan_20261206.md)，搬迁待批准）。

## 知识图谱

`graphify-out/graph.json` 存在时，代码问题先 `graphify query` 再 grep/读源；探索代码的 subagent 提示须含此规则；改代码后跑 `graphify update .`。细则见 [knowledge_graph_rules.md](knowledge_graph_rules.md)。
