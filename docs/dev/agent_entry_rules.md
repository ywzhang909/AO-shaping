# agent_entry_rules — AI工具入口须知

本文件汇总根 [AGENTS.md](../../AGENTS.md) 必读清单中、除**全局编码规范**与**包/函数放置**（见根文件，优先级最高）以外的入口规则，全部为索引，细则以被引用文件为准。

## 硬件与实验标定

- **设备纪律**：见 [hardware_discipline.md](hardware_discipline.md)（SLM/CCD/激光占用须在回复中明确报告）。
- **实验前光路与设备标定**：见 [libs/skills/ao-optical-path-calibration/SKILL.md](../../libs/skills/ao-optical-path-calibration/SKILL.md)（六步探测与`optical_path_record.json`）。

## 判定口径

- **衍射效率与「可搬光」**：见 [libs/skills/ao-diffraction-efficiency/SKILL.md](../../libs/skills/ao-diffraction-efficiency/SKILL.md)（三种分母不可互换、窗口采集前冻结）。
- **SLM MIL /迁移学习**：见 [libs/skills/slm-mil-transfer/SKILL.md](../../libs/skills/slm-mil-transfer/SKILL.md)（报告结构口径见 [../slm/slm_mil_transfer_methodology.md](../slm/slm_mil_transfer_methodology.md) §4）。

## 汇报写作与工程纪律

- **汇报写作与细则决策**：见 [agent_rules.md](agent_rules.md) §1–§2（SLM物理2π 灰度、渲染层降级等决策记录）。
- **工程纪律**：见 [engineering_discipline.md](engineering_discipline.md)。

## 共享工作树git规程

- **暂存/回滚前必读**：见 [shared_worktree_git_playbook.md](shared_worktree_git_playbook.md)。

## 报告发布

- **渲染 → `publish_artifact`**：见 [report_artifact.md](report_artifact.md)；页面是呈现层，证据仍以报告与`data/`为准。

## 文档体系分域

先检索[知识导航](../INDEX.md)和[报告索引](../../report/README.md)，同主题优先修订权威入口。只有可复用知识或新证据需要长期成文。遵守[文档写入规则（硬约束）](document_writing_rules.md)。

| 内容 | 唯一落点与要求 |
|---|---|
| 可信手册、规范、技术参考和已验证综述 | `docs/`。注明类型、状态（现行、已替代、历史冻结）、领域、最后验证日期、适用范围、验证依据及替代关系。每个主题仅一个现行入口。 |
| 实验结论 | [正式报告](../../report/AGENTS.md)。知识库和日志引用同一份报告。论文草稿放`report/papers/`，标明草稿及证据来源。 |
| 一次性记录 | `report/<domain>/logs/`下按`plans/`（计划、预注册、复测清单）、`daily/`（当日过程）、`archive/`（历史记录、审批单）归档。采集前遵循[议题绑定规则](plans/README.md)。 |
| 可重复的操作流程 | [项目技能](../../libs/skills/README.md)，写清触发条件、输入、步骤和验收。 |
| 原始实验数据 | `data/debug/`。保存原始记录，报告引用实际位置，注明缺失或访问限制。 |

手册写明设备型号或软件入口、版本、运行条件和验证方式。测量规范给出定义、单位、计算方法与边界。参考资料列来源、版本和适用条件。综述引用报告并说明证据范围与局限。无验证依据不得标为已验证。创建、暂存检查和CI按[文档治理技能](../../libs/skills/document-governance/SKILL.md)执行。

## 知识图谱

`graphify-out/graph.json`存在时，代码问题先`graphify query`再grep/读源；探索代码的subagent提示须含此规则；改代码后跑`graphify update .`。细则见 [knowledge_graph_rules.md](knowledge_graph_rules.md)。
