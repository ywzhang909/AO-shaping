---
name: document-governance
version: 1.0.0
description: "AO-shaping文档写入、迁移、归档与验收流程。写新报告、规范、手册、实验计划或过程日志前必用；移动或删除文档、改报告生成脚本、处理溯源断链、准备提交或核查文档治理时必用。给出目录选择、元信息、证据状态、报告章节、日志豁免边界、创建命令、同步与检查命令。"
---

# 文档治理流程

**口径源（不在此重复全文）**：[文档写入规则（硬约束）](../../../docs/dev/document_writing_rules.md)（原根 AGENTS.md「文档写入硬约束」，2026-12-27 迁移）、[文档体系分域](../../../docs/dev/agent_entry_rules.md#文档体系分域)、[实验报告验收](../../../docs/dev/report_provenance.md#实验报告验收)、[report规则](../../../report/AGENTS.md)。规则冲突时以口径源为准；本skill只负责把流程走完。

## 1. 先判断是否真的需要文档

1. 检索[知识导航](../../../docs/INDEX.md)、[报告索引](../../../report/README.md)和同主题现行文档。
2. 已有权威文档能容纳时，修订它并说明新增证据；不要为一次会话、一次排查或单次代码改动新建长期文档。
3. 没有新增可复用知识或实验结论时，不写文档。
4. 先搜索已有同主题文档，发现重复标题或混乱版本时报告冲突，不静默另建入口。

## 2. 选择唯一落点

| 内容 | 落点与模板 |
|---|---|
| 现行技术规范、可信手册、参考资料、已验证综述 | `docs/<topic>/`，状态限定为现行、已替代、历史冻结 |
| 正式实验报告 | `report/<topic>/<name>_<YYYYMMDD>/README.md`，资产按需放`figures/`、`images/`、`artifacts/` |
| 单次实验计划、预注册、复测清单 | `report/<domain>/logs/plans/` |
| 当日过程、排查流水账 | `report/<domain>/logs/daily/` |
| 历史记录、审批单、已结束的过程材料 | `report/<domain>/logs/archive/` |
| 论文草稿 | `report/papers/` |
| 可重复操作流程 | `libs/skills/<name>/SKILL.md` |
| 原始实验数据 | `data/debug/`，只在报告中引用 |

`<domain>`只能是`beam-shaping`、`adaptive-optics`、`device-calibration`、`software-infra`。其他主题下不存在日志豁免；不要把日志塞进`docs/`或报告主题根。正式报告不得新增平铺文件，不得借用另一份报告的独占图片。

## 3. 创建

优先使用统一入口，避免目录或文件名错误：

```bash
uv run python scripts/docs/new.py manual --topic slm --title "SLM操作手册" --slug slm_handbook
uv run python scripts/docs/new.py report --topic shape_trials --title "衍射效率复核" --slug efficiency_recheck
uv run python scripts/docs/new.py plan --topic beam-shaping --title "曝光配对采集" --slug exposure_pair
uv run python scripts/docs/new.py daily --topic software-infra --title "溯源断链排查" --slug link_triage
uv run python scripts/docs/new.py archive --topic software-infra --title "历史重组记录" --slug reorg_history
uv run python scripts/docs/new.py paper --title "论文草稿" --slug paper_draft
```

模板在`scripts/docs/templates/`；允许手工创建文件，但必须套用对应模板并通过同一套检查。采集计划必须绑定GitHub issue；建号前写`#0（待建）`并在`docs/dev/plans/issue_manifest.json`登记。计划先冻结判据和门禁，结论写入独立正式报告，不写回计划充当结论。

## 4. 写入内容

- 手册与规范写清设备型号或软件入口、版本、运行条件、验证方式；测量规范写清定义、单位、计算方法和边界；综述引用报告并说明证据范围与局限。没有验证依据不得标为已验证。
- 实验报告开头填写类型、领域、实验日期、代码版本、原始数据、冻结判据、证据类型、复现状态、实验结论和文档状态。证据类型用实测、仿真、离线分析、文献综述、混合；复现状态用已验证、部分可复现、待验证、历史数据缺失；实验结论用达标、未达标、证据不足、不适用。
- 实验报告正文至少覆盖摘要、实验目的、实验条件、实验方法、判定依据、实验结果、讨论、结论、复现。软件排查按问题、证据、处理、验证组织，不强行套学术论文结构。
- 实测、仿真和模型预测分开写。指标注明单位；效率或能量占比注明分母和积分区域；跨曝光比较注明归一化方法；诊断值与冻结验收值并列；保留负结果和失败实验。未提交代码、缺失数据、未核实依赖写明复现限制。
- 不得事后修改原判据改变结论；历史冻结结论只能注明替代关系。不得删除有效证据、扩大豁免范围或隐藏失效引用。
- 正式文档用简体中文；清理数字和英文前后无意义空格；避免内部代号、临时编号和无关实施过程。

## 5. 报告溯源与同步

`scripts/_common/provenance.py::REPORTS`是唯一登记源。新增或移动报告后同步三处：登记键、生成器路径常量和输出目录、报告正文与索引。手写报告用`HANDWRITTEN`；有生成脚本时填实际脚本和命令。`extra_scripts`只放真实代码，计划和原始数据在正文中引用。

```bash
python scripts/sync_report_provenance.py
python scripts/sync_report_provenance.py --check
```

生成脚本不得把输出写到主题根目录。迁移后检查旧路径引用，保留Git历史，不创建`final_v2`、`new`、`backup`、`copy`等无明确版本含义的副本。

## 6. 提交前与CI

```bash
uv run python scripts/docs/check_governance.py --diff
python scripts/docs/check_skill_registry.py
python scripts/docs/check_index_count.py --check
python -m pytest tests/ao_shaping/docs tests/ao_shaping/scripts/test_report_provenance.py -q
python scripts/sync_report_provenance.py --check
uv run ruff check --select F401,F811 <改动的脚本>
```

`--diff`读的是**暂存区快照**：改了链接或搬了文件却没`git add`，等于没检查，还会把已引用的图片误报成孤立图片。迁移类验收一律先按路径`git add`（禁止`git add -A`，工作树常有其他车道的未提交改动），再跑`--diff`。

`ruff --select F401,F811`专治被函数内局部导入遮蔽的模块级死导入：这类代码人工评审看不出，`py_compile` 也照样通过。

`--diff`只检查本次变更；有三类结果：拒绝、警告、信息。拒绝必须修复，警告必须说明是否复核，信息不必阻塞。CI跑全库同源检查，并直接运行`sync_report_provenance.py --check`与`check_skill_registry.py`；2027-01-02起还跑`scripts/docs/check_index_count.py --check`核对[文档索引](../../../docs/INDEX.md)首屏计数（文档写入硬约束第 13 条）；报告元信息枚举、新增计划的issue绑定与命名、待建计划登记均在治理检查内。仅当路径属于四个明确领域的直属`logs/`时豁免报告章节与溯源登记；链接、命名、目录和数据引用仍须检查。

`check_index_count.py`是治理门禁查不到、须单跑的独立闸：`docs/INDEX.md`首屏「共 N 个 Markdown 文档」是手写值，新增、迁移、归档`docs/`文档后必须同步该行声明。权威口径是`git ls-files`（入库集合），不是磁盘`rglob`——`.gitignore`忽略的3份TestReport设备验收报告会被`rglob`多算（183 vs 180），别用`rglob`去“修正”成183。

## 7. 常见错误

- `docs/`里出现一次性计划或当日排查：先迁移到对应领域`logs/`，不要只改标题。
- `report/`主题根出现新`.md`：改为一份报告一个目录，入口叫`README.md`。
- 报告搬走后索引还在：同步`REPORTS`、生成器、正文链接，再跑sync。
- 未登记报告只打印`UNREGISTERED`却通过检查：以`--check`非零退出为准，修登记后再提交。
- AI生成的“完成总结”没有新证据：删除草稿，在权威文档中补必要结论。
- 报告里的阈值与预注册或采集脚本不一致（如串扰上限预注册2%、脚本5%）：在报告中并列写明两种口径并保留原始判定，不得按有利口径改写冻结判据。
- 同一指标有两套光路先验的历史值：分别标注“当时光路”，不并列成趋势，也不用新值覆盖旧值。
