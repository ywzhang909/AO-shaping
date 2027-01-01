# AGENTS.md — `report/`目录结构与路径规范

> 约束`report/`的布局、命名、资产归属与溯源登记；与根 [AGENTS.md](../AGENTS.md) 冲突时**以本文件为准**（`report/`专用规则）。细则已外迁至`../docs/dev/`，本文件只保留索引与硬性规则。

- **布局、命名与资产**：见 [../docs/dev/report_subdir_index.md](../docs/dev/report_subdir_index.md)、[../docs/dev/report_asset_rules.md](../docs/dev/report_asset_rules.md)、[../docs/dev/report_antipatterns.md](../docs/dev/report_antipatterns.md)。
- **溯源登记（硬性）**：见 [../docs/dev/report_provenance.md](../docs/dev/report_provenance.md)（`provenance.py::REPORTS`唯一映射源；新增/移动后同步三处，校验命令见该文件）。

## 任务查重与归档

**同一任务只维护一份正式报告。** 手写和自动生成都遵守以下顺序。

1. **先查再写。** 用任务目标、议题号、设备任务启动脚本及旧名称检索[报告索引](README.md)、[溯源登记](../scripts/_common/provenance.py)、同主题目录和四域日志。核对原文的验收问题与证据范围。手写报告可能没有生成脚本，同一脚本也可能服务多个任务。
2. **同一任务续写。** 仍在回答原验收问题时，跨日、换人、改参数、换算法、补采、失败重跑和复测均沿用原路径。更新摘要中的当前结论，按日期追加变化、证据、结果和与前次结论的关系。保留冻结判据与历史结论。生成器须复用原输出目录并保留历史，禁止按运行日期另建报告、补充说明或版本副本。
3. **已有多份时先收口。** 优先续写索引中明确标为现行的报告，其他历史材料按时间链接到该入口。归属不明时先核对议题和原始证据，禁止再建一份兜底。不得直接删除历史证据。
4. **新任务按用途归档。** 只有存在可独立验收的新问题且现有报告无法承载时，才按下方路径新建正式报告，优先复用已有主题。仅有预注册计划的任务，首次形成结论时建立正式报告并互链，保留原计划。没有新增证据或可复用知识时无需成文。
5. **过程记录按领域复用。** 光束整形归`beam-shaping`，波前校正归`adaptive-optics`，设备与光路标定归`device-calibration`，软件基础设施归`software-infra`。按下方日志用途选择目录，同一任务已有对应记录就追加，跨日用日期小节。失败与排障按问题、证据、处理、验证补入原记录，再刷新[对照总表](software-infra/logs/FAILURE_TROUBLESHOOTING_MAP.md)，禁止逐次新建故障文档或直接编辑自动生成的台账。
6. **交付前复查。** 确认同一任务没有新增平行文档，原始数据保留在`data/debug/`。新增或变更正式报告时按[溯源规范](../docs/dev/report_provenance.md)同步登记、生成器与索引，运行`uv run python scripts/sync_report_provenance.py --check`并检查相对链接。交付时说明续写或新建的路径及依据。

## 硬性规则

- 新正式报告统一写入`report/<topic>/<name>_<YYYYMMDD>/README.md`，生成器也必须写入该目录；图表、动画和表格随报告管理，禁止借用其他报告的独占图片、向主题根平铺报告或向报告根写入无归属资产。
- 实验报告遵守[章节与证据要求](../docs/dev/report_provenance.md#实验报告验收)；软件排查按问题、证据、处理和验证组织；论文草稿明确标注状态，引用正式报告。
- 仅`beam-shaping`、`adaptive-optics`、`device-calibration`、`software-infra`四域直属的`logs/`过程记录豁免正式报告章节与溯源登记（`plans/`计划预注册、`daily/`当日排查、`archive/`历史记录），仍须检查命名、路径、相对链接与数据引用；不得以日志单独支撑现行结论，实验资产中的`.log`归原报告。
