# AGENTS.md — `report/`目录结构与路径规范

> 约束`report/`的布局、命名、资产归属与溯源登记；与根 [AGENTS.md](../AGENTS.md) 冲突时**以本文件为准**（`report/`专用规则）。细则已外迁至`../docs/dev/`，本文件只保留索引。

- **布局、命名与资产**：见 [../docs/dev/report_subdir_index.md](../docs/dev/report_subdir_index.md)、[../docs/dev/report_asset_rules.md](../docs/dev/report_asset_rules.md)、[../docs/dev/report_antipatterns.md](../docs/dev/report_antipatterns.md)。
- **溯源登记（硬性）**：见 [../docs/dev/report_provenance.md](../docs/dev/report_provenance.md)（`provenance.py::REPORTS`唯一映射源；新增/移动后同步三处，校验命令见该文件）。

## 新增与迁移

- 新正式报告统一写入`report/<topic>/<name>_<YYYYMMDD>/README.md`。生成器也必须写入该目录。图表、动画和表格随报告管理，按需建子目录。禁止借用其他报告的独占图片、向主题根平铺报告或向报告根写入无归属资产。
- 实验报告遵守[章节与证据要求](../docs/dev/report_provenance.md#实验报告验收)。软件排查按问题、证据、处理和验证组织。论文草稿明确标注状态，引用正式报告。
- 仅`beam-shaping`、`adaptive-optics`、`device-calibration`、`software-infra`四域直属的`logs/`过程记录豁免正式报告章节与溯源登记。`plans/`放单次计划和预注册，`daily/`放当日排查，`archive/`放历史记录。仍须检查命名、路径、相对链接与数据引用。不得以日志单独支撑现行结论。实验资产中的`.log`仍归原报告。
