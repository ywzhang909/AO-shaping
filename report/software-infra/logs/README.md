# software-infra 过程日志

本目录存放软件与工程基础设施方向的按时间叙述的过程流水账。这些文档记录"当时发生了什么、怎么做的"，**不承重实验结论**。结论的唯一事实源是同域 `report/software-infra/` 下的正式报告与 `docs/` 手册、`docs/dev/` 约定文档。

## 子目录

- `daily/`（21 份 `.md`，另有 1 份 `scripts_functional_map.json`）——按日的过程记录、清单盘点、缺陷与问题记录、路线备忘；含脚本清单与问题单正文的过程稿。
- `archive/`（6 份）——已冻结或已结项的历史过程材料。
- `failure/`（21 份）——按主题聚合的失败个案台账，由 `python scripts/report/extract_failure_notes.py --write` 生成，勿手改。
- `troubleshooting/`（9 份）——按主题聚合的可复用排障条目（症状 → 根因 → 处置 → 验证），同一脚本生成，勿手改。
- [FAILURE_TROUBLESHOOTING_MAP.md](FAILURE_TROUBLESHOOTING_MAP.md)——个案 ↔ 条目 ↔ 正式报告 ↔ 启动脚本对照总表，同一脚本生成，勿手改。

## 使用约定

- 引用本目录内容时须标注为"过程记录"，不得作为工程约定或结论依据。
- 编码规范、判定口径与门禁以 `docs/dev/` 与 `docs/` 手册为准。
- 本目录文档保持原始叙述，不做回溯性改写；若需更正结论，请在正式报告中记录并注明对应过程文档。
