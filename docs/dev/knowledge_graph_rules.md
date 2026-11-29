# graphify 工作流规则（从根 AGENTS.md 移出）

本项目在 `graphify-out/` 维护知识图谱（god nodes、社区结构、跨文件关系）。规则如下：

- 当 `graphify-out/graph.json` 存在时，任何代码问题**先**运行 `graphify query "<question>"`，
  再进行第一次 grep / search / 读源文件；**该规则须写进每个探索代码的 subagent 提示**。
  仅当需要确认图谱已定位行的细节、或图谱未覆盖的内容（配置、文档）时才直接读原始文件。
- 关系查询用 `graphify path "<A>" "<B>"`，聚焦概念用 `graphify explain "<concept>"`；
  答案在某 Markdown 标题下时，`graphify section "<heading>"` 直接打印该节文本，.md 文件无需打开。
  这些命令返回限定子图，通常远小于 `GRAPH_REPORT.md` 或原始 grep 输出。
- hook 或增量更新后 `graphify-out/` 出现 dirty 文件属正常，不是跳过 graphify 的理由。
  仅当任务本身关于过期/错误的图谱输出，或用户明确要求不用时才跳过。
- `graphify-out/wiki/index.md` 存在时，用于大范围导航，代替浏览原始源码。
- 仅在需要宽架构回顾、或 `query`/`path`/`explain` 未给出足够上下文时，才读
  `graphify-out/GRAPH_REPORT.md`。
- 修改代码后运行 `graphify update .` 保持图谱最新（仅 AST，无 API 开销）。
- 已提交的 `graphify-out/graph.json` 每次构建整体重写，PR 中出现该文件的大 diff 属正常，
  不要把它标为 churn，也不要建议跳过图谱重建及其 hooks。
