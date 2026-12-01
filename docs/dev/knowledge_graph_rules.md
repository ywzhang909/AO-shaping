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
  当前本地仓库于 2026-12-01 安装了 git hooks（post-commit / post-checkout / post-merge /
  post-rewrite）；未保留忽略产物无需使用的 merge driver。其他克隆需自行 `graphify hook install`，
  用 `graphify hook status` 核验。hooks 在对应 git 事件后异步更新，不能替代未提交改动后的
  手动同步；使用图谱前仍须确认更新已完成。
- 社区集合变化后，AST 更新会用枢纽节点名称补充社区名，并不等于 LLM 命名成功。
  需要语义名称时，在确认后端可用后运行 `graphify label . --backend=<name>`；
  `Community N` 是占位名，命名失败时检查日志，不要仅凭 `Done` 判定成功。
  `graphify update .` 无 LLM API 开销，也不会修复语义抽取或社区命名后端。
- `graphify-out/` 当前被 `.gitignore` 的 `graphify*` 规则忽略，属于本地派生数据：
  不要提交 `graph.json`、`GRAPH_REPORT.md`、标签文件或 wiki 产物，也不要标记其 churn。
  因此 hook 注册的 `graphify-out/graph.json` merge driver 只在图谱被 Git 跟踪时才生效；
  若将来决定跨克隆共享图谱，须同时改忽略规则与本节。
