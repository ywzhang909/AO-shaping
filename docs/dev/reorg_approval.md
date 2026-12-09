# 文档重组 · 批准单（一页）

完整方案见 [`reorg_plan_20261206.md`](reorg_plan_20261206.md)。本轮**只新增文件，零 `git mv`**，
搬迁按你定的「先看方案、点头后才动」执行。下面每项都是**独立可批**的一刀。

## 已完成（非破坏，无需批准，随时可合）
- 总方案 `docs/dev/reorg_plan_20261206.md`（逐文件去向、provenance 改写手册、运行时耦合红线，均已实测核实）。
- 计划脚手架 `docs/dev/plans/`：README + 模板 + ROADMAP + `issue_manifest.json`（24 条：21 采集 + 3 探索，**issue 号一律实测 grep 得来**）+ `scripts/docs/create_plan_issues.sh`（只读 dry-run 已验）。
- 流水账目录 `docs/logs/{adaptive-optics,beam-shaping,device-calibration,software-infra}/`（`.gitignore` 已放行 `docs/logs`，根 `logs/` 仍忽略）。
- 6 个 skill 正文 `libs/skills/{gige-frame-drop-triage, slm-open-close-safety, ao-offline-replay-gates, shaping-measurement-discipline, shared-worktree-git-safety, claim-statistics-discipline}`（每条均从**已读证据**提炼，非骨架）。
- 2 篇论文标准文档 `docs/beam_shaping/{frame_stability_criterion,unified_measurement_standard}.md`（53 / 71 行）。
- 只读安全工具：`scripts/docs/plan_reorg_moves.sh`（**只打印不执行**；18+21 条 mv 已与 manifest 对齐）、`scripts/docs/reorg_link_impact.sh`（**只读**，产出本页「0 功能性引用 / 45+116 散文」爆炸半径）。

## 待你点头的搬迁（每行回 `go`/`skip` 即可）
| # | 一刀 | 动作 | 风险 | 回滚 |
|---|---|---|---|---|
| **A** | agent_notes → logs | 18 个 `git mv docs/dev/agent_notes_*.md → docs/logs/<域>/`（无 provenance） | 低：实测**唯一 CI 约束** = `AGENTS.md:28` 的 `[agent_notes_20261129]` 链接须**同提交**改指 `docs/logs/`（否则 LIVE-doc 链接门禁红）；其余仅散文/无行为 | `git revert` |
| **B** | 预注册 → plans 绑 issue | 11 份 `git mv → docs/dev/plans/issue247_*`（含 2 条原 multi：`panel_state_dump` H1 即 #247、`efficiency_match` 经核无专属 issue→改 none）；10 份占位 `issue000_*` 待 `gh auth login` 后 `create_plan_issues.sh --execute` 建号 | 低：实测 0 功能性引用（无代码 open/glob 这些 docs/dev 路径；provenance 全为 report/ 键），116 处散文/链接需改 | `git revert` |
| **C** | ~~report 流水账 → logs~~ **实测：几乎无须搬** | `comm` 实测 339/339 报告都已被 provenance 登记，report/ 内**只有 4 个无键**（2 元文件 + 2 漂移结论）。故只剩：① 补登记 `run6/run7_analysis_v2.md`（修既有 `--check` 红）；② 可选：个别报告内过程段就地拆到 logs 互链 | 低：**不触 343 键、不搬 report** | `git revert` |

## 建议执行环境
15 个 worktree 共享本仓，`feat/87` 工作树应留给主线。**推荐新建专用 worktree**（如 `/home/ws/code/wt-docs-reorg`，分支 `docs/reorg-20261206`）跑 A/B/C，每刀一个提交、逐路径 `git add`，全绿（`pytest tests/ao_shaping/test_conventions.py` + `ruff check .`）再进下一刀。

## 仍需你提供的两样
1. **A/B/C 的 go/skip**（可只批 A，或全批；C 我会先出 dry-run 清单）。
2. **`gh auth login`**（当前 token 失效）——否则 req#1「采集计划必绑 issue」只能停在 `#0 待建`，13 个新 issue 建不出来（none 10 采集 + exploration 3 探索）。

回一句例如「A go，B go，C 先 dry-run，用新 worktree」即可。
