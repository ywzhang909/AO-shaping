# agent_notes_20261129 — 当日记录

## 改动概览

9 个文件（工作树未提交，纯文档与数据归档，**未触碰任何代码计算路径**）：

`AGENTS.md` 引用更新、`dump/README.md` 扩充、`docs/dev/module_inventory.md` 订正、
`docs/slm-200/agent_wiki.md` §7/§8 行号重钉、`docs/tabu_search_algorithm.md` 补便捷入口、
`docs/INDEX.md` 计数更新、`report/data_reference_inventory.md` 重生成、
`report/README.md` 索引订正、`scripts/_common/data_debug_cleanup.py` 豁免扩充。

另：根 `AGENTS.md` 与 `report/AGENTS.md` 本轮压缩——汇报与写作细则外迁至
[docs/dev/agent_rules.md](../../dev/agent_rules.md) §3–§5，根文件只保留索引，本记录为当日注意事项落点。

## A 线：dump/ 归档与 data/ 清理（详见 dump/README.md）

- **dump/ 被外部清空（第二次）**：继 2026-11-01 约 109 GB 之后，本次约 15 GB 归档与 `dump/report/` 又被外部删除；按规则未尝试恢复，仅记录差异。`dump/` 除 README 外被 `.gitignore` 忽略、无 git 历史可回溯。
- **run 级清理**：`data_debug_cleanup.py --apply` 首轮移出 21 个 run，复核后 8 个因 `docs/dev/` 文档（prereg / checklist / 溯源）作证据引用而**搬回**，最终归档 13 个 run（0.48 GB / 182 文件）；工具默认 12 h 在飞保护、幂等（复跑 `move count=0`）。
- **PROTECTED_RUNS 扩充 10 条**：判据只认 `report/**` 与 `docs/` 正文出现的 `data/debug/<top>/<run>` **字面路径**；只写 `--session <run>` 参数不算引用；另补 2 条「报告正文只写图名 / 只写输出根」的盲区豁免。
- **top 级**：`data/phase_speed`（0.144 GB / 9 文件）归档至 `dump/data/phase_speed`；零引用 top 12 → 11（`data/runs` 保留：`optical_path_record.py` 的 `data/runs/<run_id>/` 是设备会话标准记录唯一写入口）。
- 验证：重生成 `report/data_reference_inventory.md`（1 296 唯一引用 / 347 文件）；移动路径在 `report/**` 正文零命中；`data/` 下 git 跟踪文件未动、`git status -- data/` 干净。

## B 线：docs/ 与 report/ 陈旧性审计（与代码对照）

- **`docs/dev/module_inventory.md`**：CLI 20 → 21 子命令；`bayes_hyperparam.py` 拆分出 **`bayes_opt_lr_delta.py`**（归 `wfless/`）；`slm/transfer/splits.py` 条目移除；`slm-model-in-loop` 补注**已弃用、仅历史复现**（替代路线 `slm-transfer-shapes`）；`runners/model_in_loop_io.py` 订正为已删除模块的路径字面量；`diffraction_efficiency` 补录 `efficiency_provenance.py` 与 `probe` 曝光预检+质量门禁。
- **`docs/slm-200/agent_wiki.md`**：§7 表内 18 行行号重钉；`write_phase()` / `display_memory()` 已私有化为 `_write_phase()` / `_display_memory()`，按旧文档调用会 `AttributeError`；新增公开入口子表与 13 条只读属性行号；§8 故障排查改为 `_display_memory(其他槽)`。
- **`docs/tabu_search_algorithm.md`**：补便捷入口 `create_tabu_search_runner(...)`（`algorithm/tabu/tabu_search.py:525`，经 `ao_shaping.algorithm` 门面导出）；import 路径修正为 `ao_shaping.algorithm.tabu.tabu_search`。
- **`docs/INDEX.md`**：文档总数 160 → **246**；`call_graph_final.json` 节点 193 → **215**（2026-11-29 复核）。
- **`report/README.md`**：移除 BOM；删除已删除报告的索引行（`experiment_summary_20261123`、`issue247_*`、`target_lock_hold_20261123`、`turbulence_shaping/matrix_20261121_m*`），其中已登记未产物者转入「尚未生成产物的报告」清单；新增 s1f / s1_offline 条目。

## 对 Agent 的注意事项（必读）

1. **勿再引用已删 / 已弃用符号与路径**：
   - `model_in_loop_io` 模块不存在（`e7d9a305` 删除，config/result 落盘 helper 已内联回 `runner_common.py`）；
   - `slm-model-in-loop` CLI 已弃用，仅历史复现，替代路线 `slm-transfer-shapes`；
   - `slm/transfer/splits.py` 已移除，其符号引用前先核对当前归属；
   - 已删除的脚本 / 报告（`issue247_*`、`target_lock_hold_*`、`experiment_summary_20261123`、`turbulence_shaping/matrix_20261121_m*` 等）不再作为引用源。
2. **函数放置以 `docs/dev/module_inventory.md` §WHERE TO LOOK 为准**：`bayes_opt_lr_delta.py` 为独立模块（`wfless/`）；tabu 便捷入口 `create_tabu_search_runner` 位于 `algorithm/tabu/tabu_search.py:525`，经 `ao_shaping.algorithm` 导出。
3. **`diffraction_efficiency probe` 新语义**：曝光预检（平场帧把曝光拉进满量程 25%–80%、目标 45%）+ 质量门禁（`qualified=false` 时 CLI 非零退出、产物仍落盘）；溯源视图用 `efficiency_provenance.py`（`eta` 优先采信 `relative_efficiency.blaze_energy_share`）。
4. **dump/ 纪律**：只移动不删除、恢复 = 搬回原相对路径；引用判定只认 `report/**` 与 `docs/` 正文字面路径，`--session <run>` 参数不算引用。
5. **文档与调用图计数以最新登记为准**：`docs/` 共 246 篇、call graph 215 节点（`docs/INDEX.md` 复核）；查文档先过 `docs/INDEX.md`。
6. **门禁状态**：文档门禁（`test_tools_doc_coverage` / `test_runners_doc_paths` 等）由红转绿；`test_report_provenance.py` 预存在红（未登记报告 + 工作树已删除报告），属在飞车道，勿代改 `provenance.py::REPORTS`。

## 改进归属

- **对算法**：无（当日未触碰任何计算路径）。
- **对实验 / 工程流程**：文档门禁恢复可归因；`data_debug_cleanup.py` 引用判定补充 `docs/` 证据豁免与盲区豁免；文档计数与行号统一重钉。

## 验证（精确命令与结果）

- `python -m pytest tests/ao_shaping/test_tools_doc_coverage.py tests/ao_shaping/test_runners_doc_paths.py tests/ao_shaping/test_optimizer_doc_coverage.py tests/ao_shaping/test_utils_display_doc_coverage.py tests/ao_shaping/test_wavefront_inventory_doc.py -q --import-mode=importlib -p no:randomly` → 9 passed, 1 failed（失败项为其他车道未跟踪 WIP，不属本轮）
- `python -m pytest tests/ao_shaping/scripts/test_report_provenance.py` → 预存在红（在飞车道）
- `python scripts/sync_report_provenance.py --check` → 幂等，无变更
- `python -m ruff check scripts/_common/data_debug_cleanup.py` → 通过
- `python scripts/_common/data_debug_cleanup.py`（dry-run）→ `move count=0`（幂等）
