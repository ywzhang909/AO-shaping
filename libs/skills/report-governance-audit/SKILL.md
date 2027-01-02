---
name: report-governance-audit
version: 0.1.0
description: "审核本仓 report/ 与 docs/ 文档是否符合现行治理约束：一份报告一目录、README 入口、REPORTS 溯源三处同步、元信息与九章节、四维枚举、资产独占与链接、logs 四域豁免边界、计划绑定 issue。给出机器检查命令序列、拒绝/警告/信息三档判读、机器查不到的人工核验清单与常见误判。用于：提交前自审、评审他人报告、代码扫描的文档维、治理门禁红归因。"
---

# report/ 与 docs/ 文档治理审核

**定位**：审「已成文或待提交的文档是否合规」，不改口径。写文档走
[document-governance](../document-governance/SKILL.md)（流程），本 skill 只负责**核验与定级**。
口径冲突时以口径源为准，本 skill 不复述全文。

## 1. 口径源（只读，不改）

| 约束 | 权威文件 |
|---|---|
| report/ 硬性规则（一份一目录、生成器同目录、资产独占、四域 logs 豁免） | [report/AGENTS.md](../../../report/AGENTS.md) |
| 文档写入 13 条硬约束（2026-12-27 自根 AGENTS.md 迁移，2027-01-02 增补计数口径条） | [document_writing_rules.md](../../../docs/dev/document_writing_rules.md) |
| 溯源登记三处同步与实验报告验收（元信息、九章节、四维枚举、口径要求） | [report_provenance.md](../../../docs/dev/report_provenance.md) |
| 布局模板与命名（含同系列 `_rN` 轮次后缀与图戳） | [report_subdir_index.md](../../../docs/dev/report_subdir_index.md) |
| 资产归属与链接写法 | [report_asset_rules.md](../../../docs/dev/report_asset_rules.md) |
| 反模式表 | [report_antipatterns.md](../../../docs/dev/report_antipatterns.md) |
| 采集计划绑定 issue 与命名 | [plans/README.md](../../../docs/dev/plans/README.md) |
| 报告渲染与发布 | [report_artifact.md](../../../docs/dev/report_artifact.md) |

## 2. 先分流：被审对象属于哪一类

判类决定适用哪套规则，判错类会得出假红。

| 类别 | 判据 | 适用规则 |
|---|---|---|
| 正式实验报告 | `report/<topic>/<name>_<YYYYMMDD>/README.md`（路径恰 4 层，入口为 `README.md`，目录名匹配 `[a-zA-Z0-9_-]+_\d{8}`） | 元信息 10 字段、九章节、四维枚举、溯源登记、资产独占 |
| 论文草稿 | `report/papers/**` | 标明草稿状态与证据来源并引用正式报告；豁免一目录一九章节，但**仍须在 `REPORTS` 登记**（门禁照报未登记） |
| 过程日志 | `report/{beam-shaping,adaptive-optics,device-calibration,software-infra}/logs/{plans,daily,archive}/` | 豁免报告章节与溯源登记；仍查命名、路径、相对链接与数据引用；`plans/` 另查 issue 绑定 |
| 其他主题下的 logs | `report/<其他 topic>/logs/**` | 不豁免，按正式报告要求审（门禁报「日志限四域直属logs目录」） |
| 知识文档 | `docs/**` | 7 项元信息（类型、领域、状态、适用范围、最后验证日期、验证依据、替代文档）；一次性计划、草稿与过程记录禁入 |
| 报告根或主题根平铺 `.md` | `report/*.md`（非 README/AGENTS）、`report/<topic>/*.md` | 拒绝：正式报告须一份一目录 |

## 3. 机器检查（先暂存再 `--diff`）

```bash
# 0) 迁移或改链接类改动：先按路径 git add（禁 git add -A，工作树常有其他车道 WIP）
git add <本次改动的 docs/ 与 report/ 路径>

# 1) 治理门禁（--diff 读暂存区快照；--all 全库核对并把历史问题降为警告）
uv run python scripts/docs/check_governance.py --diff
uv run python scripts/docs/check_governance.py --all

# 2) 溯源同步（--check 非零退出才算红；只打印 UNREGISTERED 不算通过）
python scripts/sync_report_provenance.py --check

# 3) 溯源守卫测试与技能登记
.venv/bin/python -m pytest tests/ao_shaping/scripts/test_report_provenance.py tests/ao_shaping/docs -q
.venv/bin/python scripts/docs/check_skill_registry.py

# 3b) 索引计数（治理门禁不查首屏计数，须单独跑）
.venv/bin/python scripts/docs/check_index_count.py --check

# 4) 生成或搬运脚本的死导入（局部导入遮蔽模块级，py_compile 查不出）
uv run ruff check --select F401,F811 <改动的脚本>
```

`--diff` 的三个坑：

1. 它读**暂存区快照**。改了链接、搬了文件却没 `git add` 等于没检查，还会把已被引用的图误报成孤立图片。
2. 判定基线是 `--base`（默认 `HEAD`）。审别人的未提交改动时显式给 `--base <窗口基线>`。
3. `git add -A` 会把他方 WIP 一起暂存，一律按路径 add。

## 4. 机器已覆盖的硬项（红即拒绝）

`scripts/docs/check_governance.py` 逐项，审的时候按图索骥即可，不必手写正则。

| 检查 | 触发条件 |
|---|---|
| 临时副本或非法文件名 | 文件名命中 `final_v\d+`、`new`、`backup`、`copy`、`未命名`、`tmp`，或含 `<>:"|?*` |
| 正式报告结构 | 非 4 层、入口非 `README.md`、目录名不匹配 `<name>_<YYYYMMDD>` |
| 报告元信息 | 10 字段（类型、领域、证据类型、复现状态、实验结论、实验日期、代码版本、原始数据、冻结判据、文档状态）缺一或值为 `待填写` |
| 四维枚举 | 证据类型取实测、仿真、离线分析、文献综述、混合；复现状态取已验证、部分可复现、待验证、历史数据缺失；实验结论取达标、未达标、证据不足、不适用；文档状态取正式、已替代、历史冻结 |
| 章节 | 实验报告九章（摘要、实验目的、实验条件、实验方法、判定依据、实验结果、讨论、结论、复现）；`类型: 软件排查` 改查问题、证据、处理、验证 |
| 未登记报告 | 正式报告键不在 `scripts/_common/provenance.py::REPORTS`（新文件或本次改动为拒绝，历史条目在 `--all` 下为警告） |
| 登记文件缺失 | `REPORTS` 里的键在树中不存在 |
| 失效链接 | 新文件或本次新增的链接指向不存在的目标 |
| 跨报告图片 | 本次新增的图片链接指向 `report/` 下别的报告目录 |
| 孤立图片 | 相对 `--base` **本次新增**的 `docs/` 与 `report/` 图片没有任何文档引用；存量图片不查，`--all` 也不报 |
| 计划绑定 | **本次新增**的 `plans/` 文件名须为 `issue<编号>_<语义>_<YYYYMMDD>.md`；首屏须出现 issue 号与 GitHub、issue 或议题字样；`#0（待建）` 须在 `docs/dev/plans/issue_manifest.json` 登记；存量计划不重查 |
| 知识库禁入 | `docs/` 标题或类型含预注册、复测清单、待审、待执行、过程日志、论文草稿、采集计划、排查记录，或落在 `docs/dev/plans/` |
| 警告项 | 同名标题、含 `待填写`、写「达标」但全文无「证据」、`最后验证日期` 超 365 天 |

**`check_governance.py` 查不到、须另跑的独立门禁**：`docs/INDEX.md` 首屏「共 N 个 Markdown 文档」是手写值，治理门禁不核对它，故会静默漂移。跑 `scripts/docs/check_index_count.py --check`（CI documentation 作业已接）。权威口径是 **`git ls-files docs`（入库集合）**，不是磁盘 `rglob`：`.gitignore` 显式忽略 3 份 TestReport 设备验收报告（`docs/micro-dm/micro-dm_report.md`、`docs/slm-200/slm-200_report.md`、`docs/wfs/wfs_report.md`），`rglob` 会多算它们而得 183，入库口径为 180。**别用 `rglob` 去"修正"成 183**——2027-01-02 就是这样把口径标错的。

**机器判定范围（按 `scripts/docs/check_governance.py` 实读）**：新文件全量判；本次改动文件只判相对 `--base` **新引入**的违规，既有违规不算红；未改动的存量文档不做结构与元信息判定（`docs/` 在 `--all` 下给「历史知识文档元信息待复核」警告，`report/` 的存量未登记与历史失效引用在 `--all` 下也只给警告）。因此存量的报告结构、图片引用与计划文件必须走第 5 节人工核验，不能指望门禁兜底。

## 5. 机器查不到、必须人工核验的项

按口径与证据逐条过，任何一条不成立都要写进审核结论。

1. **结论唯一来源**：同一实验结论是否只有一份正式报告，其他文档是引用而非复述数值。
2. **实测、仿真与模型预测分开**：仿真结果不得写成实测，混合证据须逐段标注来源。
3. **单位与分母**：指标带单位；效率与能量占比写明分母和积分区域；跨曝光比较写明归一化方法。
4. **冻结判据不被事后放宽**：报告阈值与预注册或采集脚本不一致时，并列写明两种口径并保留原判定，不得按有利口径改写（例如串扰上限预注册 2%、脚本 5%）。
5. **诊断值与验收值并列**：扣台基、扣零级等诊断口径不能替换冻结验收值，不构成翻案。
6. **负结果保留**：失败实验、被推翻的假设、判不成立的结论都要留，不得删除有效证据、扩大豁免范围或隐藏失效引用。
7. **替代关系**：修订历史冻结结论时写明替代关系，不得静默修改。
8. **复现限制如实写**：未提交代码、缺失数据、未核实依赖与 gitignored 原始帧都要写明；手写报告用 `HANDWRITTEN`，不得虚构复现命令。
9. **资产独占**：一张图只属于一份报告，跨报告复用靠复制而不建 `shared/`；派生图写回源图目录；`report/` 根不留孤儿 CSV、JSON、PNG。
10. **链接写法**：同目录资产写 `figures/x.png`（不带 `../`），他目录写 `../<子目录>/x.md`；仓库根相对路径只出现在散文反引号里，不进 Markdown 链接。
11. **图戳**：同系列多份报告的逐组图带日期（必要时加 `_rN`）戳，否则互相覆盖；只想换图用生成器 `--figures-only`，不重生成正文。
12. **日志不单独支撑结论**：`logs/` 下的记录不能作为现行结论的唯一依据；实验资产里的 `.log` 归原报告。
13. **溯源块不手改**：溯源头由 `sync_report_provenance.py` 生成，手改会被覆盖且下次 `--check` 报漂移。
14. **无版本含义副本**：`final_v2`、`new`、`backup`、`copy` 一律拒绝，历史版本交给 Git。
15. **语言与洁净度**：正式文档用简体中文，清理数字与英文前后的无意义空格，不写内部会话代号、临时编号与无关实施过程。

## 6. 审核结论三档

| 档 | 判据 | 处置 |
|---|---|---|
| 拒绝 | 门禁报拒绝、`sync --check` 非零、溯源守卫红，或第 5 节涉及证据真实性、冻结判据、结论唯一来源的违反；新文件或本次新增的链接解析不到目标（即使目标在全仓别处存在） | 修复后重跑，不提交 |
| 警告 | 机器警告项，或第 5 节中口径表述不清但证据未失真 | 逐条说明是否复核过，不阻塞提交 |
| 信息 | 历史存量债、已知长期漂移（`--all` 下的历史警告） | 只记录，不改不建 issue |

两种情形不擅自改：计数口径无法确定（如索引 header 与实测差 1 且口径不唯一）；权威落点属结构决策（守卫该指新宿主还是旧文件回填）。这两类列待定呈报，改错口径比差 1 更糟。

## 7. 常见误判

- **只打印 `UNREGISTERED` 就判通过**：以 `--check` 非零退出为准。
- **把 `--all` 的历史警告当本轮回归**：历史报告未登记在 `--all` 下是警告，只有新文件或本次改动才是拒绝。
- **把 logs 当正式报告要求九章节**：四域直属 `logs/` 豁免章节与溯源，其他主题下的 `logs/` 不豁免。
- **把目录错位降成信息级**：门禁只按相对链接解析出的路径判定，不做全仓搜索；新文件或本次新增的链接解析不到目标一律报「失效链接」拒绝，即使目标搬到了别处也必须改链接，只有 `--all` 下的历史失效引用才是警告。
- **把 `report/README.md` 当手工文件改**：它由 `sync_report_provenance.py` 生成，改了会被覆盖。
- **审计时顺手 `git add -A`**：工作树常有其他车道 WIP，一律按路径暂存。
- **本地 ruff 版本与 CI 钉版不一致**：结论以 CI 为准，RUF100 等版本敏感规则本地多报不算回归。
