# 文档体系重组总方案（docs/dev / report / logs / skills）

> 状态：**待批准执行**。本文件只描述「怎么搬、搬到哪、搬完怎么让门禁不红」，
> 不授权任何 `git mv`。所有文件移动在用户对本方案点头后，按 §7 的阶段执行。
> 决策依据（用户 2026-12-06 选定）：
> 1. GitHub 凭据失效 → 本轮**不创建真实 issue**，改为「计划文档 + `issue_manifest.json` + 推送脚本」三件套（见 §3）。
> 2. report/ 采取**激进重组**：流水账搬入 `docs/logs/`，并同步重写 provenance / 生成脚本 / 索引（见 §5）。
> 3. logs 落在**可跟踪路径** `docs/logs/`（根 `logs*` 仍保持忽略，见 §4）。
> 4. 本轮只交付**方案 + 非破坏性脚手架**，大搬迁待 OK（见 §7）。

---

## 1. 目标结构（端到态）

```
docs/dev/
├── plans/            # 数据采集计划：每份必须绑定一个 GitHub issue（采集目的）
│   ├── _TEMPLATE.md  # 计划模板（含 issue 头）
│   ├── issue_manifest.json   # 机器可读：待建/已建 issue 清单，供推送脚本读取
│   └── <issue##>_<语义名>_<YYYYMMDD>.md   # 具体采集/复测计划
├── <工程规范>.md      # 规范/纪律/指南类，留在 docs/dev（见 §2 表 B）
└── reorg_plan_20261206.md   # 本文

docs/logs/            # 流水账 / 当日记录（按领域），纳入 git 跟踪
├── INDEX.md
├── adaptive-optics/  # 自适应：闭环、SPGD、波前、DM
├── beam-shaping/     # 整形：Zernike / GS / MIL / transfer
├── device-calibration/  # 设备标定：SLM / CCD / 相机 / WFS / 驱动
└── software-infra/   # 软件与基础设施：CI / 性能 / 重构 / 仿真后端

docs/<domain>/        # 论文级方法学（见 §6）：口径 / 判据 / 方法总结

libs/skills/          # 多次验证的成功/失败经验 → 可照做的 SKILL.md（见 §6）
report/               # 实验结论唯一事实源：仅留分析/结论报告（见 §5）
```

> **边界**：`docs/`＝设备/方法说明，不放实验结论；`report/`＝实验结论唯一事实源；
> `docs/logs/`＝过程流水账（谁、何时、做了什么、占没占设备），不承重结论。

---

## 2. docs/dev/ 逐文件去向（77 个 .md + call_graph_wiki/）

### 表 A —— 当日流水账 → `docs/logs/`（按领域）

`agent_notes_*` 是按日叙述的流水账，按当日**主线领域**归档；跨域的日子拆到主线域，
正文保留指向其它域子文件的链接。18 个文件：

| 文件 | 主线领域（→ docs/logs/<domain>/） | 备注 |
|---|---|---|
| agent_notes_20261103 / 1105 / 1106 / 1108 | adaptive-optics | 早期闭环/WFS |
| agent_notes_20261115 / 1116 / 1117 / 1118 | beam-shaping | Zernike/GS/MIL |
| agent_notes_20261119 | device-calibration | #238 灰度/串扰 + #247 几何（跨域，正文留链） |
| agent_notes_20261120 / 1121 / 1122 / 1123 | beam-shaping | #247 采集为主 |
| agent_notes_20261127 | beam-shaping | beam quality 整形降本 |
| agent_notes_20261128 / 1129 | beam-shaping | 闭环离线 + 整形口径 |
| agent_notes_20261203 / 1204 | software-infra | 离线优化/工作树整理为主 |

> 归档后，根 [AGENTS.md](../../AGENTS.md)「当日注意事项」改指 `docs/logs/INDEX.md`
> 的「最新」条目；`agent_notes_*.md` 不再平铺在 docs/dev。

### 表 B —— 工程规范 / 纪律 / 指南：留在 docs/dev（不动）

`agent_reference_index, agent_rules, ci_testing, coding_conventions,
continuous_shaping_contract_20261128, cuda_native_libs, dual_spot_fsm_logging,
engineering_discipline, entry_points, extension_guide, hardware_discipline,
hw_capture_script_inventory_20261124, knowledge_graph_rules, module_inventory,
project_structure, report_antipatterns, report_artifact, report_asset_rules,
report_provenance, report_subdir_index, scripts_conventions, shared_worktree_git_playbook,
zernike_usage, call_graph_wiki/`。

> **实测功能约束（非仅文档引用）**：`module_inventory`（`test_sim_library_split.py:23` 读）、
> `agent_reference_index`（`test_conventions.py:5273` 读）、`call_graph_wiki/`（`scripts/call_graph/*` 写入）
> —— 这三者**搬走会崩测试/生成**，务必留守。其余为长期规范，搬动断链无收益。

理由：这些是**长期规范**，被 README/AGENTS/`test_conventions.py`/CI 直接引用，搬动即断链，
无收益。**仅 `report_*` 四件套的措辞在 §5 之后更新一句「流水账在 docs/logs/」。**

### 表 C —— 数据采集计划 / 预注册 / 复测清单 → `docs/dev/plans/`（绑定 issue）

这些是**面向下一次采集**的预注册与执行清单，符合「采集计划」定义。归档到 `plans/`，
每份头部绑定 issue（已有 issue 的用真实号，新立项的走 §3 manifest）。命名
`<issue##>_<语义>_<YYYYMMDD>.md`（无单一 issue 的用 `issue000_` 占位，待 manifest 落实）：

| 现文件 | 目标 plans/ 名（拟） | 绑定 issue（现文已引用） |
|---|---|---|
| hw_window_20261119_preregistration / _execution_checklist | `issue247_hw_window_20261119.md` | #247 |
| hw_window_20261120b_issue247_238_results | → 结果属 report/，非计划 | #247 #238（移 report，见 §5） |
| hw_window_20261121b_issue247_prereg | `issue247_hw_window_20261121b.md` | #247 |
| hw_window_20261123_attribution_prereg | `issue247_direction_gate_attribution_20261123.md` | #247 |
| hw_window_20261123_efficiency_match_prereg | `issue000_efficiency_match_20261123.md` | **multi** 文内引 #234/#236/#238（非 254）→ 需确认目的 issue |
| hw_window_20261123_issue247_waveform_attribution_prereg | `issue247_waveform_attribution_20261123.md` | #247 |
| hw_window_20261123_issue247_waveform_prereg | `issue247_waveform_20261123.md` | #247 |
| hw_window_20261124_issue247_cross_session_prereg | `issue247_cross_session_20261124.md` | #247 |
| hw_window_20261128_panel_state_dump_prereg | `issue000_panel_state_dump_20261128.md` | **multi** 文内引 #235/#238/#247（非 35）→ 需确认目的 issue |
| hw_window_20261130_direction_freeze_prereg | `issue247_direction_freeze_20261130.md` | #247 |
| efficiency_match_offaxis_prereg_20261127 | `issue000_offaxis_prereg_20261127.md` | **none**（文内无 issue 引用）→ 需新建 |
| s1e_postfix_prereg_20261126 / s1f_jitter_attribution_prereg_20261127 | `issue247_s1e_s1f_prereg_*` | **确认 #247**（文内引 #247，非 235） |
| transfer_geometry_adaptation_prereg_20261124 / transfer_psf_adaptation_prereg_20261124 / transfer_multishape_acceptance_prereg_20261128 / transfer_strength_gate_preregistration_20261119 | `issue000_transfer_*` | **none**（四份文内均无 issue 引用）→ 需新建 |
| pupil_b_rerun_checklist / retest / shortloop_checklist_20261203 | `issue000_pupil_b_*_20261203.md` | **none**（文内无 issue 引用）→ 需新建 |
| train_split_capture_checklist_20261203 | `issue000_train_split_capture_20261203.md` | **none**（文内无 issue 引用）→ 需新建 |
| next_experiment_plan_20261203 / 20261204 | `plans/ROADMAP.md`（滚动计划，见 §3.4） | 多 issue |

> **拆分原则**：预注册/清单（**采什么、判据、门禁**）＝计划 → plans/。
> 同一窗口跑完后的**结果/归因/裁定**＝实验结论 → report/（§5），不留在 plans/。

### 表 D —— 结果 / 归因 / 裁定 / 口径：→ report/ 或论文级 docs/（见 §5、§6）

| 文件 | 去向 | 类型 |
|---|---|---|
| hw_window_20261120b_issue247_238_results | report/shape_trials/...（§5） | 结果 |
| issue238_issue247_capture_scripts_20261120 | docs/dev/plans/ 附注 或 report 复现节 | 脚本入口 |
| issue_validity_verdict_20261119 / 20261127 | docs/logs/beam-shaping/ 或 report（裁定） | 裁定 |
| offline_analysis_20261130_summary / open_issue_offline_followup_20261119 | docs/logs/ + 计划回填 | 复核 |
| closed_loop_offline_analysis_20261128 / closed_loop_r02_regression_attribution_20261128 | report/（闭环归因结论） | 分析 |
| historical_measured_shape_metrics_reanalysis_20261119 / refit_acceleration_profile_20261128 / capture_timing_compression_20261203 / train_split_forward_model_refit_20261203 | report/（分析结论） | 分析 |
| frame_stability_criterion_frozen_20261203 / unified_shaping_measurement_standard_20261201 | **docs/ 论文级方法学**（§6） | 标准 |
| two_pi_grayscale_source_decision_20261119 | docs/slm/（决策记录，已被 agent_rules 引用） | 决策 |
| roadmap_multimodal_xai_20261130 | docs/dev/ROADMAP 或 docs/ | 规划 |
| gige_soft_trigger_bandwidth | **建议留 docs/dev** 作方法文档（实测无代码读它，可自由处置）；**新建** skill 引用之（§6/§8） | 经验 |
| todo_archive.md（151 KB 工程账本） | 保留 docs/dev/（`test_conventions.py:2282` 注释把它当「在飞账本」基线；AGENTS/计划多处指向）；仅加索引 | 归档 |

> **不动红线**：`two_pi_grayscale_source_decision`、`todo_archive`、`module_inventory`、
> `agent_reference_index` 被 `AGENTS.md`/`agent_rules.md`/`test_conventions.py` 硬引用，
> 若移动必须同步改引用处（见 §5.3 同步清单）。

---

## 3. 「采集计划必绑 issue」落地（无凭据方案）

### 3.1 issue_manifest.json（单一真源）
`docs/dev/plans/issue_manifest.json` 共 **24 条**（**21 数据采集计划 + 3 探索项**），issue 号一律
经 `grep '#NNN' 源文件` 实测得出（非按文件名猜）。数据采集类分三种 `binding`：
**confirmed 11**（收敛到 #247 等已存在 issue，`created:true`）／**none 10**（文内没提目的 issue → 真正要新建）／
**multi 0**（原 2 条已据源文件定性：`panel_state_dump` 源 H1 自声明 `Issue #247`→confirmed；`efficiency_match` 所引
#234/#236/#238 经核为文内『不改/不发布』排除项→其 ηs↔ηd 目的无专属 issue→none）。探索类 **exploration 3**（`file:null`、`kind:exploration`，
源自 roadmap P1-P5 与 forward_model_review 未采纳建议；只建 `exploration` 标签 issue、**不搬入 plans/**，
故 plan_reorg_moves.sh 自动排除）。

```jsonc
{
  "plans": [
    {
      "file": "issue247_direction_freeze_20261130.md",
      "src": "docs/dev/hw_window_20261130_direction_freeze_prereg.md", // 迁移来源（可追溯）
      "binding": "confirmed",          // confirmed | multi | none
      "issue": 247,                    // 0 = 待建
      "cites": [233,234,236,238,247],  // 源文件里实测到的全部 #NNN
      "title": "#247 W1130 按窗口冻结方向采集",
      "labels": ["data-collection"],
      "created": true
    }
  ]
}
```

### 3.2 计划模板头（每份计划第一屏）
`docs/dev/plans/_TEMPLATE.md` 强制每份计划头部有：

```markdown
> **GitHub issue**: #<n>（<title>） — 本计划服务该 issue 的采集目的。
> **采集目的**：一句话说明这轮数据要回答什么科学/工程问题。
> **门禁**：判据在采集前冻结；不因报告落地而关闭 issue。
```

### 3.3 推送脚本 `scripts/docs/create_plan_issues.sh`
读取 manifest：
- **只对 `binding=="none"` 自动 `gh issue create`**（文内无 issue，确属新立项），回填真实号 +
  `created:true` 写回 manifest 与计划头。
- **`binding=="multi"` 只列出不创建**（避免为已有 issue 的工作重复建号），由人工挑目的 issue 后手动绑定。
- 默认 dry-run，`--execute` 才动手；**幂等**：已 `created` 跳过。凭据恢复后由用户执行一次（本轮不运行）。
实测（本轮 dry-run）：待新建 13（none 10 采集 + exploration 3 探索）、confirmed 11 已绑（含原 2 multi 据源文件定性）、multi 0。

### 3.4 滚动计划 ROADMAP
`next_experiment_plan_*.md` 是「滚动 TODO + issue 同步」，不是单次采集计划。
归 `docs/dev/plans/ROADMAP.md`（滚动），保留其 §1 issue 同步纪律；不再按日堆积新文件。

### 3.5 探索型 → issue（非采集）
「不是采集任务而是探索」的条目（决定要不要做、不是这轮就采）→ 在 manifest 里标
`"kind":"exploration"`、`"binding":"exploration"`、`"file":null`，推送脚本建 issue 时打
`exploration` 标签、正文写「目的：决定要不要做」，**不生成 plans/ 正文、不搬源文档**。
**本轮已登记 3 条**（实测源文件，非虚构）：roadmap P1-P3 多模态统一表征/sim2real、
roadmap P4-P5 因果归因可解释决策、forward_model_review 未采纳的低维校正+残差 MLP。
`create_plan_issues.sh` 对 `binding in {none, exploration}` 建号，`plan_reorg_moves.sh` 自动排除 exploration。

---

## 4. logs 跟踪路径（gitignore）

根 `.gitignore` 的 `logs*`（无前导斜杠）匹配**任意层级**名为 `logs*` 的目录，
`docs/logs/` 与 `report/logs/` 都会被吞（已用 `git check-ignore` 验证）。
方案：落在 `docs/logs/` 并加**精确反忽略**（只放行 docs/logs，根 logs/ 仍忽略）：

```gitignore
# docs/logs = 过程流水账，需纳入版本；根 logs/ 仍是临时产物
!docs/logs/
!docs/logs/**
```

验证（已实测）：`docs/logs/ao/x.md → tracked`，`logs/x.md → IGNORED`。
图片/动画可留在 `docs/logs/`（md 为主，二进制是否入库见 §7 阶段说明）。

---

## 5. report/ 重组（**经实测更正：report/ 不是流水账堆，几乎无须搬动**）

> ⚠️ **实测推翻原假设**（2026-12-06 `comm`+抽样阅读，非 agent 转述）：
> report/ 339 个 md 中 **339 个有 provenance 键**，仅 **4 个无键**
> ——其中 2 个是 `report/AGENTS.md`、`report/README.md`（元文件，须留），
> 另 2 个是 `run6/run7_analysis_v2.md`（**已存在的 provenance 漂移**，是「该登记却漏登记」的
> 结论报告，**应补登记、不是搬走**）。抽样读 `*_live_*`（如 `model_in_loop_live_20261013.md`）
> 证实其为**带研究问题/判据/结论边界的登记结论报告**，虽名带 live、正文「按采集时间追加」，
> **本质是结论非流水账**。
> **真正的流水账是 `docs/dev/agent_notes_*.md`（阶段 A）**，不在 report/。

### 5.1 结论：report/ 维持「结论唯一事实源」定位，**默认整体不动**
- report/ 已 100% 由 provenance 锚定 → 它就是设计上的**结论语料库**，不是流水账堆。
- 搬 report/ 任何**已登记**文件都要触发 §5.2 全链 provenance 重写（343 键 + 生成脚本路径 + CI），
  **收益≈0、CI 风险高** → **不做 bulk report→logs 搬迁**。
- report/ 内**唯一**值得做的两件小事（都不是「搬走」）：
  1. **补登记** `run6/run7_analysis_v2.md`（修既有的 provenance 漂移，使 `--check` 转绿）。
  2. （可选）个别报告里「按采集时间追加」的纯过程段，**就地拆**到同名 `docs/logs/` 文件并互链；
     属精修、非批量，按需逐份、且**只动该报告、不动 provenance 键**（正文内链而已）。

### 5.2 provenance 重写运行手册（**每移动一个 report 内文件必做**）
报告一旦换路径，三处同步（缺一即 `--check` 红）：
1. `scripts/_common/provenance.py::REPORTS`：键改新路径，`script`/`extra_scripts` 校准。
2. `tests/ao_shaping/scripts/test_report_provenance.py::_PREEXISTING_BROKEN`：键跟改。
3. 生成脚本写死的 `REPORT_KEY`/`OUT_DIR`/`FIG_DIR` 常量改新目录。
随后：`python scripts/sync_report_provenance.py`（重生成溯源头 + `report/README.md` 索引）→
`python scripts/sync_report_provenance.py --check` →
`python -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q`。

### 5.3 移动后必须回改的引用点（跨仓）
- `tests/ao_shaping/test_conventions.py`：`_HISTORICAL_DOCS=["report/","docs/dev/"]` 与硬编码
  报告路径（如 3120–3138 行的 `report/...` 标题锚点表）——搬走的报告要删/改条目。
- `docs/dev/report_*.md`：补一句「按日流水账在 `docs/logs/`」（report/ 本体不动，实测无流水账可搬，见 §5）。
- 根 `README.md` / `AGENTS.md` / `docs/INDEX.md`：新增 docs/logs、docs/dev/plans 入口。
- **实测（递归-free，`_LIVE_DOCS` 语义）**：搬到 docs/logs/plans 的文件，跨仓**唯一**被
  CI-scanned LIVE 文档入链的是 `AGENTS.md:28`（链 `agent_notes_20261129`）→ 阶段 A 须与 `git mv`
  **同提交**改指 `docs/logs/`，否则 `test_relative_links_in_live_docs_point_at_tracked_paths` 红；
  `docs/dev/**` 内的互链属 `_HISTORICAL_DOCS`（不扫描），可择机批量改，非阻塞。
- **78 个 .py 文件提到 `docs/dev/`**（多数是注释/散文）；**功能性**读写的是少数：
  `scripts/call_graph/build_module_graph.py:30-31` 与 `build_call_graph.py:394` **写入**
  `docs/dev/call_graph_wiki/raw/assets/`、`tests/ao_shaping/algorithm/test_sim_library_split.py:23`
  **读** `docs/dev/module_inventory.md`。→ `call_graph_wiki/` 与 `module_inventory.md` **必须留守**
  （§2 表 B 正确保留，理由据此更正为「功能读写」而非「文档引用」）。
  表 C/D 里若某文件被搬，先 `grep -rn "docs/dev/<name>" scripts/ tests/` 全量改引用。

### 5.4 规模与风险
- report/ 2142 个跟踪文件、339 个 md、**339 个 provenance 键（即 100% 已登记）**、4 个无键（2 元文件 + 2 漂移结论）。
- **实测结论：report/ 无可批量搬迁的流水账**——它是 provenance 锚定的结论语料库。
- 阶段 3 因此**缩为两件小事**：补登记 `run6/run7` 漂移 + 个别报告内过程段就地拆分互链；**不做 bulk move、不触 343 键**。
- 15 个共享 worktree：**禁止 `git add -A`**；逐路径 `git add` + `git commit -F -- <paths>` 同轮收口
  （见 [shared_worktree_git_playbook.md](shared_worktree_git_playbook.md) §5）。

---

## 6. 经验→skills（libs/skills）+ 论文级 docs

### 6.1 从流水账/报告里**反复验证**的成功/失败经验 → SKILL.md
候选（每条须满足「多次独立验证」，单次成功不入 skill）：

| 新 skill | 来源证据 | 核心可照做经验 |
|---|---|---|
| `gige-frame-drop-triage` | `gige_soft_trigger_bandwidth.md`（留 docs/dev 作方法文档；实测无代码读它）+ 多次 `INCOMPLETE` 丢帧处理 | 带宽预算、分级应对、丢帧判据 |
| `slm-open-close-safety` | `hardware_discipline.md`（背对背 <200 s 假死、-10002 判据） | 持锁空等 210 s、断电恢复步骤、判据旁证 |
| `ao-offline-replay-gates` | frame_stability_frozen（σ_floor/T_effect/bootstrap 冻结判据） | 离线回放 + 冻结门禁 + 三段式验收 |
| `shaping-measurement-discipline`（新，**已写正文**） | unified_shaping_measurement_standard §6/§8 反复验证结论 | 三分母不互换、n_eff≠秩、center_padded、1023/993、取代关系台账（42.1% 取代 19.7/10.2） |

> 每个 SKILL.md 走现有格式（frontmatter name/version/description + 「硬性纪律 / 口径 /
> 命令」三段），参照 [ao-diffraction-efficiency/SKILL.md](../../libs/skills/ao-diffraction-efficiency/SKILL.md)。
> **本轮已完成**：6 个 skill 正文（从已读证据提炼，非骨架），见 §9。
> 仍待后续：从更多 report/ 流水账里挖「反复验证」经验再扩 skill（阶段 5）。

### 6.2 论文级 docs（标准 / 判据 / 方法学）
把「冻结判据 / 统一口径 / 方法总结」写成论文标准（**问题—口径定义—方法—可复现命令—
局限—参考**）：

| 目标 docs 文件 | 来源 |
|---|---|
| `docs/beam_shaping/unified_measurement_standard.md` | `unified_shaping_measurement_standard_20261201.md` |
| `docs/beam_shaping/frame_stability_criterion.md` | `frame_stability_criterion_frozen_20261203.md` |
| `docs/dev/ROADMAP_multimodal_xai.md` | `roadmap_multimodal_xai_20261130.md` |

> docs 是**口径与方法学**（可长期引用），报告是**某一天的测量值**。两者互链不互抄。

---

## 7. 分阶段执行（每阶段独立可回滚，全绿才进下一阶段）

- **阶段 0（本轮，已完成/进行中）**：本文 + 脚手架（plans 模板/manifest/推送脚本、
  docs/logs 骨架、skills 骨架、docs 论文骨架、.gitignore 反忽略、索引入口）。**零 git mv**。
- **阶段 1（待 OK）**：`agent_notes_*` → `docs/logs/<domain>/`（纯流水账，无 provenance）。
  门禁：`pytest tests/ao_shaping/test_conventions.py`（改 `_HISTORICAL_DOCS`/硬编码引用）+ 术语门禁。
- **阶段 2**：docs/dev 预注册/清单 → `docs/dev/plans/`（绑定 issue），生成脚本 `docs/dev/<file>`
  引用全量改。门禁：`grep` 无残留断链 + pytest conventions。
- **阶段 3（实测后大幅缩水）**：report/ **无批量流水账可搬**（339/339 已 provenance 登记，§5）。
  仅剩两件小事：① **补登记** `run6/run7_analysis_v2.md`（修既有 `--check` 漂移，使其转绿）；
  ② 可选：个别报告内「按采集时间追加」的过程段**就地**拆到同名 `docs/logs/` 并互链（不动 provenance 键）。
  门禁：`sync_report_provenance.py --check` 绿（补登记后由红转绿）。
- **阶段 4（默认取消）**：原「结论报告并目录 → provenance 三处同步」——实测无此需要，**除非将来确有新报告换目录**才启用 §5.2 手册。
- **阶段 5**：提炼 skills 正文 + 写论文级 docs；`graphify update .`。
- **阶段 6**：凭据恢复后用户跑 `scripts/docs/create_plan_issues.sh` 建 issue、回填号。

> 每阶段一条提交，逐路径 add，提交后 `git diff --cached --name-only` 应只剩本车道条目。

---

## 8. 承重耦合与门禁红线（均为本机 grep 实测，非 agent 转述）

> ⚠️ 诚实更正：本节早先版本曾引用「清点 agent」给出的若干数字（991 脚本、
> `data_debug_cleanup.py:176` agent_notes glob、gige 被 3 测试读、`ci.yml:63` provenance、
> 各域 140/54/39 文件数）。那两个 explore agent 实际**超时失败、未返回任何数据**，上述数字系
> 误述，已用直接 `grep`/`find`/`git ls-files` 逐条核实并更正如下。**只信下表。**

| 承重引用 | 实测 | 性质 | 搬迁处置 |
|---|---|---|---|
| `tests/ao_shaping/test_conventions.py:5266,5273` | `AGENT_REF_INDEX=docs/dev/agent_reference_index.md` 后 `read_text()` | **运行时真读** | `agent_reference_index.md` **必须留在 docs/dev**（§2 不动红线，有据） |
| `test_report_provenance.py` + `scripts/sync_report_provenance.py` | provenance 键 = 精确 `report/...` 路径，共 **343** 键 / **339** md | 门禁（经 pytest 跑 `--check`，非 ci.yml 直调；`ci.yml:63` 实为 `check_module_size`） | 搬/改名任何**已登记**报告 = 必须重键（§5.2 三处同步） |
| `report/` 内 `.py` 文件 | 实测 **11 个**（非 991）；其中写报告输出目录者路径多相对 `report/` | 运行时 | 搬**已登记报告**时随键改 `command` 串内嵌的 `report/...`；脚本自身多数不受影响 |
| `docs/dev/agent_notes_*` 文本引用 | 出现在 `data_debug_cleanup.py:78-84`（**注释/证据串，非 glob**）、`scripts/slm/pilot_multishape_acceptance_live_20261128.py:444`（`print` 提示串）、`test_conventions.py` 注释、`slm_mil_transfer_methodology.md` | **散文/打印**，**不会崩** | 搬 agent_notes 后**为正确性**更新这些文本指向 `docs/logs/`；无功能破坏 |

**据此定 §5/§6 口径（修正版）**：

1. **agent_notes 搬迁（阶段 1）不触功能 glob**（清理脚本只在注释里提它，运行时只 `rglob` data 目录）；
   但需把上面三处文本引用改指 `docs/logs/`，避免文档误导。`agent_reference_index.md` 才是要**留守**的硬约束。
2. **report/ 搬迁成本来自 343 条精确路径键**，不是脚本数。优先搬**无 provenance 键**的纯按日叙述 md
   （搬走 provenance 改动 = 0）；已登记报告尽量原地不动，必要时严格走 §5.2 三步同步。
3. gige 文档：实测**无任何代码/测试读它**，可自由处置；仍建议留 `docs/dev` 作方法文档，skill 仅引用。

### 8.1 report/ 实测规模（`find` + `comm` 直数，推翻「report 满是流水账」假设）
- 全 report/ 跟踪文件 **2142**、md **339**、`.py` **11**。provenance `REPORTS` 原行 **343** 条 /
  去重 `.md` 目标 **339**（差额是键指向非 md 或已不存在路径）。
- `comm all_md − provenance_keys` 实测：**仅 4 个 report md 无 provenance 键**——
  `report/AGENTS.md`、`report/README.md`（元文件，留）+ `run6/run7_analysis_v2.md`（既有漂移，应**补登记**非搬走）。
- 即 **339/339 内容型报告全部 provenance 锚定**；抽样读 `model_in_loop_live_*` 证实为带研究问题/
  判据/结论边界的**登记结论报告**（名带 live ≠ 流水账）。
- **更正结论**：report/ **没有可批量搬迁的按日流水账**；「流水账集中到 logs」的真实落点是
  `docs/dev/agent_notes_*`（阶段 A），**不在 report/**。阶段 3 缩为「补登记 + 可选就地拆段」两件小事。
- 按顶层目录 md 数（实测降序，领域为本人判断）：`shape_trials/` **208**（105 系列，皆登记结论）>
  `slm/` 34 > `turbulence_shaping/` 18 > `benchmarks/` 15 > 其余各 ≤5。

---

## 9. 本轮脚手架清单（已创建，非破坏）

- `docs/dev/reorg_plan_20261206.md`（本文）
- `docs/dev/plans/_TEMPLATE.md`、`docs/dev/plans/README.md`、`docs/dev/plans/issue_manifest.json`
- `scripts/docs/create_plan_issues.sh`（gh 推送，待凭据）
- `docs/logs/INDEX.md` + `docs/logs/{adaptive-optics,beam-shaping,device-calibration,software-infra}/README.md`
- `.gitignore`：新增 `!docs/logs/`、`!docs/logs/**`
- `libs/skills/{gige-frame-drop-triage,slm-open-close-safety,ao-offline-replay-gates,shaping-measurement-discipline,shared-worktree-git-safety,claim-statistics-discipline}/SKILL.md`（**6 个正文已成稿**，从已读证据提炼）
- `docs/beam_shaping/frame_stability_criterion.md`（**论文标准成稿**：问题—定义—判据—方法—可复现—局限—参考）
- `docs/beam_shaping/unified_measurement_standard.md`（**论文标准成稿**：问题—定义—三段式—可复现—取代台账—局限—参考）。
  与登记原件 `docs/dev/unified_shaping_measurement_standard_20261201.md` **体裁不同**：
  本文是可引用方法学，原件是带 HEAD 行号的 I1–I19 逐条归属记录（不可回改的工作登记），互链不互抄。

> 以上均为**新增文件**，不改不删现有文件、不动 provenance、不搬 report/agent_notes。
> 用户 OK 后进入阶段 1+。

### 9.1 提交纪律（本脚手架自带的一个门禁耦合，实测发现）
`test_conventions.py` 的 `test_relative_links_in_live_docs_point_at_tracked_paths` 与
`test_quoted_source_paths_in_live_text_exist_in_the_git_index` 只扫 **LIVE 文档**
（`README.md`/`AGENTS.md`/`docs/*.md` 顶层，**不含** `docs/dev/`、`libs/`、嵌套 `docs/logs/`）。
本轮我编辑了 `AGENTS.md` 与 `docs/INDEX.md`（二者是 LIVE），新增链接指向 `docs/logs/`、`docs/dev/plans/`
等**当前未跟踪**文件。**结论**：这些新文件必须与两处 LIVE 文档编辑**同一提交 `git add`**，
否则上述两个门禁在 CI 上因「链接指向未跟踪路径」而红（已用 `git add -n docs/logs/...` 确认目标可跟踪、
已确认无链接指向被忽略的根 `logs/`、`libs/skills/**` 不在 LIVE 扫描范围故 skill 正文不受此门禁约束）。
