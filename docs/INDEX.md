# AO-Shaping 文档总索引

> 本文件是 `docs/` 的**入口索引**：按主题分域，每个文件一句话说明"这里能查到什么"。
> 共 180 个 Markdown 文档（2027-01-02 复核：**口径是 git 跟踪的 `docs/**/*.md`**，即 `git ls-files 'docs/**/*.md' 'docs/*.md'`，而非磁盘 `rglob`——`.gitignore` 显式忽略 3 份 TestReport 生成的设备验收报告（`micro-dm/micro-dm_report.md`、`slm-200/slm-200_report.md`、`wfs/wfs_report.md`），`rglob` 会扫到它们而得 183，本索引不登记不入库的机器本地产物，故取 180；已扣掉迁往 `report/<domain>/logs/{daily,plans,archive}/` 的流水账，见文末「流水账（迁出）」；`5002e934` 把帧稳定性冻结判据与持续整形契约两份归档到 `report/beam-shaping/logs/archive/` 后本树由 182 减为 180）。本轮同时清掉 6 条指向已迁出文件的失效行（`issues_report`、`自适应 SPGD`、`相差光路多方案`、`scripts_functional_classification`、`scripts_issue_body`、`dev/todo_archive`），迁出件改在 `report/software-infra/logs/daily/` 与 `report/beam-shaping/logs/daily/` 检索。历史盘点口径：2026-10-23 首版盘点，10-26 重钉 `spgd-square` 幽灵页删除后 147→146、补 `scripts/` 功能分类两份分析文档后 146→149；2026-10-29 = 157；2026-10-30 新增 `multishape_campaign_ui` SRS/用户手册与 `streamlit_theme` 后 157→160；2026-11-29 = 246（含此后迁出的流水账）；2026-12-25 复核记 184（此后流水账继续迁出，已低于该值）。新文档请在本索引登记后再提交。
>
> 阅读路径建议：
> 1. 第一次接触仓库 → `dev/call_graph_wiki/index.md`（调用图 + 逐函数手册，含全局调用图/类图）
> 2. 要跑某条命令 → 本索引 `dm/` `wfs/` `slm/` 对应命令页（每条命令"1. 这条命令做什么"开头）
> 3. 要改代码 → `dev/coding_conventions.md` + `call_graph_wiki` 相关函数页
> 4. 硬件/驱动细节 → `drivers_architecture.md` + 各品牌目录（`daheng/` `miicam/` `thorlab-wfs/` `slm-200/`）
> 5. 过程流水账（按日记录 / 采集计划）→ `../report/<domain>/logs/`（本索引只列入口，见文末「流水账（迁出）」）

## 根目录 — 架构与总览

| 文档 | 说明 |
|---|---|
| [光束整形架构与代码维护](shaping_architecture.md) | 桌面与命令行入口、帧门禁、迁移轮次、离轴与仿真边界、脚本复现依赖 |
| `architecture.md` | `ao_shaping.model` 光场数据类模型（PhaseMap/ComplexField/OPD 等，像素间距+波长+来源元数据） |
| `drivers_architecture.md` | `drivers/` 硬件抽象层设计：多品牌设备接入 + 虚拟仿真环境 |
| `diagrams/ao_shaping_architecture.drawio` | 当前架构总览图：①入口 → ②运行器 → ③策略 → ④a算法/④b设备 → ⑤数据与工具，右侧 2f-Fourier 实验光路与指标闭环；同目录 `.yaml` 为可再生成的源，`.png`/`.svg` 为导出 |
| `diagrams/ao_shaping_target_architecture.drawio` | 远期目标架构图：在当前骨架上扩展「认知与可解释决策 / 统一表征 / 泛化与持续学习」三层与人机环境闭环；同目录 `.yaml`/`.png`/`.svg` |
| [整形路线与模型结构汇总（2026-11-20 至 12-04 速度探索，过程记录）](../report/beam-shaping/logs/daily/shaping_route_model_report_20261212.md) | 历史过程记录：路线、模型分层、同口径速度表、未决问题；配图与源图随记录同目录存放，公认定量口径见[整形测量现行标准](beam_shaping/unified_measurement_standard.md) |
| [多模态与可解释决策远期规划（历史过程记录）](../report/software-infra/logs/daily/roadmap_multimodal_xai_20261130.md) | 历史探索材料，不是现行放行依据；现行实验放行条件见[实验路线](dev/plans/ROADMAP.md) |
| `gui.md` | Streamlit GUI 总览，按设备域分包于 `src/ao_shaping/gui/` |
| `sampling_assist_usage.md` | SLM 整形页「远场尺寸换算 → 采样光路」popover 的用户手册：`S_CCD = S·f_sample/f_main` 换算、五条可达性判据、操作步骤与界面截图（截图由 `scripts/slm/screenshot_sampling_assist.py` 无设备渲染） |
| `hardware_drivers.md` | 硬件驱动清单（Thorlabs WFS / SLM / CCD / DM 各品牌支持矩阵） |
| `ml_training.md` | ML 训练指南（`src/ml/` 可选依赖包：训练器/模型/指标，与硬件层解耦） |
| `ml_hwdataset.md` | ML `src/ml/hwdataset/` 模块文档：硬件相位→相机图像 DataLoader 全节（语料实测/模块表/缓存/样本契约/不可回退结论/用法），外迁自 AGENTS.md |
| `simulation.md` | 数字孪生仿真环境总览（无硬件测试） |
| `tabu_search_algorithm.md` | 禁忌搜索算法实现说明（英文，`algorithm/tabu`） |
| `zernike_usage.md` | 用户操作指南，开发规范见[模式编号与系数换算](dev/zernike_usage.md) |
| `terminology_glossary.md` | **术语规范表**（唯一权威）：150+ 条口语→规范对照 + DO-NOT-TOUCH 保留清单 + T-60/T-61 新词登记 |
| [GS预矫正与随机平行梯度下降两级整形](../report/papers/paper_gs_refine_experiment.md) | 论文草稿，v4.8（2026-10-29 修订） |

## 光束整形（现行规范与方法学）

| 文档 | 说明 |
|---|---|
| [整形测量现行标准](beam_shaping/unified_measurement_standard.md) | 整形测量统一口径（论文级骨架，替代已迁出的 `dev/unified_shaping_measurement_standard_20261201.md`） |
| `beam_shaping/frame_stability_criterion.md` | 帧稳定性通用方法与统计量定义 |
| [离轴光瞳门控动态闭环整形（WS-OPMPC）现行规范](beam_shaping/offaxis_pupil_gated_shaping.md) | 离轴 +1 级 ROI 动态整形的唯一现行入口：GUI/CLI 入口、参数契约（J、R_p、ROI、控制网格）、评价量与门禁、尺寸三类约束（默认档半宽 ≤120 px），CITL 机理与不可越界的推断，已验证程度（光瞳几何 C5b 未通过、动态阶段按全门口径未达标） |

## 文档体系重组（2026-12-06 方案与批准记录，历史快照）

| 文档 | 说明 |
|---|---|
| `../report/software-infra/logs/archive/reorg_plan_20261206.md` | **重组总方案**（历史快照，原文不改）：docs/dev / report / 流水账 / libs/skills 端到态、逐文件去向、provenance/CI 重写运行手册、运行时耦合红线、分阶段执行 |
| `../report/software-infra/logs/archive/reorg_approval.md` | 重组批准记录（历史快照） |
| `logs/INDEX.md` | **重定向存根**：过程流水账已迁至 `report/<domain>/logs/{daily,plans,archive}/`，本文件只指向 `report/<domain>/logs/README.md` |

## CLI / 用户

| 文档 | 说明 |
|---|---|
| `user/cli-reference.md` | **CLI 正式参考**：全部 flag 拼写/取值域/默认值逐字来自 `--help` 转储 |
| `dev/coding_conventions.md` | 编码约定（Python 3.12+、导入、命名等） |
| `dev/ci_testing.md` | 测试排除/分片策略与 CI 门禁现状（外迁自 AGENTS.md 的 `MISSING INFRASTRUCTURE` 与测试排除叙事） |
| `ci-environment-contract.md` | CI 容器对测试/脚本的外部文件保证集（`data/`、`libs/gxipy`、绝对路径；dry-run 自包含守卫与 `scripts/push_preflight.py` 的依据，#251） |
| `dev/project_structure.md` | 项目包结构逐文件详解（外迁自根 AGENTS.md 的 `Project Structure`；根文档只留精简树 + 指向本文） |
| `dev/extension_guide.md` | 二次开发与扩展指南：改动分层路由 + 最小模板（何时加新设备/算法/CLI，复用哪些 canonical 入口） |
| [2026年12月3日帧稳定性冻结判据](../report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md) | 仅适用于该批实验，保留原阈值与放行条件；2026-12-31 已随流水账迁移归档到 `report/beam-shaping/logs/archive/`。 |

## 工程治理、纪律与环境（dev/ 与根）

| 文档 | 说明 |
|---|---|
| `dev/agent_entry_rules.md` | AI 工具入口须知：根 AGENTS.md 必读清单的索引（硬件与标定、判定口径、汇报写作、git 规程、报告发布、文档分域、知识图谱） |
| `dev/agent_rules.md` | 规则细则：SLM 物理 2π 灰度与 1023 编码、渲染层降级等已确认决策 |
| `dev/document_writing_rules.md` | 文档写入硬约束（13 条）：检索先行、`docs/` 收口、结论唯一来源、冻结判据不可静默修改、索引与溯源同步、计数口径写明权威命令 |
| `dev/agent_reference_index.md` | 参考入口汇总：脚本 / CLI / Zernike / 环境 / pytest / 门禁 |
| `dev/hardware_discipline.md` | 设备纪律：占用 SLM / 相机 / 激光前后必须在回复中明确报告 |
| `dev/engineering_discipline.md` | 工程纪律与质量门禁：先能跑 → 再正确 → 再优化，三段不跳 |
| `dev/module_inventory.md` | 模块登记：包/函数放置（§WHERE TO LOOK）与逐模块口径，新增函数前必查 |
| `dev/shared_worktree_git_playbook.md` | 共享工作树并行会话 git 规程：暂存 / 回滚前必读 |
| `dev/knowledge_graph_rules.md` | graphify 知识图谱工作流：代码问题先 query 再 grep，改码后 update |
| `dev/entry_points.md` | CLI 注册与未注册 runner 清单 |
| `dev/scripts_conventions.md` | `scripts/` 一次性脚本约定：不做易用性优化、第二个消费者出现即迁入 `src/`、过期即删 |
| [`../report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md`](../report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md) | 持续整形（矩形过渡）实现契约：GUI 与核心的唯一接口约定；2026-12-31 已随流水账迁移归档到 `report/beam-shaping/logs/archive/`（归档过程记录） |
| `dev/gige_soft_trigger_bandwidth.md` | GigE 软件触发 `INCOMPLETE` 丢帧的带宽预算与分级应对（工程决策，不改驱动） |
| `dev/dual_spot_fsm_logging.md` | `dual_spot_fsm` 日志约定（loguru 级别配置与环境变量） |
| `dev/cuda_native_libs.md` | CUDA 原生库 import 期绑定硬规则与门禁（`AO_SKIP_CUBLAS_PRELOAD` 逃生开关） |
| `dev/report_provenance.md` | 报告溯源登记与校验：`scripts/_common/provenance.py::REPORTS` 是唯一映射源 |
| `dev/report_artifact.md` | 报告渲染为自包含 HTML 并发布为本机页面（源文件仍是唯一权威） |
| `dev/report_asset_rules.md` | 报告资产归属与链接规则（一张图只属于一份报告） |
| `dev/report_antipatterns.md` | `report/` 反模式清单 |
| `dev/report_subdir_index.md` | `report/` 子目录索引与 docs/report 分工红线 |
| `dev/plans/README.md` | 采集计划编写与议题绑定规则 |
| `dev/plans/_TEMPLATE.md` | 采集计划模板 |
| `environment.md` | 环境变量清单与 cuBLAS DLL 绑定实测表 |
| `agents/issue-tracker.md` | GitHub issue 操作约定（`gh` CLI 创建 / 查看 / 更新） |

## 开发手册（call_graph_wiki）— 53 篇

`dev/call_graph_wiki/` 是**函数级开发手册**，独立索引见 [`dev/call_graph_wiki/index.md`](dev/call_graph_wiki/index.md)：

| 子集 | 篇数 | 内容 |
|---|---|---|
| `entry/` | 2 | `main.py` 入口、`cli()` 根命令组 |
| `commands/` | 19 | 每条命令：docstring 原文 + 调用链分析（自动）+ 硬件可达性（`spgd-square` 幽灵页 2026-10-26 随 `601b5af9` 删除，20→19） |
| `functions/` | 25 | 骨架函数：签名 + docstring + 入/出边 |
| `diagram/` | 3 | 分层调用图、**全局调用图**（包级聚合）、**全局类图**（继承+协作） |
| `relations/` | 1 | 相似函数关联总览（5 相似对 / 4 簇，含逐维得分） |
| `raw/assets/` | 8 | 机器可读数据：call_graph_final.json（215 节点/290 边，2026-11-29 复核）、similar_functions.json、mmd/svg |
| 根 | 3 | `index.md`（总索引）/ `SCHEMA.md`（结构与更新策略）/ `log.md`（操作日志） |

## DM 变形镜（NLight / 微驱）— 6 条命令

| 文档 | 说明 |
|---|---|
| `dm/wf.md` | 波前 RMS 优化（NLight DM + Thorlabs WFS，SPGD） |
| `dm/pib.md` | 轴向光束 PIB 优化（DM + CCD 远场反馈） |
| `dm/pipeline.md` | 串行流水线：先 wf 后 pib，WFS+CCD 双反馈 |
| `dm/combined.md` | AdaMOD + SPGD 混合策略 PIB（DM+CCD 无波前） |
| `dm/dm_matrix.md` | DM 响应矩阵标定（push-pull，顺序 + Hadamard 模式） |
| `dm/hadamard_matrix.md` | Hadamard 并行扰动矩阵标定 |
| `micro_drive/alt_voltage.md` | R50Power 交替电压下发 + NI DAQ ADC 同步采集 |
| `micro_drive/full_voltage.md` | AsyncMicroDM 全量单元 0V↔V 同时交替（老化/寿命验证） |
| [Micro-DM 驱动重构提案（历史过程记录）](../report/software-infra/logs/archive/micro_dm_driver_refactor_proposal.md) | 未实施的驱动重构草案，保留作历史依据 |
| `micro_deformable_mirror/docs/README.md` | Micro-DM 模块说明 |

## WFS 波前传感器 — 3 条命令

| 文档 | 说明 |
|---|---|
| `wfs/ga_zernike.md` | 遗传算法搜索 Zernike 系数（WFS RMS 为适应度，无梯度/多峰场景） |
| `wfs/greedy_zernike.md` | 贪婪局部搜索（内部可选 SPGD/GA/PSO/SA/HC/RS/CEM/DE） |
| `wfs/closed_loop.md` | 基于已存 Zernike 响应矩阵的闭环波前优化（回放矩阵，免实时测量） |

## SLM 空间光调制器 — 22 篇

| 文档 | 说明 |
|---|---|
| `slm/slm_pib.md` | SLM Zernike 整形（CCD 远场光斑反馈，PIB） |
| `slm/spgd_square.md` | SLM 方形远场均匀度整形（SPGD，CV/EE/AR 目标） |
| `slm/slm_gsnet.md` | FREEFORM 全频随机相位方形整形 + FourierGSNet 训练 |
| `slm/slm_gs_refine.md` | GS 开环预矫正（0.662→0.812）+ SPGD 细化（→0.849）硬件移植 |
| `slm/slm_model_in_loop.md` | 物理预测模型闭环整形（每轮用实测数据修正模型再合成相位） |
| `slm/slm_alignment_probe.md` | 整形前的聚焦、彗差校正与 CCD 中心定位 |
| `slm/zernike_matrix.md` | SLM Zernike 响应矩阵标定 + 离线矫正自检 |
| `slm/rms_zernike.md` | SLM Zernike RMS 优化（SPGD/Adam/AdaMOD） |
| `slm/slm_lut.md` | 灰度-相位 LUT 标定（半屏参考/测试光栅，±1 级衍射效率比值） |
| `slm/闭环光束整形_文献与优化建议_20261014.md` | 闭环整形文献×实验×优化建议（GS/SPGD/物理预测模型/freeform，24 条 DOI 已核实） |
| `slm/slm_diagnose.md` | SLM+相机逐级硬件自检（2026-09 三步证据链固化） |
| `slm/pre_run_characterization.md` | 实验系统开机表征指南（先量实验系统的必要性） |
| `slm/slm_flatness_correction.md` | SLM 面型闭环整平与一键复原：`python -m ao_shaping.tools.wfs.zernike_correction` 的入口/参数/判据、产物目录、`--restore-from` 复原顺序，以及 2026-12-24 实测基线（0.8508→0.2559λ，未达 0.12λ 容差） |
| `slm/slm_pattern_helper.md` | `PatternHelper` 相位图案生成工具类指南 |
| `slm/slm_gui_manual.md` | `multi_slm_controller.py` Streamlit 前端页面手册 |
| `slm/slm_gui_operation_map.md` | SLM 控制器操作路线图：27 个操作按时效（T0–T4）分类的界面重设计 (v1.0) |
| `slm/align_windowed.md` | SLM+CCD 装配对准（相机 ROI 开窗自动 0级/±1级 对准） |
| `slm/slm_patterns/shaping.md` | SLM 整形图案说明 |
| `slm/slm_transfer_workflow.md` | 三形状（方/三角/星）物理预测模型整形统一入口 `python -m ao_shaping.tools.slm.transfer`：规划、物理迁移、GS 初始化、曝光响应、展宽校准、CCD 锚定可微优化与原始数据验收 |
| `slm/slm_mil_transfer_methodology.md` | 无时效限制的规划/实验中/实验后方法论与三阶段报告规范（规则唯一来源，供 `slm-mil-transfer` skill 检索；历史证据仍留在 skill 的 `references/history.md`） |

## GUI 桌面端（PySide6）

| 文件 | 说明 |
|------|------|
| `GUI/slm/transfer_desktop/transfer_desktop_user_manual.md` | 迁移学习闭环整形桌面页用户手册：启动、设备 / 目标 / 校验 / 运行 / 进度操作流程，附截图与形状结果图 |
| `GUI/slm/static_shaping_page/static_shaping_page_user_manual.md` | 静态整形页用户手册（单次目标相位下发与远场检查） |
| `GUI/mosquito_tracker/mosquito_tracker_user_manual.md` | 蚊虫识别监视桌面窗口用户手册（相机通道、场景背景、记录与回放） |
| [离轴闭环页（控制台「闭环整形」导航项下的子标签）](beam_shaping/offaxis_pupil_gated_shaping.md) | 控制台 `python -m ao_shaping.gui.ccd.beam_quality` 的「离轴光瞳门控动态闭环整形（WS-OPMPC）」页：入口、参数、门禁与尺寸上限见该规范 §2–§5；导航现为五项、子标签承载原页面（`acd11283`），不再是独立导航项 |

## GUI 前端（Streamlit）— 21 篇

| 文档 | 说明 |
|---|---|
| `GUI/slm/multi_slm_controller/multi_slm_controller_srs.md` | multi_slm_controller.py 软件需求规格说明书 (SRS)：功能/非功能需求、接口规范、系统类图、设计约束 |
| `GUI/slm/multi_slm_controller/multi_slm_controller_user_manual.md` | multi_slm_controller.py 用户手册：设备连接/相位下发/闭环远场整形操作指南 |
| `GUI/slm/multishape_campaign_ui/multishape_campaign_ui_srs.md` | multishape_campaign_ui.py 软件需求规格说明书 (SRS)：多形状整形 campaign 操作台，「形状 + 尺寸」为唯一必填，其余参数自动派生并逐行标来源（实测/派生/默认/手工） |
| `GUI/slm/multishape_campaign_ui/multishape_campaign_ui_user_manual.md` | multishape_campaign_ui.py 用户手册：多形状整形 campaign 选形状/定尺寸 → 派生参数 → 落盘目录/检查卡/历史复盘 |
| `GUI/slm/slm_calibration_ui/slm_calibration_ui_srs.md` | SLM LUT 校准 UI (slm_calibration_ui.py) 软件需求规格说明书 (SRS) |
| `GUI/slm/slm_calibration_ui/slm_calibration_ui_user_manual.md` | SLM LUT 校准 UI (slm_calibration_ui.py) 用户手册 |
| `GUI/slm/streamlit_theme.md` | SLM 整形 GUI 主题配置存档（`.streamlit/config.toml` 正本）：白底冷蓝操作台 + 8 档灰阶 + 语义色 + AA 对比度，附复原命令与 `streamlit_theme_config.toml` |
| `GUI/ccd/ccd_analyzer/ccd_analyzer_srs.md` | CCD 实时图像分析 UI (ccd_analyzer.py) 软件需求规格说明书 (SRS) |
| `GUI/ccd/ccd_analyzer/ccd_analyzer_user_manual.md` | CCD 实时图像分析 UI (ccd_analyzer.py) 用户手册 |
| `GUI/r50/r50_controller_ui/r50_controller_ui_srs.md` | R50 控制器控制面板 UI (r50_controller_ui.py) 软件需求规格说明书 (SRS) |
| `GUI/r50/r50_controller_ui/r50_controller_ui_user_manual.md` | R50 控制器控制面板 UI (r50_controller_ui.py) 用户手册 |
| `GUI/r50/ceramic_viewer/ceramic_viewer_srs.md` | 1300 陶瓷单元查看器 UI (ceramic_viewer.py) 软件需求规格说明书 (SRS) |
| `GUI/r50/ceramic_viewer/ceramic_viewer_user_manual.md` | 1300 陶瓷单元查看器 UI (ceramic_viewer.py) 用户手册 |
| `GUI/dm/micro_dm_ui/micro_dm_ui_srs.md` | Micro-DM 微驱动器控制 UI (micro_dm_ui.py) 软件需求规格说明书 (SRS) |
| `GUI/dm/micro_dm_ui/micro_dm_ui_user_manual.md` | Micro-DM 微驱动器控制 UI (micro_dm_ui.py) 用户手册 |
| `GUI/dm/md_img_analysis_ui/md_img_analysis_ui_srs.md` | Micro-DM 差分分析 UI (md_img_analysis_ui.py) 软件需求规格说明书 (SRS) |
| `GUI/dm/md_img_analysis_ui/md_img_analysis_ui_user_manual.md` | Micro-DM 差分分析 UI (md_img_analysis_ui.py) 用户手册 |
| `GUI/zernike/zernike_response_matrix_ui/zernike_response_matrix_ui_srs.md` | Zernike 响应矩阵校准 UI (zernike_response_matrix_ui.py) 软件需求规格说明书 (SRS) |
| `GUI/zernike/zernike_response_matrix_ui/zernike_response_matrix_ui_user_manual.md` | Zernike 响应矩阵校准 UI (zernike_response_matrix_ui.py) 用户手册 |
| `GUI/zernike/zernike_debug_viewer/zernike_debug_viewer_srs.md` | Zernike 响应矩阵调试查看器 UI (zernike_debug_viewer.py) 软件需求规格说明书 (SRS) |
| `GUI/zernike/zernike_debug_viewer/zernike_debug_viewer_user_manual.md` | Zernike 响应矩阵调试查看器 UI (zernike_debug_viewer.py) 用户手册 |

## 硬件品牌目录 — 驱动/SDK 细节

| 目录 | 篇数 | 说明 |
|---|---|---|
| `slm-200/` | 3 | Santec SLM-200：`agent_wiki.md`（驱动编写指南）、`dev.md`、`SLMFuncDLL_Programmer's_Guide(v2.5).md`；性能实测记录已归入[过程日志](../report/device-calibration/logs/archive/slm200_performance_test_20261211.md) |
| `miicam/` | 1 | MiiCam 相机：`agent_wiki.md`（核心概念）；驱动审查记录已归入[过程日志](../report/software-infra/logs/archive/miicam_driver_review.md) |
| `thorlab-wfs/` | 1 | Thorlabs WFS Python SDK 驱动编写指南 |
| `daheng/` | 4 | 大恒相机：Python 接口开发说明书、亮度调节、回调采集实战、曝光融合（exposure fusion，文献笔记） |
| `miicam_simulation/` | 1 | 已清空：`miicam_report.md` 正文在 `miicam/`，仿真报告副本见 [`report/miicam_simulation`](../report/miicam_simulation/miicam_report.md) |

## 快反镜（FSM）串口协议 — 1 篇

| 文档 | 说明 |
|---|---|
| `TM/fsm_uart_protocol.md` | 快反镜控制器串口协议（RS422 / 921600 bps）：13 字节接收帧与 10 字节发送帧字段表（含补全的字节序号）、状态字节位定义、校验算法与可自测帧示例、与 `TM/serialportfsm.cpp` 参考实现的对照及量纲差异、待确认项（字节序 / 取反是否 +1 / 位数矛盾） |

## 工具（tools/）— 13 篇

| 文档 | 说明 |
|---|---|
| `tools/slm_abba_probe.md` | ABBA 消漂移探针：稠密随机相位可分辨性 + 本底测量（verdict=unusable 时勿测转移矩阵） |
| `tools/slm_bench_fingerprint.md` | 光路指纹：平场 FWHM + 已知倾斜位移 + 质心，判定标定所量光路是否仍是当前光路（防过期标定被静默复用） |
| `tools/micro_dm_image_collect.md` | Micro-DM 逐单元加电压采集远场光斑（响应矩阵/影响函数/系统标定） |
| `tools/slm_beam_extent.md` | 光束范围测量 |
| `tools/slm_diffraction_efficiency.md` | 闪耀光栅衍射效率 / 相位响应标定：一维闪耀光栅测器件相位调制深度与 ±1 级效率（`python -m ao_shaping.tools.slm.calibration.diffraction_efficiency {simulate,measure,probe,analyze}`；measure 需光路标定 `.npz` 前置，probe 为无需标定/无焦面门禁的单深度快探） |
| `tools/slm_drift_probe.md` | SLM 漂移探测 |
| `tools/slm_exposure_check.md` | 曝光检查 |
| `tools/slm_floor_probe.md` | 本底（floor）探测 |
| `tools/slm_focus_probe.md` | 焦面探测：plain 相位上扫菲涅尔焦距（1/f），逐点重调曝光，找让焦面回到相机的二次相位 |
| `tools/slm_panel_locate.md` | SLM 面板定位 |
| `tools/slm_phase_resolution.md` | 相位分辨率测量 |
| `tools/slm_tilt_probe.md` | 倾斜探测 |
| `tools/slm_zernike_sweep_probe.md` | Zernike 扫描探测 |

## 流水账（迁出）

过程流水账（按日记录 / 采集计划与预注册 / 归档）已全部迁至 `report/<domain>/logs/{daily,plans,archive}/`，domain ∈ `beam-shaping` / `adaptive-optics` / `device-calibration` / `software-infra`。`docs/` 内不再保存流水账正文，只保留入口：

| 入口 | 说明 |
|---|---|
| `logs/INDEX.md` | 重定向存根：流水账已迁出，列出四个 domain 的落点 |
| [`../report/beam-shaping/logs/README.md`](../report/beam-shaping/logs/README.md) | 光束整形域流水账（daily / plans） |
| [`../report/adaptive-optics/logs/README.md`](../report/adaptive-optics/logs/README.md) | 自适应光学域流水账（daily） |
| [`../report/device-calibration/logs/README.md`](../report/device-calibration/logs/README.md) | 器件标定域流水账（daily / archive） |
| [`../report/software-infra/logs/README.md`](../report/software-infra/logs/README.md) | 软件与基础设施域流水账（daily / archive）与失败、排障台账（failure / troubleshooting / 对照总表） |

## 非文档资产（docs/ 根下）

- `0电压.bmp`、`to_load_V-9635.bmp` — 电压参考图
- `TM/` — 测试矩阵数据目录
