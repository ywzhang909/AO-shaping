# 滚动实验计划 / issue 状态同步（ROADMAP）

> 本文件是**滚动**的「下一工作块 + GitHub issue 状态同步」，取代此前按日堆积的
> `docs/dev/next_experiment_plan_*.md`。迁移映射见
> [`../reorg_plan_20261206.md`](../reorg_plan_20261206.md) §3.4（阶段 2 并入 20261203/20261204 计划）。

## 纪律（沿用 next_experiment_plan_* 头部）

- 本文按 `report/`、`data/`、git 提交汇总任务并同步 issue 状态；
  **不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权**。
- 设备声明逐日写明占没占 SLM / CCD / 激光。
- 不因报告落地或时间流逝而关闭 issue；无新证据即不批量评论。

## 12-12 / 12-13 任务执行情况（当日报告与证据）

| # | 工作项 | 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **前向幅值响应离线复核（e1e2e3）** | [`e1e2e3_recheck_20261212.md`](../../../report/shape_trials/e1e2e3_offline_recheck_20261212/e1e2e3_recheck_20261212.md) | 与 2026-12-08 现场判读**逐字段零处不一致**（18 块 × 15 字段 + 方向级 + 口径级），管线确定性成立；E1 0.030/0.060 rad 两块余弦 0.84–0.91 自洽但 β 越界（2.09–2.64，CI 在 [0.75,1.25] 外），0.090 rad 模板失配（余弦 0.05–0.51）；E2/E3 余弦全部 <0.8（模板失配，β 无效）；参考漂移 0.579066、饱和 0 一致 | 纯离线（原始帧只读）；**未改 `src/`、判据未放宽、模板未改**；`net_energy.available=false`（无同曝光暗场），绝对可搬能量比不判 |
| 2 | **目标相位工具五盘收敛 + 共同曝光平场饱和停止** | [`target_phase_tool_20261211/README.md`](../../../report/shape_trials/target_phase_tool_20261211/README.md)（12-12 16:59）、`commands.md`（17:03） | 五盘逐盘通过冻结门禁（flat 0.034 ms 峰值 3126 / 饱和 0；cross 反演·迁移、star 反演·迁移四盘 1.446 ms 峰值 2641–2766 / 饱和 0）；共同曝光 1.061 ms 两侧饱和 0（3506 / 3122）但同曝光 gray0 平场峰值 4095、饱和 751 px **未满足冻结门禁，按硬门禁停止、未放宽、未替代分母**；同曝光三指标联合判定不可用（非负胜出） | 设备窗口（12-12）；设备 15:35 释放（灰0 → SLM close → camera close → 锁释放均成功）；51 全帧 + 51 灰度盘、102 项 SHA256 核验一致 |
| 3 | **CCD 实测对比块写盘提速** | 提交 `c5a7d1c2`（`src/ao_shaping/tools/slm/transfer/validate.py`、`workflow.py`） | npz 改 zlib level 1、主路径启用后台写、曝光 npz 移出关键路径；实测 capture 1.67 s → 0.33 s、exposure 8.09 s → 1.21 s、体积仅增约 30%、数组逐位不变 | 代码侧 + 离线测量，未占设备；P0 三层分组与配对验收仍未达成 |
| 4 | **#247 倾斜/离焦零级探测序列采集与离线分析** | `data/debug/issue247_tilt_20261212b/`（13 帧完整，`slm_closed=true`/`camera_closed=true`，12-12 17:09–17:16）、`data/debug/issue247_zero_order_calib_20261212/*_20261212b.json` | 平场帧零级峰值 3054.6–3301.0、质心 (1158.4–1160.0, 1269.4–1271.5)、漂移 ≤2 px；`tilt_x±` 零级衰减至 33.4 / 40.2、能量转 ±x 瓣（3500.4 / 25.2 与 20.8 / 3602.6）；`tilt_y±` 在 x 探测方向未见显著瓣（≤26 counts，瓣应在 y 方向）；`defocus±` 能量散开（峰值 3036.2 / 1129.2、中心值 1176.4 / 1113.0）；口径一致性：新口径 40 px 窗捕 99%+ 全幅峰值、旧口径中心偏约 15 px 且仅捕约 2.1% 能量 | 设备窗口（12-12 17:09–17:16，SLM 成功打开证明 `-10002` 已解除）；**报告未落盘**、接入可微前向未做；首运行 `issue247_tilt_20261212/` 为中止运行（5 帧、`aborted=true`），未计入结论 |
| 5 | **整形当前最优路线与模型结构汇总报告** | [`shaping_route_model_report_20261212.md`](../shaping_route_model_report_20261212.md)（160 行）+ `shaping_route_roadmap_20261212.drawio/.png`、`shaping_model_structure_20261212.drawio/.png`、artifact.html | 离线汇总（未占 SLM/CCD/激光）：当前最优路线 = 离线修口径（低频结构重拟合门禁通过 corr 0.9384 / rel_l2 0.3283，静态 PSF opt-in 28.59%/21.30%）→ 设备窗口只采集、求解外移 → SVD 去相关少探针闭环矩阵 → 同曝光 A/B 配对验收（计划冻结未执行）；速度口径仅同口径（步数/轮数/帧数）可比，跨日 ms 不比；闭环改善按 C2 口径 RMS 降幅 42.1% 为当前最佳（10.2%/19.7% 为历史中间态，不作现行结论） | 纯离线综述；不构成上机放行；§8 未决项（实测去相关未达设计等）保留 |
| 6 | **#266 闭环双权重设计立项文档落地** | [`issue266_closed_loop_dual_weight_design_20261212.md`](issue266_closed_loop_dual_weight_design_20261212.md)（266 行，未提交）；`issue_manifest.json` 新增 #266 条目 | 设计口径冻结：A 权可微相位优化 / B 权正向预测分工、慢速交替节奏（每轮 8–16 相位、约 10–20 分钟）、最小闭环组成与验证判据、台架硬约束（§5「能立即做 / 被挡 / 必须先解决」）；T-106（双权重交替闭环）、T-107（实测远场回灌）术语按 `docs/terminology_glossary.md` §3 登记 | 纯离线设计冻结完成；未做 A/B 离线单测与存量数据回灌闭环模拟，台架采集未放行 |
| 7 | **文档一致性清扫 + 数据引用清单再生** | `docs/issues_report.md`（`utils/wavefront/` 迁移后行号漂移修正）、`docs/INDEX.md`、`AGENTS.md`、`report/AGENTS.md`、`docs/terminology_glossary.md`、`docs/dev/hw_capture_script_inventory_20261124.md`、`docs/dev/next_experiment_plan_20261212.md`（当日执行内容迁入 ROADMAP）、`docs/slm/transfer_model_training_report_20261120.md`（`physical_forward_fit.py:27`→`:31`）、`report/shape_trials/forward_baseline_20261210/` 两文件；`report/data_reference_inventory.md` 按当日数据重生成 | 消除路径/行号漂移与索引断链，术语登记与文档结构对齐当日模块布局；未改任何实验结论、判据与阈值 | 纯文档侧；`data_reference_inventory.md` 为派生清单，勿手工改 |
| 8 | **`data/debug` 运行级归档清理** | [`dump/README.md`](../../../dump/README.md)（2026-12-13 条目） | 337 个 run（31.15 GB）移入 `dump/`；`data/debug` 329.35→298.20 GB；跳过 22 项（git 跟踪/目标已存在）；执行前 `dump/` 目录不存在（历史 README 与内容已缺失，未恢复） | 数据归档整理；未改原始数据内容、未删任何实验记录 |
| 9 | **#247 零级标定离线推进（高斯拟合 v2 + 代码落地）** | `data/debug/issue247_zero_order_calib_20261212/gauss2d_fit_20261212b_v2.json/.py`；`src/ao_shaping/utils/wavefront/zero_order_calibration.py`、`src/ao_shaping/tools/ccd/dark_subtract.py`；配套 4 个测试（离线 64 项全过） | 平场零级质心 (1270.79, 1159.66) px、x/y 方向 std 0.182 / 0.687 px，定位稳定；`tilt_x±` 瓣位移 +59.1 / −59.3 px、`tilt_y±` 瓣位移 +59.4 / −58.9 px，方向与幅度符合预期；tilt 帧零级 n_ok=0（能量转入对应方向瓣） | 纯离线代码+分析，未占设备；零级标定报告仍未落盘、接入可微前向未做、合成模板恢复验证未做 |

## 12-12 / 12-13 issue 状态同步

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#247** `[光路标定]` | 评论（12-12 + 12-13），**保持开放** | 12-12 倾斜/离焦零级探测序列已采集（13 帧）并离线提取观测量（零级稳定性 / 口径一致性 / 高斯拟合 / 瓣方向 / 校正残差 / 回放）；12-13 高斯拟合 v2（平场零级质心 (1270.79, 1159.66) px、tilt 瓣位移 ±59 px 级）与 `zero_order_calibration.py`/`dark_subtract.py` 落地、4 测试 64 项全过；「接入可微前向」仍未做、报告未落盘 | [#247 评论](https://github.com/ywzhang909/AO-shaping/issues/247#issuecomment-7677612753) |
| **#254** `[P0 Transfer]` | 评论，**保持开放** | 写盘提速落地（c5a7d1c2：capture 1.67→0.33 s、exposure 8.09→1.21 s），为 2×2 交错配对比较减墙钟；P0 三层分组与配对验收仍未达成，T6/T7 待双门与 #247 放行 | [#254 评论](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7657418749) |
| **#259** `[前向模型幅值响应]` | 评论，**保持开放** | e1e2e3 离线复核与 12-08 判读零差异，确定性成立；幅值响应剩余调查收敛到 #264 设备层路径，不再重复离线重算 | [#259 评论](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7657419196) |
| **#264** `[设备层路径]` | 评论，**保持开放** | 五盘逐盘收敛；共同曝光平场饱和按硬门禁停止（未放宽）；同曝光联合判定不可用（非负胜出）；离线裁定冻结外推分母口径（k=42.529，非实测）；SLM `-10002` 已解除 | [#264 评论](https://github.com/ywzhang909/AO-shaping/issues/264#issuecomment-7657419751) |
| **#221** `[任意形状整形]` | 评论，**保持开放** | 五盘收敛；同曝光联合判定未成立（非算法负结果）；12-11 结论「近轴可联合胜出、离轴不可」不改动 | [#221 评论](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7657420148) |
| **#266** `[闭环双权重设计]` | 评论，**保持开放** | 12-13 设计文档落盘（266 行，未提交）：两权重分工 / 交替节奏 / 最小闭环 / 台架硬约束冻结，`issue_manifest.json` 登记，T-106/T-107 术语登记；G1 SLM `-10002` 已解除（见 #264），但台架采集未放行、A/B 离线单测与回灌闭环模拟未做 | [#266 评论](https://github.com/ywzhang909/AO-shaping/issues/266#issuecomment-7677607427) |
| #263 / #260 / #234 / #235 / #238 | 本轮无动作 | 本轮报告未推进或修正这些 issue 的判据（#260 的 β CI / 模板门已在 12-07 覆盖；#263 nuisance 已在 12-11 原点对齐覆盖） | — |

## 当前下一工作块（按依赖排序）

1. **共同曝光方案重定与平场饱和诊断（设备，最高优先）**：1.061 ms 下平场已饱和（4095 / 751 px）、整形盘合规，差异原因需先诊断（整形盘能量集中度 / 分布差异）；诊断完成前跨形状比较沿用各自合规曝光 + 外推平场分母口径，并在报告标注「估算比值，非实测同曝光」。
2. **光瞳门控整形采集（设备）**：预注册已冻结、+1 边界观测量已定界（E1 饱和膝 r\*=480 px，r99 不用）；门禁（同口径重测偏差 >2 px 则重测重算、同曝光暗场 ≥20 帧、参考质心漂移 ≤1.0 px、G1 六步标定记录）；采集前不建 `bench.lock`、`--dry-run`/`--live` 分离、不因离线或旧批数据回改阈值。
3. **L2 模板失配调查（设备，专门无并发窗口）**：SLM 面板 / 驱动板相位保持 5 帧 + 驱动板 ID 告警 + 漂移重采；不与其它车道共享窗口（相机独占冲突先查并发写入活动再开相机）。
4. **#247 接入可微前向（离线代码侧）**：`shift_phase` 写入前向、零级 argmax→box centroid 替换；补 y 方向瓣探测（或二维拟合）；本轮 tilt/defocus 数据补报告并做溯源登记。
5. **相机原点对齐落地（离线代码侧）**：flat_peak 原点写入冻结前向参数 / 相机原点 / 采样网格（已证修复 star R180/R220/R262 联合判定 False→True）；checkpoint 原点仅历史对比保留。
6. **共同曝光配对验收（#254 P0 三层分组）**：待双门与 #247 放行后执行，2×2 交错物理配对比较。
7. **光束质量 P4/P5**：待设备窗口，按 `beam_quality_optimization_plans_20261211.md` §5 顺序执行，冻结判据不退。
8. **灰度编码一致性（#235/#238，离线）**：`shift_phase` 写前向、零级 argmax→box centroid；新盘 993 灰度回放与旧弧度编码差异在实测比较中显式保留。
9. **#266 双权重闭环离线验证（离线，不占设备）**：设计口径已冻结，先做 A/B 离线单测与存量数据回灌闭环模拟（设计文档 §7 命令，执行前先对照脚本 argparse 核实参数）；台架采集待 #254/#247 放行与窗口批准。

## 单次采集计划入口

具体某轮的预注册 / 判据 / 门禁见本目录 `issue*_<语义>_<date>.md`（各绑一个 issue，见
[`issue_manifest.json`](issue_manifest.json)）。**采集前冻结判据**。
