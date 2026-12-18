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
| 5 | **整形当前最优路线与模型结构汇总报告** | [`shaping_route_model_report_20261212.md`](../shaping_route_model_report_20261212.md)（160 行）+ `shaping_route_roadmap_20261212.drawio/.png`、`shaping_model_structure_20261212.drawio/.png`、artifact.html | 离线汇总（未占 SLM/CCD/激光）：当前最优路线 = 离线修口径（低频结构重拟合门禁通过 corr 0.9384 / rel_l2 0.3283，静态 PSF opt-in 28.59%/21.30%）→ 设备窗口只采集、求解外移 → SVD 去相关少探针闭环矩阵 → 同曝光 A/B 配对验收（计划冻结未执行）；速度口径仅同口径（步数/轮数/帧数）可比，跨日 ms 不比；闭环改善按 C2 口径 RMS 降幅 42.1% 为当前最佳（10.2%/19.7% 为历史中间态，不作现行结论） | 纯离线综述；不构成实验放行；§8 未决项（实测去相关未达设计等）保留 |
| 6 | **#266 闭环双权重设计立项文档落地** | [`issue266_closed_loop_dual_weight_design_20261212.md`](issue266_closed_loop_dual_weight_design_20261212.md)（266 行，未提交）；`issue_manifest.json` 新增 #266 条目 | 设计口径冻结：A 权可微相位优化 / B 权正向预测分工、慢速交替节奏（每轮 8–16 相位、约 10–20 分钟）、最小闭环组成与验证判据、实验系统硬约束（§5「能立即做 / 被挡 / 必须先解决」）；T-106（双权重交替闭环）、T-107（实测远场回灌）术语按 `docs/terminology_glossary.md` §3 登记 | 纯离线设计冻结完成；未做 A/B 离线单测与存量数据回灌闭环模拟，实验系统采集未放行 |
| 7 | **文档一致性清扫 + 数据引用清单再生** | `docs/issues_report.md`（`utils/wavefront/` 迁移后行号漂移修正）、`docs/INDEX.md`、`AGENTS.md`、`report/AGENTS.md`、`docs/terminology_glossary.md`、`docs/dev/hw_capture_script_inventory_20261124.md`、`docs/dev/next_experiment_plan_20261212.md`（当日执行内容迁入 ROADMAP）、`docs/slm/transfer_model_training_report_20261120.md`（`physical_forward_fit.py:27`→`:31`）、`report/shape_trials/forward_baseline_20261210/` 两文件；`report/data_reference_inventory.md` 按当日数据重生成 | 消除路径/行号漂移与索引断链，术语登记与文档结构对齐当日模块布局；未改任何实验结论、判据与阈值 | 纯文档侧；`data_reference_inventory.md` 为派生清单，勿手工改 |
| 8 | **`data/debug` 运行级归档清理** | [`dump/README.md`](../../../dump/README.md)（2026-12-13 条目） | 337 个 run（31.15 GB）移入 `dump/`；`data/debug` 329.35→298.20 GB；跳过 22 项（git 跟踪/目标已存在）；执行前 `dump/` 目录不存在（历史 README 与内容已缺失，未恢复） | 数据归档整理；未改原始数据内容、未删任何实验记录 |
| 9 | **#247 零级标定离线推进（高斯拟合 v2 + 代码落地）** | `data/debug/issue247_zero_order_calib_20261212/gauss2d_fit_20261212b_v2.json/.py`；`src/ao_shaping/utils/wavefront/zero_order_calibration.py`、`src/ao_shaping/tools/ccd/dark_subtract.py`；配套 4 个测试（离线 64 项全过） | 平场零级质心 (1270.79, 1159.66) px、x/y 方向 std 0.182 / 0.687 px，定位稳定；`tilt_x±` 瓣位移 +59.1 / −59.3 px、`tilt_y±` 瓣位移 +59.4 / −58.9 px，方向与幅度符合预期；tilt 帧零级 n_ok=0（能量转入对应方向瓣） | 纯离线代码+分析，未占设备；零级标定报告仍未落盘、接入可微前向未做、合成模板恢复验证未做 |

## 12-14 任务执行情况（当日报告与证据）

| # | 工作项 | 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **#247 接入可微前向（shift_phase / 盒内质心 / 二维拟合 / 零级复场叠加）** | 提交 `ac269190`；`test_slm_shift_forward.py` + `test_zero_order_forward.py`（31 项）；报告 [`issue247_tilt_defocus_zero_order_report_20261214.md`](../issue247_tilt_defocus_zero_order_report_20261214.md) + 同目录 provenance | `slm_shift` 默认关闭时逐位不变（bit-identical）；盒内质心与二维拟合口径同平场报告；零级复场叠加经 `apply_zero_order_field_overlay` 入前向 | 纯离线代码侧；剩余约 2.1° 旋转写入几何、离焦不对称归因需设备 |
| 2 | **#235 相机原点对齐（flat-peak 原点入冻结前向 / fit / workflow）** | 提交 `ac269190`；`test_fit_flat_origin.py`（9 项） | `build_fit_model(flat_frame=...)` 以平场峰位重锚 `model.origin`（参数，每次 `prediction()` 重建采样网格，实测预测随之移动）；`None` 保持参考行原点逐位不变；不可定位帧 fail-closed；fit 溯源与 checkpoint 记录平场原点；workflow fit 阶段确实把捕获的平场帧交给拟合器 | 纯离线代码侧，合成数据契约测试（非设备对齐/实测增益） |
| 3 | **#266 双权重闭环离线验证（A 权重 + 回灌数据流）** | 提交 `ac269190`；`test_dual_weight_offline_sim.py`（5 项） | A 权重 `run_accept_policy` 按策略收敛、`cumulative` 永不接受、S0→S4 回灌数据流成立；B 权重实拟合由 `test_fit_flat_origin.py`（未 mock 拟合器）与 `test_fit_f02_f04.py`（差分监督项）覆盖 | S2 为合成数据，只验证数据流；实验系统部分待 #254/#247 放行 |
| 4 | **#235/#238 灰度编码一致性（离线）** | 提交 `ac269190`；`test_direction_amplitude_encoding_correction_20261201.py`、`test_issue238_gray_phase_probes.py`、`utils/test_gray_scale.py` | 唯一入口 `phase_after_slm_encoding(1023, 993)`；993 灰度对应 1.0302φ + 0.1898 差异已由测试固定；实测比较显式保留该差异 | 纯离线；实测比较待设备 |

## 12-12 / 12-13 issue 状态同步

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#247** `[光路标定]` | 评论（12-12 + 12-13），**保持开放** | 12-12 倾斜/离焦零级探测序列已采集（13 帧）并离线提取观测量（零级稳定性 / 口径一致性 / 高斯拟合 / 瓣方向 / 校正残差 / 回放）；12-13 高斯拟合 v2（平场零级质心 (1270.79, 1159.66) px、tilt 瓣位移 ±59 px 级）与 `zero_order_calibration.py`/`dark_subtract.py` 落地、4 测试 64 项全过；12-14 接入可微前向已完成（`slm_shift` / 盒内质心 / 二维拟合 / 零级复场叠加，提交 `ac269190`），**报告与溯源已落盘**（`docs/dev/issue247_tilt_defocus_zero_order_report_20261214.md` + provenance）；剩余约 2.1° 旋转写入几何、离焦不对称归因（设备） | [#247 评论](https://github.com/ywzhang909/AO-shaping/issues/247#issuecomment-7677612753) |
| **#254** `[P0 Transfer]` | 评论，**保持开放** | 写盘提速落地（c5a7d1c2：capture 1.67→0.33 s、exposure 8.09→1.21 s），为 2×2 交错配对比较减墙钟；P0 三层分组与配对验收仍未达成，T6/T7 待双门与 #247 放行 | [#254 评论](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7657418749) |
| **#259** `[物理预测模型幅值响应]` | 评论，**保持开放** | e1e2e3 离线复核与 12-08 判读零差异，确定性成立；幅值响应剩余调查收敛到 #264 设备层路径，不再重复离线重算 | [#259 评论](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7657419196) |
| **#264** `[设备层路径]` | 评论，**保持开放** | 五盘逐盘收敛；共同曝光平场饱和按硬门禁停止（未放宽）；同曝光联合判定不可用（非负胜出）；离线裁定冻结外推分母口径（k=42.529，非实测）；SLM `-10002` 已解除 | [#264 评论](https://github.com/ywzhang909/AO-shaping/issues/264#issuecomment-7657419751) |
| **#221** `[任意形状整形]` | 评论，**保持开放** | 五盘收敛；同曝光联合判定未成立（非算法负结果）；12-11 结论「近轴可联合胜出、离轴不可」不改动 | [#221 评论](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7657420148) |
| **#266** `[闭环双权重设计]` | 评论，**保持开放** | 12-13 设计文档落盘（266 行，未提交）：两权重分工 / 交替节奏 / 最小闭环 / 实验系统硬约束冻结，`issue_manifest.json` 登记，T-106/T-107 术语登记；G1 SLM `-10002` 已解除（见 #264），但实验系统采集未放行、A/B 离线单测与回灌闭环模拟未做；12-14 离线已完成：A 权重与回灌数据流（`test_dual_weight_offline_sim.py` 5 项，S2 合成数据）与 B 权重实拟合覆盖（`test_fit_flat_origin.py` 未 mock 拟合器 + `test_fit_f02_f04.py` 差分监督项），提交 `ac269190`；实验系统部分待 #254/#247 放行 | [#266 评论](https://github.com/ywzhang909/AO-shaping/issues/266#issuecomment-7677607427) |
| #263 / #260 / #234 / #238 | 本轮无动作 | 本轮报告未推进或修正这些 issue 的判据（#260 的 β CI / 模板门已在 12-07 覆盖；#263 nuisance 已在 12-11 原点对齐覆盖；#234/#238 灰度一致性离线部分 12-14 已由测试固定，见上表第 4 行） | — |

## 12-14 / 12-15 任务执行情况（当日报告与证据）

| # | 工作项 | 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **旋转后刀口复测 r1 实测（设备窗口 12-14 20:50–20:53）** | `data/capture/pupil_geom_rotation_20261214/knife_recheck_r1/PUPIL_KNIFE_VERDICT.md`、`pupil_knife_manifest.json`（提交 6d648071） | `PUPIL_EDGE_UNCONVERGED`（x/y C4_monotone_fall、C5b_fit_stability、C6_centre_prior 未过）；冻结 v2 重判 V5 / V8 未过 | 判据 V1–V8 未放宽；r1 的 R/s/W 数值全部未采纳；设备收尾 slm_closed/camera_closed/lock_released=true，22:06 事后核查台架空闲 |
| 2 | **r1 未收敛的离线成因诊断（12-15 01:09，只读 r1 帧）** | `report/shape_trials/pupil_knife_r1_diagnosis_20261215/README.md`、`scripts/slm/knife_r1_diagnose_20261215.py`（单测 40 passed） | V8 主因为平台电平估计量（W 沿 X 130.0–196.0、Y 228.7–380.5 px，Y 敏感度约 X 的 2.3 倍），次因为固定方窗测弦面积；V5 属信息量问题（corr(R,s)=−0.99998、se(R)=11912 px）；两轴共享 R 椭圆检验 Δχ²=0.729 不显著 → 测量设计与估计口径问题，不是光路故障；**r1 仍判失败** | 只改测量设计、不改判据；下一版预注册见第 3 行 |
| 3 | **刀口复测 v1/v2 预注册 + 两份勘误（离线）** | `pupil_centre_knife_recheck_prereg_v2_20261214.md` + `_addendum`、v1 + `_addendum`（提交 1cda3ebd） | H1（中心约 (987–1007, 660–720)）来源已冻结；r2 测量设计要求按诊断 §6.1 冻结 | 4 份计划补登记 `issue_manifest.json`（绑定 #267）；判据未放宽 |
| 4 | **window3 盘径扫描复核 + 调制比裁定（离线）** | `report/shape_trials/window3_clip_review_20261214/precheck_ratio_ruling_20261214.md`；新几何调制预检 `modulation_precheck_postrotation_prereg_20261214.md`（未实测） | S1b 0.808 记为**旋转前基准、已失效**（同中心重跑 0.31931、新中心 halfplane 0.95922，差异来自几何）；C 步 r\*=700 px 处盘 20.8% 越出面板，膝值不作受照光瞳半径 | `MOD_RATIO_GATE_HI=0.95` 未改动；C 步盘径扫描重新冻结待新预注册 + 实测 |
| 5 | **#221 目标相位网络机上对比 v4（设备窗口）** | `report/shape_trials/target_phase_net_20261214/README.md`、`data/debug/target_phase_net_machine_20261214/comparison_v4/REPORT_v4.md`（提交 841ea654） | net 与 net_tto 三指标联胜 **0/10**（cross、star 各 0/5），组级联胜 false；EE 与 Pearson 网络占优，`CV↓` 因迁移盘 core_cv≈0.00277 结构性不可达 | E_flat_new=0.022 ms、E_new=1.2 ms；分母线性外推 54.5455，三方法共用；判据未放宽 |
| 6 | **前向模型物理保真审计（离线）** | `report/shape_trials/physical_fidelity_audit_20261214/README.md`（提交 21765dd5，定向 6 passed） | 相位门控获实测支持、幅度门控有反证而当前前向同时启用两种门控（优先级 1 → 同相位门控消融）；软件窗无权求和与原生全帧能量面积单位缺口；CV 分母须逐版本核对 | 不改冻结实现、不重裁机上候选；修复后数值另列版本，不反向覆盖既有判据 |
| 7 | **#266 双权重闭环 S0–S4 离线编排（离线）** | `report/shape_trials/dual_weight_loop_offline_20261214/`（提交 a6b59f20、6e00912d） | 判定**证据不足、不能上机**（两项判据均未机械达标）；S2 为合成/存量数据只验证数据流 | 编排 12 passed、闭环仿真 5 passed、B 权 52 passed；A 权基准 1 failed：`test_minimal_bench_runs_end_to_end` → `ValueError: 面板→网格往返不严格相等（最大偏差 7.55715）`（`offline_sota_bench_20261210.py:135`） |
| 8 | **整形路线报告更新（离线）** | `docs/dev/shaping_route_model_report_20261212.md` §2.1（2026-12-14 补充）、§8.1 | 网络价值 = 强初始 + 部分形状约 3 倍步数加速（离线留出集 12 例：CV＋Pearson 两指标胜、EE 微幅劣，三指标联胜不成立）；下一重点为物理保真（标定、光瞳门控、实测 PSF 尺度） | 全部为模型空间结论，不构成机器性能证明 |

## 12-14 / 12-15 issue 状态同步

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#221** | 评论，**保持开放** | v4 机上对比三指标联胜 0/10（负结果）；失败在 `CV↓` 结构性不可达（迁移盘 core_cv≈0.00277），非网络无结构；EE/Pearson 网络占优；路线收敛到物理保真优先 | [#221 评论](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7709202947) |
| **#266** | 评论，**保持开放** | S0–S4 编排完成但判定「证据不足、不能上机」；A 权基准 1 failed（面板→网格往返最大偏差 7.55715），须先修往返口径再重跑 | [#266 评论](https://github.com/ywzhang909/AO-shaping/issues/266#issuecomment-7709133710) |
| **#259** | 评论，**保持开放** | 物理保真审计：相位门控获实测支持、幅度门控有反证；优先级 1 = 同相位门控消融（同留出帧门控对照）；未改冻结实现、未重裁机上候选 | [#259 评论](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7709204125) |
| **#267** | 评论，**保持开放** | r1 判 `PUPIL_EDGE_UNCONVERGED`；成因已离线诊断（估计量主因 + 固定窗弦面积次因；V5 R–s 简并）；v2 预注册与脚本就绪；window3 S1b 0.808 判失效、r\*=700 px 面板越界 20.8% 裁定 | [#267 评论](https://github.com/ywzhang909/AO-shaping/issues/267#issuecomment-7709128449) |
| **#258** | 本轮无动作 | 掩膜等式测试仍未写（`box/core == target>0.5 + binary_erosion(..., iterations=2)` 的多形状逐位一致断言缺失），验收未满足 | — |
| **#265 / #263 / #260 / #234 / #238 / #235 / #264 / #254 / #247** | 本轮无动作 | 本轮证据未推进或修正这些 issue 的判据（#265 已于 12-10 关闭；#263/#260 已由 12-11 原点对齐与 12-07 β CI 覆盖；#234/#238 灰度一致性离线部分 12-14 已由测试固定） | — |
## 12-15 / 12-16 任务执行情况（当日报告与证据）

> 设备声明：12-15 仅两次设备窗口用于 #267 的新几何调制预检（22:34–22:38，UTC 14:34–14:38）与半平面 y 轴两遍（22:52–22:57，UTC 14:52–14:57），均 `slm_closed=true` / `camera_closed=true` / `lock_released=true`，预检 `laser_touched=false`；其余任务全部离线。本节不授权设备启动。

| # | 工作项 | 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **#221/#259 v4 冻结判据裁决（离线）** | `data/debug/target_phase_net_machine_20261214/comparison_v4/REPORT_v4.md`（提交 `49ed2156`）；`85eb8a3e` 取消跟踪 73 个原始 npy，仅本地保留 | 保留冻结三指标联合判据，不因 `CV↓` 不可达而放宽；联胜 0/10、组级 false/false；迁移盘 `core_cv≈0.0028` 结构与判据分辨力问题单列 | 未启动上机轮次；原始 npy 不跟踪，结论不翻案 |
| 2 | **刀口复测 r1 测量设计 v3（离线）** | `report/shape_trials/pupil_knife_v3_design_20261215/README.md`（提交 `b4b21639`/`675dbdbc`，5 项单测）；`pupil_centre_knife_recheck_prereg_v3_20261215.md`（`dd92dbca` 冻结） | 仿真 `s=10/30/60` 过 G1–G6、`\|corr(R,s)\|=0.671/0.790/0.895`；`s=100` 得 `corr=-0.9637`、`s_fit=99.4 px` 越包络，G6 失败，verdict `DESIGN_GATE_FAILED_V3` | V1–V8 阈值不变；r1 仍 `PUPIL_EDGE_UNCONVERGED`；r2 device-ready 包装与 dry-run 就绪（`faad29a7`）但**未采** |
| 3 | **#267 新几何调制预检 + 半平面 y 轴两遍（设备窗口）** | `data/capture/modulation_precheck_postrotation_20261215/manifest.json`、`data/capture/halfplane_boundary_20261215_y/summary.json`、`data/capture/*/device_release.json`；脚本 `69cdda36`、离线就绪核对 `6429accd` | 调制预检 `PASS`（`R_post=0.8861358661`，P1–P5 通过）；半平面 y 轴 `PUPIL_RADIUS_HARD_FAIL`：两遍 R 226.8885 / 222.4213 px，差 `4.467237186219052 px > 4.0 px`；`d*` 差 0.9082 px 通过、饱和 0、中心先验一致；第一遍 `C5b` 失败（二次/线性半径相对差 11.33% > 10%） | 两台架窗口设备三项均释放；未放宽门限、未重采；硬失败为现行结论 |
| 4 | **既有采集证据离线核验（离线）** | `report/shape_trials/target_phase_existing_analysis_20261215/README.md`（提交 `1ad9d3f0`，6 项单测） | 两次新采集 110 帧与 v4 33 帧逐项一致（最大数值差 0）；预检通过 / 半平面硬失败 / v4 联胜 0/10 均不翻案；零级占比 0.70%–0.85%、与目标框不重叠，离线不能证明抑制可行 | 未占设备；诊断数据与翻案裁定分列 |
| 5 | **#268 零级抑制同曝光配对采集计划与离线准备（离线）** | `docs/dev/plans/zero_order_suppression_same_exposure_pair_20261215.md`、`scripts/slm/zero_order_suppression_pair_20261215.py`（13 项单测，提交 `e0e5f229`）、`data/debug/target_phase_next_capture_20261215/zero_order_design_check.json` | `--design-check` 为 `DESIGN_CHECK_PASS`：1.2 ms / 平场 0.022 ms 外推 ×54.5455、star/cross × `net_tto`/`transfer` 各 5 帧、无 blaze、盘 SHA 仅校验；零级盘与目标框净距 80.8 px | 配置与门限已冻结；未执行 `--device`，待设备放行 |
| 6 | **双权重闭环离线批量回灌（离线）** | `report/shape_trials/dual_weight_offline_20261215/README.md`、`scripts/slm/dual_weight_offline_20261215.py`（8 项单测，提交 `85a1cf28`） | 2 轮 × 8 相位：CV 逐步单调 8/8 通过、A 权判据通过；B 权留出集相对 L1 第 0 轮 `0.6000→0.5495`、第 1 轮 `0.5495→0.5869`，第二轮不劣化失败 | `device_touched=false`；不构成真实闭环采纳证据；阈值未冻结、回放源与评估留出未互斥 |
| 7 | **SLM `ReadDS` 返回 `SLM_NG=1` 离线排查（离线）** | `report/shape_trials/readds_investigation_20261215/README.md`（提交 `65bc6c5e`/`0ab3821e`） | SDK 证据与两次 dump：无显示内存槽时 `ReadDS=1` 属正常，非设备故障；历史 `displayed_memory_number=20` 为先前写相位残留；只读门禁复检 `GATE_EXIT=2`（`-10002` 设备不可达） | 全程无 SDK 写调用、未占设备；验证非 NG 需一次写操作，须用户人工放行 |
| 8 | **单样本/少样本 target→相位适配（离线）** | `data/debug/target_phase_single_sample_20261215/model_space_metrics.json`（提交 `55cd7182`，5 项单测） | cross/star 适配各对另一族 + triangle 测试、60 步微调；冻结三指标联合规则下 `positive=false`，`finetune_only_joint_win` / `adaptation_joint_win` / `vs_transfer_joint_win` 均未成立 | 纯模型空间结果，v4 机上裁决不变；`summary.md` 中文占位符已损坏为 `?`，数值以 JSON 为准 |
| 9 | **#269 PINN-shaper 上游复现与四方法预注册（离线）** | `scripts/slm/pinn_upstream_repro_20261216.py`、`scripts/slm/verify_pinn_upstream_repro_20261216.py`、`tests/ao_shaping/slm/test_pinn_upstream_repro_20261216.py`；报告 `report/shape_trials/pinn_upstream_repro_20261216/README.md`；计划 `docs/dev/plans/issue269_pinn_shaper_four_method_device_comparison_20261216.md` | DT 作者权重与 GS 按 notebook 打印精度一致；DT/星形独立训练远场 Pearson `0.9995462`/`0.999072`；本地发布 artifact 版本 2 | 全程离线、未占设备；v3 光瞳冻结门失败，设备未放行，不能宣告 Goal 完成 |

## 12-15 / 12-16 issue 状态同步

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#267** | 评论，**保持开放** | 新几何调制预检 `PASS`；半平面 y 轴两遍 `PUPIL_RADIUS_HARD_FAIL`（4.467237186219052 px 越 4.0 px、C5b 不稳），门限未放宽、未重采；刀口 v3 在 `s=100` 越包络判 `DESIGN_GATE_FAILED_V3` 且预注册已冻结，r2 device-ready 就绪但未采；110 帧复算不翻案 | [#267 评论](https://github.com/ywzhang909/AO-shaping/issues/267#issuecomment-7744998530) |
| **#266** | 评论，**保持开放** | 2 轮 × 8 相位离线回灌：A 权判据通过、CV 单调 8/8；B 权留出相对 L1 第二轮 `0.5495→0.5869` 不劣化失败；回放非实测、阈值未冻结、往返偏差 7.55715 未修 | [#266 评论](https://github.com/ywzhang909/AO-shaping/issues/266#issuecomment-7744999066) |
| **#268** | 评论，**保持开放** | 同曝光配对计划与门限冻结、`DESIGN_CHECK_PASS`、dry-run 就绪；未执行 `--device`，待用户明确放行 | [#268 评论](https://github.com/ywzhang909/AO-shaping/issues/268#issuecomment-7744999836) |
| **#269** | 新登记，**保持开放** | 固定上游 `fc033986` 的 DT/星形离线复现已完成（作者权重数值逐位一致、独立训练远场 Pearson ≥0.999）；四目标四方法设备对照已预注册，但光瞳冻结门失败、设备未放行，当前不启动采集 | [#269](https://github.com/ywzhang909/AO-shaping/issues/269) |
| **#259** | 评论，**保持开放** | 110 + 33 帧复算最大差 0，半平面硬失败与 v4 联胜 0/10 不翻案；零级占比 0.70%–0.85% 且不与目标框重叠，抑制须下次同曝光实测 | [#259 评论](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7745000400) |
| **#221** | 评论，**保持开放** | v4 冻结三指标判据不放宽、联胜 0/10；单样本/少样本适配模型空间负结果（`positive=false`）；下一重点仍是物理保真与同曝光配对验收 | [#221 评论](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7745000960) |
| #264 / #254 / #247 / #235 等其他开放议题 | 本轮无动作 | 12-15 报告未改变这些 issue 的判据或给出新的实测证据；#268 新计划单独登记，不批量评论 | — |

## 12-16 / 12-17 任务执行情况（当日报告与证据）

> 设备声明：2026-12-16 共三次设备窗口——刀口 v3 首次采集尝试（SLM #1 + Daheng CCD，G5 中止后释放）、刀口 v3 唯一一次冻结重采（SLM #1 + Daheng CCD + 1064 nm 激光，采集后释放）、几何旋转窗口③ B 步重跑（SLM #1 + Daheng CCD + 1064 nm 激光，verdict=PASS 后释放）；三份 `device_release.json` 均显示 slm/cam/laser 已释放。零级抑制配对采集（SLM #1 + Daheng CCD，20 帧）亦已释放。其余条目（曝光策略修订、半平面加密重跑离线诊断、#269 上游复现、#266 离线修复）全程离线、未占设备。本节不授权设备启动。

| # | 工作项 | 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **#268 零级抑制同曝光配对采集（设备窗口，单次放行）** | `report/shape_trials/zero_order_pair_capture_20261216/README.md`（提交 `9b64ceea`） | 1.2 ms 同曝光 star/cross × net_tto/transfer 各 5 帧：R = `0.78025436116834 < 0.90` 零级抑制门通过；`core_cv` 非劣门失败（net_tto `0.1421751597081289` > transfer `0.002647001432099231`），判定 `ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`；饱和 0、独立复算差 0 | 设备窗口（SLM #1 + Daheng CCD，20 帧后已释放）；未放宽门限、未以诊断翻案；不因本报告落地关闭 #268 |
| 2 | **刀口复测 v3 首次上机采集（中止，无扫描帧）** | `report/shape_trials/pupil_knife_v3_capture_20261216/README.md`（提交 `9b64ceea`） | 只读门禁通过后按冻结 wrapper 采集，平场调曝光至 0.068 ms（峰值 3585、饱和 0）后首帧 retake 改为 0.032 ms，wrapper 按 G5 判据中止、退出 2；未产生扫描帧、未进入 G1–G6/V1–V8 判定 | 设备窗口（SLM #1 + Daheng CCD，中止后已释放）；按 v3 冻结不重跑 |
| 3 | **刀口复测 v3 冻结重采（唯一一次，负结果）** | `report/shape_trials/pupil_knife_v3_capture_20261216_retry/README.md`（提交 `4e0f62be`） | 退出码 1、判定 `DESIGN_GATE_FAILED_V3`：G1 失败（Y 轴 `start_is_plateau=false`、`lead_hi=0`、`E[0]/span=0.8715<0.9`）、G6 失败（`|corr_Rs|=0.982997092307062`、`s=132.2497997861805` 越 (5,70)、`se_R=18.55`）、V5 发散，`passed=false` 且 `criteria_judged=false`；G2/G3/G4/G5 通过；独立复算 74 项数值与 G/V 布尔、剖面数组、零级泄漏差值均为 0 | 设备窗口（SLM #1 + Daheng CCD + 1064 nm 激光，采集后已释放）；曝光预调至 0.031 ms 并锁定，**不重采、不降曝光、不补采** |
| 4 | **刀口复测 v3 曝光策略修订与重新冻结（离线）** | `report/shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md`（提交 `9b64ceea`） | 新增 2026-12-16 附文件：扫描前以平场 + X/Y 首点参考帧预调共同不饱和曝光，扫描期锁曝光且禁止 retake，首帧饱和即硬停；G5 窗口/曝光/帧数不放宽，G1–G6 与 V1–V8 不变；离线 dry-run/verify、pytest、py_compile、ruff 已通过 | 纯离线，未占用 SLM/CCD/激光；仍需用户再次人工放行设备，不构成启动授权 |
| 5 | **半平面 y 轴加密重跑离线诊断（离线）** | `report/shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.md`（提交 `00b65ed8`） | 514 扫描帧；两遍半径 230.931757 / 175.712856 px，差 `55.218901 px > 4.0 px`，维持 `PUPIL_RADIUS_HARD_FAIL`；第二遍 C5b `20.362895% > 10%`；5 种 15 px 起点降采样显示半径估计对起点敏感，仅诊断、不翻案 | 纯离线，未占用 SLM/CCD/激光；未放宽门限、未重新冻结 |
| 6 | **旋转后光瞳几何闭环 B/C 复测（设备窗口，PASS）** | `report/shape_trials/pupil_geom_rotation_20261216/README.md`（提交 `d467c70d`） | B 两轴 r50 = 240 / 225 px 互差 15 px（相对大轴 6.25% ≤ 10%）、C 两遍 r* = 540 / 540 px 互差 0 px ≤ 4 px；A 轴映射复用 12-11（比例 7509.0 / 7526.0、交叉分量 1.4% / 4.1%）；verdict=PASS；A→B→C 链路收口 | 设备窗口（SLM #1 + Daheng CCD + 1064 nm 激光，B 步重跑，采集后已释放）；几何线收口，后续设备动作须另行批准 |
| 7 | **#266 双权重闭环离线口径修复与互斥留出复核（离线）** | `report/shape_trials/dual_weight_offline_20261216/README.md`（提交 `4eb3f45c`） | 往返面板↔网格偏差 7.55715 修为 0（按 manifest `checkpoint_sha256` 定位 `grid_size=384` checkpoint）；回放源（train 12 行）与评估留出（validation 12 行）互斥、`holdout_fidelity` 按显式 `split` 取行；B 权采纳守卫（单轮不劣化才采纳）、终态判据改初始→最终采纳前向相对 L1 不升；A 判据通过、回灌数据有效通过 | 纯离线，未占用 SLM/CCD/激光；设计阈值未冻结项标为未定，不构成真实闭环采纳证据；判据未达标前不申请上机 |
| 8 | **#266 双权重闭环阈值冻结与离线复核（离线）** | `docs/dev/plans/issue266_dual_weight_threshold_freeze_20261217.md`、`report/shape_trials/dual_weight_frozen_verify_20261217/README.md`（提交 `5a8f4150`） | 干净基线存档 `data/debug/dual_weight_clean_baseline_20261217/…`（dataset_sha256=`38cb0b7e…`、checkpoint sha256=`562028fe…`）；零余量中位数冻结 T_A=`0.23089722740005592`、T_B=`0.6000237917599613`；S0–S4：A fail（4/8 相位 cv_final>T_A，中位数门槛结构性）、B pass（0.6000→0.5495）、回灌有效 pass、非实机 pass、单调性 undetermined（反弹阈值未冻结）；定向 33 passed + 溯源 4 passed、sync check clean | 纯离线 CPU，未占用 SLM/CCD/激光；不事后调阈值；非真实闭环证据，不申请上机 |
| 9 | **物理保真优先级 1：同相位门控消融（离线）** | `report/shape_trials/phase_gate_ablation_20261217/README.md`（提交 `d1201d8d`） | 四配置消融：仅相位 0.9264/21/28、仅幅度=双门控 0.6518/9/28、无门控近零能量（0.7559/9/28）；权威基线修正幅度门控 0.550→0.6518；相位门控唯一有效贡献；原生像素 EE 列与 CV 双分母并列、两两排序见 §2.2–§2.3；pytest 15 passed、ruff 0、sync check clean | 纯离线，未占用设备；未改冻结判据/实现、未重裁机上候选；诊断口径不构成翻案 |

> 第 8 项：#269 PINN-shaper 上游复现与四方法预注册已由 12-15/12-16 节第 9 行登记（全程离线、未占设备；DT/星形独立训练远场 Pearson `0.9995462`/`0.999072`，四方法预注册已冻结；v3 光瞳冻结门失败，设备未放行）。

## 12-16 / 12-17 issue 状态同步

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#267** | 评论，**保持开放** | 刀口 v3 冻结重采 `DESIGN_GATE_FAILED_V3`（G1/G6 失败、V5 发散、`s=132.2498` 越包络、曝光 0.031 ms 锁定、不重采）；半平面 y 轴加密重跑仍 `PUPIL_RADIUS_HARD_FAIL`（514 帧，两遍 R 差 55.218901 px、第二遍 C5b 20.362895%>10%）；几何旋转 B/C 复测 PASS 收口；v3 门失败离线诊断确认 G1 平台非平坦、G6 半宽杠杆淹没在噪声下、R/s 不可分 | [#267 评论](https://github.com/ywzhang909/AO-shaping/issues/267#issuecomment-7781101641) |
| **#266** | 评论，**保持开放** | 12-17 阈值冻结与离线复核（`5a8f4150`）：干净基线中位数零余量冻结 A=`0.23089722740005592`、B=`0.6000237917599613`，复核 A 如实 fail（4/8 相位高于中位数门槛，结构性）、B pass、回灌有效、单调性仍 undetermined；不事后调阈值、非真实闭环证据、不申请上机 | [#266 评论](https://github.com/ywzhang909/AO-shaping/issues/266#issuecomment-7781102702) |
| **#268** | 评论，**保持开放** | 同曝光配对采集完成：R = 0.78025436116834 < 0.90 零级抑制门过，但 `core_cv` 非劣门失败（net_tto 0.1421751597081289 > transfer 0.002647001432099231），判定 `ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`；未放宽门限、未以诊断翻案，不因本报告关闭 issue | [#268 评论](https://github.com/ywzhang909/AO-shaping/issues/268#issuecomment-7781103574) |
| **#269** | 评论，**保持开放** | 上游复现完成（DT 作者权重逐位一致、独立训练远场 Pearson ≥0.999）、四方法预注册已冻结；v3 光瞳冻结门失败、设备未放行，不启动采集 | [#269 评论](https://github.com/ywzhang909/AO-shaping/issues/269#issuecomment-7781104433) |
| #264 / #254 / #247 / #235 / #259 / #221 等其他开放议题 | 本轮无动作 | 12-16 报告未改变这些 issue 的判据或给出新的实测证据；#267/#266/#268/#269 单列评论，不批量评论 | — |

## 12-17 / 12-18 任务执行情况（当日报告与证据）

> 设备声明：2026-12-17 与 2026-12-18 两个自然日**没有任何设备窗口**——未打开、未占用 SLM #1 / Daheng CCD / 1064 nm 激光，未取 `bench.lock`。本节所列全部工作项均为离线（读已保存产物、训练与评价、文档与预注册）。本节不授权设备启动。

| # | 工作项 | 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **#270 Yan 等（2026）六算法相位恢复复现与迁移（离线）** | `report/shape_trials/yan2026_phase_retrieval_20261217/README.md`、`data/debug/yan2026_phase_retrieval/evidence_index.json`、计划 §1.8/§6.3（提交 `0126d41f`、`feb93d5f`） | PhaseGAN 缩减协议（训练 240 / 封存测试 100）六算法全部完成评估；冻结门限（MAE ≤0.050、SSIM ≥0.900、FRCM ≤0.200 三项同满足）**只有 FourierGSNet 入选**（0.024557 / 0.969208 / 0.132284）；GS direct unrolling FRCM 0.310220、deep-CDI SSIM 0.878864、其余三项均不达标 | 只有诊断筛选意义，不是整形质量；RAF-CDI 需向作者索取、InShaPe 托管站点 403；实机对照未执行，`design_phase` 为上机前须显式标注的恢复网络代理（`surrogate_design=True`） |
| 2 | **#259 物理正向模型假设审计与修正路线（离线）** | `docs/dev/plans/forward_model_physics_audit_20261217.md`（提交 `f8784407`、`bf2d52b1`）；R1 脚本 `scripts/slm/sampling_convergence_audit_20261218.py` | 31 条假设：11 条被实测/源码反证、8 条有证据、12 条无证据；11 条被反证项（单标量离焦、光瞳归一域、零级缺失、跨曝光归一、坐标域混用）已足以解释四类症状且互不冲突。新证据：检查点 `fft_size=1024` 覆盖不了相机全幅所需 ≈2796×2107 频域索引跨度，`padding_mode="zeros"` 使窗口大部分被零填且零填区随 `fft_size` 变化 | 用户五点裁定生效：R1→R2→R3→R6 全离线；R4/R5 只做判据设计；R6 实测层 D4 须待 R1、R3 收口且 R2 曝光归一冻结。`FrozenDefocusForward` 保留为 historical frozen 基线（位级不变），所有新读数两口径并列 |
| 3 | **同相位门控消融离线保真审计** | `report/shape_trials/phase_gate_ablation_20261217/README.md`、`scripts/slm/phase_gate_ablation_20261217.py` | 四配置消融（无/仅相位/仅幅度/双门控）：仅相位是唯一有效贡献（0.9264 / 21/28），仅幅度=双门控 0.6518 / 9/28，无门控近零能量；权威基线由 0.550 修正为 0.6518 | 诊断字段与提案，不改冻结判据、不重裁机上候选 |
| 4 | **#266 判据拆分预注册（离线）** | `docs/dev/plans/issue266_dual_weight_two_criteria_prereg_20261217.md`（提交 `cbe19797`、`5220f462`） | 判据①冻结为 P1 严格逐相位改善（δ/P2 作废）；判据②绝对均匀度 `T_spec` 仍 `undetermined`；原 `T_A`/`A=fail`/`B=pass` 记录原样保留 | 无新数据、无独立重跑；两条判据都需冻结后才可复跑 |
| 5 | **#267 刀口 v4 预注册冻结（离线）** | `docs/dev/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md`（`5655d4c8`、`1e2624e2`）、`pupil_knife_v4_b2_plateau_model_note_20261217.md`、`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py` | `--design-check` 名义 `R262_s40_dome` 全门通过、`R234_s60_dome` 仅 G2 失败（采样不足的正确检出）；`--dry-run` 重放 v3 剖面如实 `DESIGN_GATE_FAILED_V4`；`--device` 采前门禁实测生效（未冻结 / §8 未决定 / 缺 `optical_path_record` 即退出码 2） | 未执行 `--device`；§8 设备放行为「未放行」；逐帧留存约 320 GB 待用户决定 |
| 6 | **#247 补采集预注册 · 连续窗口四段合并手册（离线）** | `docs/dev/plans/issue247_tilt_defocus_recapture_prereg_20261217.md`、`merged_segments_capture_runbook_20261217.md`、编排脚本 `scripts/slm/merged_segments_capture_20261217.py` | #247 观测量/帧数/曝光冻结，分析只做新旧两栏观测、不写几何、不归因；合并手册按「减少光路切换」排序四段并逐段设人工门、任一失败即整轮停止并释放设备 | #247 §4 设备放行仍未勾选；合并手册只做编排、不重写冻结判据；两者都不构成设备授权 |
| 7 | **P4 三路对照相位盘清单预注册（离线）** | `docs/dev/plans/p4_three_route_plate_list_prereg_20261217.md` | 判定「规则不足，不能唯一确定本轮相位盘清单」：缺项 A（新几何标量半径无裁定规则）、B（生成新半径盘缺前置）、C（annular 无种子与 holdout 登记）三者均阻塞 | 未补缺项前不进入连续窗口；star/cross 现有盘全部基于旋转前旧几何（487 px 与 180/220/262 px） |
| 8 | **JEPA 离线仿真复用审计与协议冻结（离线）** | `docs/slm/jepa_sim_audit_20261217.md`、`docs/slm/jepa_sota_survey_20261217.md`、`docs/slm/jepa_offline_protocol_20261217.md`、`docs/slm/jepa_task_a_baseline_note_20261217.md`；代码 `src/ml/jepa/`、`scripts/ml/jepa/`、`tests/ao_shaping/ml/jepa/` | 协议 v1.1 冻结：H1（JEPA 相对基线有可统计分辨优势，Holm 校正 p<0.05 且 Cohen's dz ≥0.3）与 H0 互斥预登记；冻结前三处口径按任务 A 基线实测修正（目标族与尺寸档、teacher 预算归属、主指标改 `shape_sum_delta`）；调研未见面向 optical/AO 的 JEPA 变体 | 纯离线仿真，不占设备；`docs/slm/` 研究线不绑 issue，不作为采集计划 |
| 9 | **设备侧** | — | 两个自然日零设备动作 | 全部 needs-hardware 议题状态无变化，不得按本节推断设备可用 |

## 12-17 / 12-18 issue 状态同步

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#270** | 评论，**保持开放** | 六算法在缩减协议下全部评估，冻结门限只入选 FourierGSNet；迁移范围收窄为单一有效算法；RAF-CDI 需索取、InShaPe 托管 403、实机对照未执行，「实机迁移」一半无证据 | [#270 评论](https://github.com/ywzhang909/AO-shaping/issues/270#issuecomment-7815899236) |
| **#259** | 评论，**保持开放** | 31 条假设审计：11 条被反证已足以解释四类症状；新证据为 `fft_size=1024` 零填区随尺寸变化；五点裁定后 R1 进行中、R2/R3/R6 待启动、R4/R5 只做判据设计 | [#259 评论](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7815900916) |
| **#267** | 评论，**保持开放** | 刀口 v4 预注册已冻结（判据/常数逐字未变，只重构 G1′/G6′），design-check/dry-run 证据就绪；未执行 `--device`，两日零设备窗口 | [#267 评论](https://github.com/ywzhang909/AO-shaping/issues/267#issuecomment-7815912116) |
| **#266** | 评论，**保持开放** | 判据① 冻结为 P1（δ/P2 作废），判据② `T_spec` 仍 undetermined；原 A=fail / B=pass 记录不改不覆盖；无新数据 | [#266 评论](https://github.com/ywzhang909/AO-shaping/issues/266#issuecomment-7815913499) |
| **#269** | 评论，**保持开放** | 本轮只完成离线复现与预注册登记；四方法逐目标设备对照零执行，光瞳冻结门失败、设备未放行，冻结联合判据不放宽 | [#269 评论](https://github.com/ywzhang909/AO-shaping/issues/269#issuecomment-7815914811) |
| **#247** | 评论，**保持开放** | 补采集预注册已批准（观测量表接受、分析按「只补采不改判」执行）；设备放行未勾选；零级可分离性仍无新证据（占比 0.70%–0.85%、不与目标框重叠只说明「不能证明可分离」） | [#247 评论](https://github.com/ywzhang909/AO-shaping/issues/247#issuecomment-7815927110) |
| **#268 / #264 / #254 / #235 / #221 等其他开放议题** | 本轮无动作 | 12-17 / 12-18 报告未改变其判据或给出新的实测证据；两日零设备窗口，#268 仍待放行 | — |

**关闭判定（本轮无一关闭）**：开放议题中没有任何一条同时满足「自述完成口径已达成」与「证据已入 `report/`」。被设备阻塞的 #270、#269（实机对照）、#247、#267、#268、#264、#254 及全部 needs-hardware 条目都缺设备侧证据，按「未过即未过」不予关闭；研究线 #262、#263 仍在进行中。关闭只有一种合法前提：issue 自述判据由实测或离线证据逐项满足，并在 issue 内留评论逐项说明证据位置。

## 12-18 / 12-19 任务执行情况（当日报告与证据）

> 设备声明：2026-12-18 共四类设备占用——① #270 单面板原子采集（SLM #1 + Daheng CCD，四块面板逐块原子采集后释放，`panel_atomic/<session>/device_release.json`）；② 刀口 v4 低曝光重做 P1 预检 #1–#7 各轮（SLM #1 + Daheng CCD + 激光，#6 驱动板不应答、#7 断电重置后通过）；③ 刀口 v4 低曝光重做设备轮 1 / 轮 2（两次补采尝试，分别被平场冻结门控与 SLM #1 驱动板不应答硬停）；④ 刀口 v4 低曝光重做 P2 采集（19:03 启动，22:51 USB `-10032` 中止，`device_release.json` 全 true）。另有 MiiCam 开窗实测占用 MiiCam IUA4100KPA（未占 SLM / 激光 / 变形镜）。其余任务（R1/R2/R3/R5、JEPA、蚊子门控、合并采集诊断、登记修正、周报、冻结指纹）全程离线。本节不授权设备启动。

| # | 工作项 | 证据 | 裁定 | 状态边界 |
|---|---|---|---|---|
| 1 | **#267 刀口 v4 低曝光重做：P1 预检 #1–#7 与设备轮 1/2 两次硬拦截** | `docs/logs/software-infra/20261218.md`、[`pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md`](pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md)、`data/debug/pupil_knife_v4_replan_20261218/device_20261218T050059Z`、`device_20261218T062558Z`、`P1_probe_v7/probe_exposure_plan.json`（提交 `47bafdd0`、`1a4ce617`、`a8fbdbb3`、`aba2d846`） | 设备轮 1：采前平场冻结门控失败（peak 3610 > 3450，未进扫描）；设备轮 2：SLM #1 驱动板不应答，开跑前硬失败；P1 #7（断电重置后）：0.025 ms 平场 2894（sat=0，在 `[2050,3450]`）、首点扫描帧 1960（sat=0），`pass=true`，两轴一阶参考位移 239.2/233.2 px（≥150 px） | 设备窗口；两次硬停后 #7 通过并选定曝光 0.025 ms；设备轮 2 后驱动板需物理断电重置 |
| 2 | **#267 刀口 v4 低曝光重做 P2 采集中止（USB `-10032`）** | [`report/shape_trials/pupil_knife_v4_replan_abort_20261218/README.md`](../../../report/shape_trials/pupil_knife_v4_replan_abort_20261218/README.md)（提交 `2d204cce`）、[`pupil_knife_v4_replan_p2_diagnosis_20261218.md`](pupil_knife_v4_replan_p2_diagnosis_20261218.md)（`a5a8896c`）、`pupil_knife_v4_replan_abort_diagnosis_20261219.md`（`2c45a5e4`） | 采集在 X=192/243、Y=0/243 时 SLM 内存写入 USB `-10032`（内存槽 #30）中止；X 轴 192 均值/方差帧落盘、Y 轴 0 帧，无完整边沿剖面、**无任何门控可判**；`finally` 干净释放（22:51:29，slm/cam/lock 全 true）；23:12 复测 `-10002 未找到USB设备`，当日第二次同类间歇性 USB 故障；不重跑、不降阈值、未删帧 | `blocked-on-hardware`（SLM #1 驱动板间歇 USB 故障，需断电重置后重跑 P1）；`manifest.finished=null` |
| 3 | **刀口 v4 采集循环离线加速 + 中止/二轮离机分析归档** | [`pupil_knife_v4_capture_optimization_20261219.md`](pupil_knife_v4_capture_optimization_20261219.md)（`7e2259bf`、`1346d481`）、`pupil_knife_v4_capture_optimized_20261219.py`、`pupil_knife_v4_capture_equivcheck_20261219.py`、`pupil_knife_v4_analyze_abort_20261218.py`、`pupil_knife_v4_analyze_pass2_20261219.py`、`render_pupil_knife_v4_three_panel_20261218.py`（`bd65efd4`） | 逐点单传输/dwell、逐帧保持饱和硬停；已采 192 帧离线复核范围与强弱证据补充；探测数据压缩归档 | 纯离线，不改门控；机上等价性验证脚本就绪 |
| 4 | **#259 R1 采样收敛审计** | [`report/shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md`](../../../report/shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md)（`9eb16e56`、`c3ddcdf9`）、`scripts/slm/sampling_convergence_audit_20261218.py` | G1 采样密度收敛通过（48 帧逐帧最大相对变化 1.79e-3 < 0.02）；G2 控制网格收敛**按字面判据不通过**（16/48 帧相对变化 ≥0.01、最大 0.218；绝对差最大 1.84e-4、两档预测相关 0.99997），判据在近零 Pearson 上退化、原始形态不复用；用户裁定取记录性结论：维持不通过、判据退化登记 §3.1、target-Pearson 仅作诊断补充 | R1 未双通过→**不申请上机**，后续引用须带限制条件；两口径并列不翻 v4 机上裁决 |
| 5 | **#259 R2 观测方程 + R3 坐标契约 + R5 判据草案** | [`report/shape_trials/r2_r3_contract_20261218/r2_r3_contract_20261218.md`](../../../report/shape_trials/r2_r3_contract_20261218/r2_r3_contract_20261218.md)、[`report/shape_trials/r5_psf_criteria_design_20261218/r5_psf_criteria_design_20261218.md`](../../../report/shape_trials/r5_psf_criteria_design_20261218/r5_psf_criteria_design_20261218.md)（`0f20040d`、`3b262b7a`、`3ed486cb`） | R2 候选峰高失配归因改为「形状为主 + 计数域饱和截断叠加」（0.1 ms×35848.31×2.8566+0.3159=10240.7，按 4095 截断后峰仍 +93.4%，p99 −1.7%、mean +22.6%、rms 252 vs 未截断 362；实测 r≤20 占 32.9% 能量 vs 候选 98.0%）；H1 只换标签矩阵不动 origin 仍对、H2 需整体重做几何标定（A1/A3 自洽但 A4 断裂，判别只需单轴 ramp 各一帧、需放行设备）；R3 角度 90.077° 坐标契约通过、轴交换只登记不改冻结矩阵；R5 验收区间 `[0.8,1.25]` 改判 `undetermined`（无实测来源，D2 前不得当冻结判据） | 纯离线；两口径并列；未改数值与冻结判据 |
| 6 | **#270 Yan 单面板原子采集（上机证据说明）** | [`issue270_bench_evidence_note_20261218.md`](issue270_bench_evidence_note_20261218.md)（`ef6120c7`）、`report/shape_trials/yan2026_phase_retrieval_20261217/report.md` §4（`b72bf499`）、`data/debug/yan2026_phase_retrieval/panel_atomic/summary_20261218.json` | 几何稳定性成立（black 跨会话峰位 dy=0/dx=1 px）；`zerosquare` 只压峰值不搬零级（峰值 2712→426，峰位仅移 1 列，bbox 仍在 black 足迹内）；**`gssquare` π 常数位移假设被证伪**（峰位 (1159,1272) vs black (1159,1273) 几乎同位，按 S=7739 cam px/周期应移约 3869 px）；`flat` 峰值比 0.504 为轴上相消而非搬移；代理相位与黑参考几乎等同（峰值 2881 vs 3464、target Pearson ≈ −0.006）；方孔单点诊断相机自动压曝光 0.05→0.036 ms，实测 PIB 0.064（模型 0.922） | 设备窗口；未取得整形质量证据、§1.8 实机部分仍未通过；不据此放宽口径 |
| 7 | **合并连续采集段 2 四块冻结相位盘登记修正与复现** | [`merged_segments_capture_diag_AB_20261218.md`](merged_segments_capture_diag_AB_20261218.md)、[`merged_segments_capture_plate_reproduction_20261218.md`](merged_segments_capture_plate_reproduction_20261218.md)、[`merged_segments_capture_plate_registration_correction_20261218.md`](merged_segments_capture_plate_registration_correction_20261218.md)、[`merged_segments_capture_plate_restore_record_20261218.md`](merged_segments_capture_plate_restore_record_20261218.md)、[`merged_segments_capture_readonly_diagnostics_20261218.md`](merged_segments_capture_readonly_diagnostics_20261218.md)、[`merged_segments_capture_g1_optical_path_record_template_20261218.md`](merged_segments_capture_g1_optical_path_record_template_20261218.md)、[`merged_segments_capture_onsite_checklist_20261218.md`](merged_segments_capture_onsite_checklist_20261218.md)、[`merged_segments_capture_unattended_runbook_20261218.md`](merged_segments_capture_unattended_runbook_20261218.md) | 四盘 SHA-256 **全部逐位复现/核对一致**：`net_tto` 两盘从 git blob `841ea654` 恢复、`transfer` 两盘用冻结 `gray993()` 量化作用于源相位盘 `data/debug/target_phase_offzero_20261211/phases/{cross,star}_transfer_phase_rad.npy`；登记路径修正到经验证存在路径；同名不同批次不得顶替；**无需重新预注册、无需重新上机生成** | 只读/登记层修正，未重算相位、未改任何 `.npy`；设备未打开、未取锁、未发起 `--live`；P4 缺项未补齐前不进窗口 |
| 8 | **CCD 硬件开窗修复（MiiCam `put_Roi` / `get_FinalSize`）** | 提交 `6c503cda`、`scripts/ccd/miicam_roi_{diag,fps,fps2,fps3}_probe.py`、`src/ao_shaping/drivers/ccd/miicam/driver.py` | `put_Size(w,h)` 只接受设备枚举分辨率档、非枚举档抛参数错误被 except 静默拉回全帧 → 改 `put_Roi(x,y,w,h)` 并 `get_FinalSize()` 取实际出帧形状；实测 2688×1520 与 1344×760/672×380/160×120/64×64 帧间隔**恒为 12572 us（79.542 fps）**，开窗不加速（1.00×），2×2 binning 同 1.00×；20 ms 时 20041 us 由曝光钳住（分界约 12.5 ms）；**提采集率只能降曝光，不能靠开窗** | 设备（MiiCam 仅此）；`tests/ao_shaping/drivers/ccd` 534 passed 2 skipped；2026-12-18 前所有 MiiCam `reset_window` 请求都未落地、实采全帧，分析口径不受影响 |
| 9 | **JEPA 离线任务 A/B** | [`report/shape_trials/jepa_offline_task_a_slm_shaping_20261218.md`](../../../report/shape_trials/jepa_offline_task_a_slm_shaping_20261218.md)、[`jepa_offline_task_b_dm_wfless_20261218.md`](../../../report/shape_trials/jepa_offline_task_b_dm_wfless_20261218.md)（`605017d8`）、`docs/slm/jepa_code_freeze_20261218.md`、`jepa_task_a_metric_reference_20261218.md`（`f48aa531`） | 任务 A：**监督 U-Net 唯一显著优于所有传统基线**（相对平场中位 +0.1123，31/36，p=8.7e-06，dz=1.14；相对 20 步 SPGD +0.0597，29/36，p=6.6e-05）；JEPA 表征探针无差别（p=0.50）记 H0；潜世界模型臂显著优于平场但**去掉动作分支后结果不变**（−0.2470 vs −0.2476），收益不归给动作条件；任务 B：成对扰动 SPGD(B1) 最优（ΔStrehl 中位 +0.0191，93/100 配对为正），JEPA 系列记 H0 负结果 | 纯离线仿真，未占用任何物理设备；`docs/slm/` 研究线不绑 issue |
| 10 | **蚊子追踪动态门控 A/B/C** | [`report/shape_trials/mosquito_tracker_dynamic_gate_ABC_20261218.md`](../../../report/shape_trials/mosquito_tracker_dynamic_gate_ABC_20261218.md)（`25ba3bbe`）、`…_ABC_20261218.metrics.json` | 方案 A 动态门控参数自适应：确认率 30%→**98.95%–99.47%**；方案 B/C 受不变式屏蔽——静态残差门限下界 8 严格大于曝光守卫阈值 6，守卫不触发范围内无法翻转检测；真实视频背景纯黑、增益恒 1.0，同样无法验证 B/C | 纯离线机制回归测试；B/C 在当前设计下不可验证 |
| 11 | **周报 12-14–12-18** | [`report/shape_trials/weekly_shaping_summary_20261214_20261218.md`](../../../report/shape_trials/weekly_shaping_summary_20261214_20261218.md) | 汇总本周 19 份报告与运行记录；本周实机放行 6 次（12-16×3、12-18×3：单面板原子采集、刀口设备轮 1/轮 2 硬停）；**几何标定线收口、整形质量线仍无可用信号**；设备可用性开始成为独立拦截点；扣台基/扣零级诊断口径一律与冻结判据并列、不构成翻案 | 转录/交叉引用，数值以各子报告与 `data/` 原始帧为准 |
| 12 | **冻结代码指纹清单与笔误更正** | 提交 `f48aa531`、`docs/slm/frozen_code_fingerprint.txt` | JEPA 协议/实现/统计代码冻结清单落盘并更正三处笔误哈希 | 纯离线；研究线内部登记，不绑 issue |

## 12-18 / 12-19 issue 状态同步

| Issue | 动作 | 理由摘要 | 评论链接 |
|---|---|---|---|
| **#267** | 评论，**保持开放** | 低曝光重做 P1 #7 通过后 P2 采集中止（USB `-10032`，X=192/243、Y=0/243，无门控可判）；设备轮 1/轮 2 两次硬停（平场越界 3610>3450、SLM 驱动板不应答）；采集循环离线加速与 192 帧离线复核完成；不重跑、不降阈值；设备侧阻塞（SLM #1 驱动板间歇 USB 故障，需断电重置后重跑 P1） | [#267 评论](https://github.com/ywzhang909/AO-shaping/issues/267#issuecomment-7849630576) |
| **#259** | 评论，**保持开放** | R1 G1 通过/G2 字面不通过（近零 Pearson 退化已登记 §3.1，R1 未双通过→不申请上机）；R2 候选峰高失配归因改为形状为主+计数域饱和截断叠加；R3 角度 90.077° 坐标契约通过、轴交换只登记不改冻结矩阵；R5 验收区间 `[0.8,1.25]` 改判 `undetermined`；两口径并列不翻 v4 机上裁决 | [#259 评论](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7849631226) |
| **#270** | 评论，**保持开放** | 12-18 单面板原子采集上机证据说明：四块设计面板都没有把零级搬出画面、π 常数位移假设被证伪；未取得整形质量证据、§1.8 实机部分未通过；RAF-CDI 需向作者索取、InShaPe 托管 403 未解除，实机迁移仍半无证据 | [#270 评论](https://github.com/ywzhang909/AO-shaping/issues/270#issuecomment-7849631861) |
| **#268** | 评论，**保持开放** | 合并连续采集段 2 四块冻结相位盘登记路径修正、四盘 SHA-256 逐位复现/核对一致（transfer 用源相位盘重建、net_tto 从 git blob `841ea654` 恢复）；12-16 判定 `ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED` 不改；配套 7 份文档落地；P4 缺项 A/B/C 未补齐前不进窗口 | [#268 评论](https://github.com/ywzhang909/AO-shaping/issues/268#issuecomment-7849632532) |
| **#266 / #269 / #247 / #264 / #254 / #235 / #238 / #221 等其他开放议题** | 本轮无动作 | 12-18 / 12-19 证据未改变这些 issue 的判据或未给出新的实测证据（#266 判据②仍 undetermined、#269 光瞳冻结门仍失败、#247 设备放行仍未勾选） | — |

**关闭判定（本轮无一关闭）**：#267 无门控可判且设备阻塞（`-10002` 驱动板消失）；#259 R1 未双通过、R2–R6 未收口；#270 实机对照与数据阻塞（RAF-CDI/InShaPe）未解除；#268 12-16 判定为不支持且 P4 缺项未补；其余需设备。全部不符合「issue 自述判据由实测或离线证据逐项满足且证据入 `report/`」的关闭前提，故不关闭、不因报告落地或时间流逝关闭。

## 当前下一工作块（按依赖排序）

> 更新于 2026-12-19。12-18 设备日（四类占用）后：离线线完成 R1/R2/R3/R5 判据设计、JEPA 任务 A/B、蚊子门控 A、合并段 2 登记修正与复现；设备侧 #267 P2 采集中止（USB `-10032`）且 SLM #1 驱动板间歇 USB 故障需断电重置，#270 单面板原子采集否证 π 常数位移假设。另：蚊子追踪动态门控方案 A 确认率 30%→98.95%–99.47%，B/C 受不变式屏蔽无法验证；CCD 开窗改走 `put_Roi`，实测开窗不加速帧率（恒 12572 us/帧，提采集率只能降曝光）。优先级维持「离线可证伪的先做、设备恢复后再做」；冻结判据一律不退。

1. **#259 R1 采样与孔径数值收敛（已完成；离线记录性结论）**：`scripts/slm/sampling_convergence_audit_20261218.py` 已在冻结检查点上跑完（`report/shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md`）：G1 采样密度通过（48 帧逐帧最大相对变化 1.79e-3 < 0.02）；G2 控制网格收敛**按字面判据不通过**（16/48 帧相对变化 ≥0.01，近零 Pearson 退化、绝对差峰值 1.84e-4），用户裁定维持不通过、判据退化登记 §3.1 且原始形态不复用；R1 未双通过→**不申请上机**，target-Pearson 只作诊断补充，不翻 v4 机上裁决。
2. **#259 R2 观测方程与曝光归一（离线设计完成，抓数仍待实测）**：`report/shape_trials/r2_r3_contract_20261218/r2_r3_contract_20261218.md` 已落观测方程与候选峰高失配归因：**形状为主 + 计数域饱和截断叠加**（0.1 ms×35848.31×2.8566+0.3159=10240.7，按 4095 截断后峰仍 +93.4%，p99 −1.7%、mean +22.6%、rms 252 vs 未截断 362）；H1 只换标签矩阵不动 origin 仍对，H2 需整体重做几何标定（A1/A3 自洽但 A4 断裂），判别只需单轴 ramp 各一帧、需放行设备。dark / bias 仍必须是独立测量，不得拟合成自由参数；R2 冻结是 R6 实测层 D4 的前置条件。
3. **#259 R3 坐标域契约（离线草案完成）**：R3 坐标契约读数已录入 `r2_r3_contract_20261218.md`（角度 90.077° 等通过；轴交换只登记、不改冻结矩阵）；与 R1 一起构成 R6 实测层的收口条件，跨轴判别仍待实测。
4. **#259 R4 / R5 判据设计（R5 草案完成，R4 待）**：R5 草案见 `report/shape_trials/r5_psf_criteria_design_20261218/r5_psf_criteria_design_20261218.md`，其验收区间 `[0.8,1.25]` 无实测来源，已改判 `undetermined`、D2 前不得当冻结判据，D2 后按每点 3 帧重复性从零确定；R4 零级相干性的替换采纳门槛三项仍需同时满足，差异不显著即停、不申请 D3。
5. **#267 刀口 v4 低曝光重做（设备；P2 中止，待设备恢复后重跑 P1）**：`pupil_centre_knife_recheck_prereg_v4_20261217.md` 冻结、`--design-check` 名义 `R262_s40_dome` 全门通过、`--dry-run` 如实 `DESIGN_GATE_FAILED_V4`；`--device` 的采前门禁已实测生效。12-18 设备轮 1 平场冻结门控失败（peak 3610 > 3450，未进扫描）、设备轮 2 SLM #1 驱动板不应答硬停；断电重置后 P1 #7 通过（0.025 ms 平场峰值 2894、sat=0、首点 1960、两轴一阶参考位移 239.2/233.2 px ≥150），P2 于 19:03 启动、22:51 在 X=192/243 处因 SLM 写相位 USB `-10032`（内存槽 #30）中止，Y=0/243；X 轴前 192 点落盘、无完整边沿剖面、**无门控可判**；`finally` 干净释放（`device_release.json` 全 true），23:12 复测 `-10002 未找到USB设备`，须物理断电重置驱动板后重跑 P1。采集循环离线加速方案与等价性校验脚本已就绪（`pupil_knife_v4_capture_optimization_20261219.md`）。不重跑、不降阈值、未删帧；v3 `DESIGN_GATE_FAILED_V3` 与半平面 y 轴 `PUPIL_RADIUS_HARD_FAIL`（4.4672 px > 4.0 px）仍是现行结论。
6. **#270 FourierGSNet 上机闭环候选（设备；12-18 单面板原子采集未取得整形质量证据）**：仅 FourierGSNet 进入有效算法注册；上机只检验「代理相位经冻结几何上屏后远场是否有结构」，措辞必须带 `surrogate_design=True` 标注，不构成整形质量结论。12-18 单面板原子采集（`issue270_bench_evidence_note_20261218.md`、`report/shape_trials/yan2026_phase_retrieval_20261217/report.md` §4）确认几何稳定（black 跨会话峰位 dy=0/dx=1 px）、`zerosquare` 只压峰不搬零级、`gssquare` π 常数位移假设被证伪、代理相位与黑参考几乎等同（target Pearson ≈ −0.006），§1.8 冻结门禁实机部分仍未通过；RAF-CDI 需向作者索取、InShaPe 托管 403 未解除前不启动跨数据集对照。
7. **#247 倾斜/离焦补采集（设备，预注册已批准，待放行）**：观测量表与回文序列已冻结，只做新旧两栏观测记录、不写几何、不归因；其零级相干性判别归属 R4 判据设计，不得在本轮顺手做强度模板扣除。
8. **连续窗口合并执行（设备，待放行）**：`merged_segments_capture_runbook_20261217.md` 已定段序与人工门；12-18 再落 8 份配套件（诊断 A/B、G1 模板、现场清单、段 2 相位盘登记修正/复现/补回记录、只读诊断清单、无人值守手册）；段 2 四块冻结相位盘登记路径修正并逐位复现/核对一致（`transfer` 用源相位盘按冻结 `gray993()` 重建、`net_tto` 从 git blob `841ea654` 恢复），**无需重新预注册或重新上机生成这四块盘**；但 P4 三路对照因缺项 A（新几何标量半径无裁定规则）、B（新半径盘缺前置）、C（annular 无种子与留出登记）未补齐仍不得进入窗口——先补缺项再排段。
9. **#266 双权重判据补齐（离线）**：判据① 已冻结为 P1；判据② `T_spec` 等物理审计给出均匀度的物理/应用约束来源后再定，在此之前不取数、不从基线分布反推；两条冻结前不得复跑。
10. **#269 四方法逐目标设备对照（设备，阻塞）**：冻结联合判据不放宽；光瞳冻结门通过且 #267 收口后才可启动。
11. **#268 / #254 / #235 / #238 / P4·P5 等其余设备项**：等光瞳门与曝光方案（`共同曝光方案重定与平场饱和诊断`）结论后再排窗口；12-18 段 2 四块冻结相位盘登记修正与离线复现已归档（#268 无新采集、冻结判定不变）；关闭只有一种前提——issue 自述判据逐项满足且证据入 `report/`。
12. **JEPA 离线研究线（离线，无设备依赖）**：协议 v1.1 已冻结，12-18 任务 A/B 报告落地（任务 A 仅监督 U-Net 显著有效、31/36、p=8.7e-06，JEPA 探针无差别记 H0；任务 B 成对扰动 SPGD(B1) 最优、ΔStrehl 中位 +0.0191、93/100 配对为正，JEPA 系列记 H0 负结果）；`docs/slm/frozen_code_fingerprint.txt` 冻结清单落盘；结果只进 `docs/slm/` 与独立目录，不与设备数据混报。

## 单次采集计划入口

具体某轮的预注册 / 判据 / 门禁见本目录 `issue*_<语义>_<date>.md`（各绑一个 issue，见
[`issue_manifest.json`](issue_manifest.json)）。**采集前冻结判据**。
13. **#268 零级抑制同曝光配对采集（设备，待放行）**：计划与门限已冻结、`--design-check` PASS、dry-run 就绪；按 1.2 ms 同曝光、0.022 ms 平场外推 ×54.5455、star/cross × `net_tto`/`transfer` 各 5 帧执行，只校验 v4 相位盘 SHA、不生成新盘；饱和即拒收；未放行不得执行 `--device`。
14. **SLM `ReadDS` 判读口径（离线结论，待用户决策）**：`SLM_NG=1` 在无显示内存槽时属正常，非设备故障；只读门禁复检 `-10002` 设备不可达。若需验证非 NG，须用户人工放行一次写操作；否则改门禁判据而非为门禁上机写相位。
15. **单样本/少样本 target→相位负结果归档（离线）**：`model_space_metrics.json` 中 `positive=false`、三指标联合胜利均未成立；`summary.md` 中文占位符已损坏为 `?`，后续引用数值以 JSON 为准；不启动上机轮次。

16. **#270 Yan 等（2026）六种相位恢复算法复现与迁移协议冻结（离线，未占设备）**：计划 `issue270_yan2026_phase_retrieval_protocol_20261217.md` 冻结 PhaseGAN 缩减协议（训练 240/测试 100）、种子、评价定义、容差与停止规则；RAF-CDI 与处理后的 InShaPe 数据公开归档不可达，实机未放行未启动。

17. **#267 光瞳中心刀口复测 v4 预注册（已冻结，2026-12-18；设备未放行）**：`docs/dev/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md` 已由用户批准冻结（指令「批注冻结，准备好上机代码」），判据/常数/扫描逐字未变：近侧外留 500 px、三半宽 {32,96,160}、8 px 步长、243 点/轴、K=64、曝光继承 v3 冻结 0.031 ms；§9 收口与同目录离线协议（W=420/820 双窗，未获批）的常数冲突，设备采集按已冻结文件执行。`docs/dev/plans/pupil_knife_v4_b2_plateau_model_note_20261217.md` 提供 gain2 平台模型与 G1′/G6′ 依据。`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py` 就绪：`--design-check` 名义 `R262_s40_dome` 全门通过（`R234_s60_dome` 仅 G2 失败，为采样密度不足的正确检出），`--dry-run` 重放 v3 冻结剖面如实 `DESIGN_GATE_FAILED_V4`（G1′ Y 轴平台 ptp 0.134–0.136 > 0.10、G3 无 h160、G6′ Y 轴 W_rel −7.92%/−9.75% 超 5%；X 轴 G1′/G6′ 通过）。`--device` 采前门禁已实测生效：预注册未标冻结、§8 留存行仍为「未决定」、缺 `--optical-path-record`（须 `probe_status=ok`）任一即退出码 2，不导入设备依赖；一级峰位移冻结下限 150 cam px。原始单帧逐帧留存（约 320 GB）仍待用户决定，设备放行未授予。