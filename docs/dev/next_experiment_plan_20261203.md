# 下一阶段实验计划（2026-12-03）

> 承接 12-02 计划（已并入本文件 §2.1）与 [`agent_notes_20261203.md`](../logs/software-infra/agent_notes_20261203.md)。
> 本文按 `report/`、`data/` 与 git 提交汇总当天任务，同步 issue 状态，并给出下一工作块；**不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权**。
> 设备声明：撰写本文、扫描报告与 issue 全程离线，未占用 SLM / CCD / 激光。当天确有多段设备会话：Step C 闭环 13:20:59–13:21:20 UTC（SLM #1 / CCD `daheng:0` / 激光，持锁 21.447 s）、路线 (b) 短闭环 20:13:06–20:17:28 +08:00（SLM #1 + Daheng CCD）、E1 run6/run7 采集（各见 `device_lock.json`）；占用与释放以原始锁记录为准。

## 0. 当日执行情况

| 工作项 | 交付 / 证据 | 裁定 | 状态边界 |
|---|---|---|---|
| ✅ **已完成** · 受照光瞳判据复盘 | `src/ao_shaping/tools/slm/panel/beam_extent.py`；`tests/ao_shaping/tools/slm/test_beam_extent_sweep.py`；`report/shape_trials/pupil_extent_20261202/` | `argmin_first_minimum` 为有效判据；`floor×1.10` / `floor×1.01` 误触发已弃用；14/14 回归通过，原始证据 SHA256 未变 | 离线复算，不新占设备 |
| ✅ **已完成** · 12-02 光瞳结论回填 | 12-02 计划 §0.1（已删除，结论见本文件 §0.1）；`agent_notes_20261203.md` §1 | 取小轴 **R=262、span=524**（整数口径；原始 262.5 → 525）；过期 90 px 标注作废 | 后续口径须同时申报 onset 阈值与步长 |
| ✅ **已完成** · MIL transfer 报告回填 | `report/shape_trials/mil_transfer_loop_20261130/mil_transfer_loop_20261130.md` | build 中位 0.935→0.245 s（3.8×）、total 2.504→1.659 s（1.51×）、loss 0.84 s 不变；孪生默认 2.740→0.902，9/9 门禁通过；实测 10 轮 measured 2.418→2.138（-11.6%） | `span=110` / 控制网格 384 与实测光瞳 262/524 不一致，未修正；不宣称效率收益 |
| ✅ **已完成（离线）** · E1 β 塌缩根因与编码修正 | `beta_rootcause_and_fix_20261203.json`；commit `85a108d3` | 物理 2π 灰度 993 与编码满量程 1023 的固定 pedestal 是根因；`pred × k(amp)/k(design_amp)` 修正后 run3/run4 离线回放中位 β 均落 `[0.75,1.25]`；排除包裹相位、远场饱和、曝光/裁剪、参考帧误配 | 仅离线；run6/run7 未给出稳定帧验证 |
| ❌ **未通过** · run6 编码修正复核 | `run6_verdict_20261203.json`；`run6/sample_*.npz`；`run6_probe.log` | β=0.539/0.700/0.719、cosine=0.875–0.919、diff_snr=1.2–2.6 均未过；根因为同探针 5 帧起伏 6–11%，非编码修正错误；参考漂移 0.753 px、饱和 0、设备释放 | 不能作为编码修正成功或失败的最终证据 |
| ✅ **已完成** · 面板态只读 dump | `run6/panel_dump/20261203T112002Z/panel_state_dump.json` | SLM #1 身份/寻址 128/128 ok，1 项 `display_info` 读失败，波长 1064 nm | 只读，无写入 |
| ◐ **部分通过** · Step C 闭环验收 | `report/shape_trials/stepC_closed_loop_acceptance_20261203.md`；`data/debug/grid1920_recalibration_20261203/session_20261203_132059/` | 协议、逐次写入—采集对应通过；模型契合度未通过：首路径点 `waypoint_blocked`，corr 0.8326→0.7586，cv_pred 0.7359 vs cv_target 1.6813；exit 3 | 未回零、未改激光状态，已释放 |
| ✅ **已完成（离线）** · 路线 (b) 几何口径收敛 | `pupil_b_calibration_20261203/post_experiment_20261203.md` | 旧门控把高斯腰斑 524 误当硬边孔径半径；改用 `aperture_radius_panel_px=262` 后门控通过、`fit_rms=4.6%`，FOV 比值 2% 吻合；tilt 斜率 0.13× 判损坏、推荐 7.2531 | PowerShell 退出码 1 仅来自 stderr 重定向告警；该阶段未写入运行路径 |
| ◐ **混合结果** · 路线 (b) 短闭环 | `pupil_b_shortloop_20261203/shortloop_20261203.md`；`data/model_in_loop_hw/bench_geometry.json` | 几何写入后 CV 1.1787→1.0166、flatness 0.1852→0.2111，loss 10.5395→0.4207；但 40×40 ROI 的 EE 0.00814→0.00503；中心尖峰被摊开，未收进目标方形区 | 不宣称方形整形成功；设备正常释放、无残留锁 |
| ✅ **已完成** · 改进点证据回放 | `pupil_b_shortloop_20261203/evidence_20261203.md`（6/6 PASS） | 五项算法/实现改进与一项设备效果均写成可执行断言，逐项校验 diff 存在与运行产物生效；EE 下降如实记录 | 只读脚本，不占设备 |
| ✅ **已完成** · 帧判据冻结与离线重判 | `docs/dev/frame_stability_criterion_frozen_20261203.md`；`frame_judgement_20261203/judgement_report_20261203.md`；commit `3129eeb8` / `bc1671ed` | σ_floor=0.0392、T_effect=0.1175（B=2000、seed=20261203）；4 个平相位批次旧门槛 3/4 未过、新判据 4/4 通过；run3 块放行 2/18→3/18 | 冻结后不得改阈值；物理预测模型重拟合阻塞 |
| ❌ **未通过** · run7 重采与判读 | `run7/frame_stability.json`；`run7/amplitude_abba_analysis.md`；`run7/device_lock.json` | run7 已实际采集并正常释放（持锁 946.842 s）；但 18/18 块未过旧 0.03 门槛，E1 `gradient_usable=false`；SDK 报设备被占而锁为空，记录提示需物理断电重置 | 清单 `run7_bench_checklist_20261203.md` 此前标为「离线备妥」，状态已被实际采集结果取代 |
| ✅ **已完成** · 判据未修复证明 | `frame_judgement_20261203/judgement_report_20261203.md` §4；commit `ab6ba24d` / `dbf29fb2` | 无 train 划分，4 方向对 7 模式欠定；只做重判，未做重拟合 | 重拟合需先完成 train 划分采集与索引核对 |
| ◐ **代码/数据已落地，报告缺失** · phase_speed / 灰度翻转扫描 | commit `8dbfe281` / `e164b032` / `349ae4f9` / `85813cd1` / `f9ec457f`；`data/debug/flip_gray_sweep_20261203_*` | SLM/CCD 触发接口、显式曝光、12-bit/斜率稳定判据，双通道 annulus 比值消乘性共模闪烁；未见正式文字报告 | 数据目录存在，不等于结论成立 |
| ✅ **已完成（待核对）** · train 划分采集准备 | `docs/dev/train_split_capture_checklist_20261203.md`；commit `dbc22c5f` / `995d6b7c`；`data/debug/slm_transfer/b1_single_mode_train_20261203/`（187 文件 / 3.48 GB） | 采集脚本加 `--split`，清单含双相机索引核对；原始样本/config/manifest/probe 已落盘 | 仍未完成索引核对，不能据此重拟合 |
| ✅ **已完成（未跟踪）** · 处理后端逐帧耗时 | `report/benchmarks/dual_spot_fsm_processing/dual_spot_fsm_processing_performance.md` | 全帧 uint8：cython 4.78×；全帧 uint16：numba 4.74×；ROI uint8：numba 3.94×；ROI uint16：numba 3.04× | 固定种子可复现；原始计时表未单独落盘，报告未跟踪 |
| ✅ **已完成** · issue #260 估计器实现 | commit `addf8748`；`src/ao_shaping/utils/image/direction_metrics.py`；判读脚本 schema/2 | β CI、模板一致性门、鲁棒帧加权、帧预算已实现；34 项聚焦测试通过；run3/run6 回放符合验收口径 | L2 前置条件未解除，issue 不关闭 |

> 注：`agent_notes_20261203.md` 写于上午，仅覆盖前 10 项中的上午部分；路线 (b)、run7、train 划分与处理后端结果应以本节与 `report/`、`data/` 为准。当前 `git status` 显示 **4 处报告仍未跟踪**：`stepC_closed_loop_acceptance_20261203.md`、`pupil_b_calibration_20261203/`、`pupil_b_shortloop_20261203/`、`dual_spot_fsm_processing_performance.md`；发布前需归位并补 provenance 登记。

## 0.1 当日新增的关键数字与口径

| 项 | 值 | 使用边界 |
|---|---|---|
| 受照光瞳 | R=262、span=524（x 半径 270、y 半径 262） | 90 px 作废；不可混用腰斑 524 与孔径半径 262 |
| 运行路径几何 | `panel_disc_radius=262`、`beam_waist_panel_px=524.0`、`aperture_radius_panel_px=262.0` | 来源 `data/model_in_loop_hw/bench_geometry.json`；旧 dry-run 200/24.0 作废 |
| 帧判据 | σ_floor=0.0392、T_effect=0.1175 | 冻结，不可按数据回改；修订须新建 `_v2` 预登记 |
| run6 / run7 | β=0.539/0.700/0.719；diff_snr=1.2–2.6；run7 18/18 块未过旧 0.03 门槛 | 帧间不稳是主因；不能用点值直接判负/判正 |
| 编码修正 | 物理 2π 灰度 993，编码满量程 1023，压缩因子 1.029/0.426/0.292（E1） | 只修正 β 的 pred 尺度，不改善 cosine |
| 短闭环 | CV 1.1787→1.0166；flatness 0.1852→0.2111；EE 0.00814→0.00503 | 混合结果；不得写成方形整形成功 |
| Step C | cv_pred 0.7359 vs cv_target 1.6813；首路径点 `waypoint_blocked` | 协议通过不等于模型契合度通过 |
| MIL 时间 | build 3.8×、total 1.51×、loss 不变 | 仅编译/流程时间；不跨日比较 ms 绝对值 |

## 1. Issue 同步

本轮扫描 GitHub OPEN issue 共 85 条，按当天新增证据更新 **9 条评论**，**关闭 0 条**。未逐条评论的 OPEN issue 当天没有足以改变状态的新证据；不做批量关闭。

| Issue | 本轮动作 | 核心理由 | 链接 |
|---:|---|---|---|
| #260 | 评论，保持 OPEN | 估计器三项能力与回放已完成，但 L2 调制体制/面板驱动稳定性未排除 | [comment](https://github.com/ywzhang909/AO-shaping/issues/260#issuecomment-7382878406) |
| #259 | 评论，保持 OPEN | β 塌缩根因离线闭合，run6/run7 仍无稳定帧验证 | [comment](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7382879707) |
| #35 | 评论，保持 OPEN | 判据已冻结，但「连续两次读数一致」未接入采集入口；run7 仍失败 | [comment](https://github.com/ywzhang909/AO-shaping/issues/35#issuecomment-7382881132) |
| #213 | 评论，保持 OPEN | 光瞳 90 px 口径作废，统一取 R=262/span=524 | [comment](https://github.com/ywzhang909/AO-shaping/issues/213#issuecomment-7382882293) |
| #235 | 评论，保持 OPEN | 编码标度进预测链已完成，零级 argmax→box centroid 与 `shift_phase` 未动 | [comment](https://github.com/ywzhang909/AO-shaping/issues/235#issuecomment-7382883912) |
| #234 | 评论，保持 OPEN | 几何门控修正后短闭环仍混合，重拟合受 train 划分缺失阻塞 | [comment](https://github.com/ywzhang909/AO-shaping/issues/234#issuecomment-7382885259) |
| #247 | 评论，保持 OPEN | 几何与闭环协议有结果，零级模板接入/合成模板验证仍缺 | [comment](https://github.com/ywzhang909/AO-shaping/issues/247#issuecomment-7382886910) |
| #221 | 评论，保持 OPEN | 短闭环 EE 下降、Step C 模型契合度未过，无目标方形证据 | [comment](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7382889490) |
| #254 | 评论，保持 OPEN | MIL 加速与 train 样本已落地，配对物理效率验收未完成 | [comment](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7382891376) |

**未关闭说明**：#259 与 #260 只完成离线根因/估计器部分，前置硬件条件未解除；其余 issue 的验收项仍在等待证据。关闭条件须由明确证据触发，不能因报告落地或时间流逝而关闭。

## 2. 下一工作块（按依赖排序）

1. **P0 · SLM 面板/驱动稳定性处置（#35、#259、#260）**：run7 的 `device_lock.json` 已记录陈旧句柄与物理断电重置建议；先由现场确认面板/驱动状态，再把「连续两次读数一致」接入采集入口。在此之前不再重复 E1 幅值采集。
2. **P0 · 冻结判据下的 L2 判定**：用新估计器回放 run6/run7 后，按 `beta_state`、`template_gate`、`frame_budget` 输出分层结论；CI 跨边界只标「低置信」，模板失配才上报硬件。不得把 run6/run7 的低 SNR 点值当最终结论。
3. **P0 · train 划分核对与重拟合解封**：核对 `b1_single_mode_train_20261203` 的 7 模单模 manifest、双相机索引与同光路条件；满足 train 划分后，才重拟合 4 方向 / 7 模式欠定问题。重拟合前后须按冻结判据 §3.4 判定。
4. **P1 · 路线 (b) 复测**：以 `bench_geometry.json`（262 / 524 / 262）为基线，执行 `pupil_b_retest_checklist_20261203.md` 的零级中心与曝光复测；短闭环下一轮以「40×40 ROI 的 EE 不低于 before」为硬门，CV 改善不能单独判定成功。
5. **P1 · Step C 模型匹配**：针对 `delivery1920` 的 12 探针 validation 与 `cv_pred=0.7359` / `cv_target=1.6813` 差距做离线模型诊断；未通过配对验收前不再放大闭环轮次。
6. **P1 · E2/E3 门禁**：E1 `gradient_usable` 与参考漂移条件仍未满足，继续禁止启动 E2/E3；新增数据不得回改预注册阈值。
7. **P2 · 输入一致性与零级接入（#235、#247）**：完成 `shift_phase` 位级一致、panel_gray 反解、零级 box centroid 与合成模板恢复证据；接入可微前向后再做闭环配对验收。
8. **P2 · Transfer 效率（#254）**：保留 build/total 时间收益数字，但仅作为流程加速；配对物理效率、三层分组与数据复用验收完成后才下结论。
9. **P2 · 工程收尾**：把 4 处未跟踪报告纳入版本控制并补 `provenance.py::REPORTS`；为 phase_speed / 灰度扫描写正式报告；处理后端加速结果做端到端配对测量后再决定是否切换默认后端。
10. **P3 · 陈旧数字同步**：runbook `--help` 的 450 px、GUI 默认 span 900 与当日口径不一致，排入后续清理；本轮不改代码。

### 2.1 历史计划合并项（仍有效、未执行；2026-12-04 并入）

> 来源：27 份 `docs/dev` 历史计划/清单 + `report/shape_trials/transfer_efficiency_and_closed_loop_data_reuse_plan_20261121/plan.md` 只读盘点（2026-12-04）。凡 §2 主线 10 项已覆盖的缺口不再重复列出（T-A/T-C 只列未覆盖项）。原文件删除后，本节即这些项的唯一档案；括号内为来源文件名。优先级沿用历史标记。

**T-A · #247 零级/方向（§2 P2-7 缺口）**
- [P1] 物理 xy 轴失配另立独立测量（旋转标定板 / 正交光栅双向扫描）；三变体回验已判「无可检出收益」，不得用它替代物理结论——`axis_mismatch_independent_capture_plan_20261118.md`
- [P1] 找回/登记 `86.938333° / 1.170798 / 7.0970°` 那份 11-18 rot 结果的生成代码、命令、输入哈希；不可恢复则标「不可复现探索」并与 88.544° 受控结果隔离——`next_hw_plan_transfer_candidates_issue247_20261117.md`
- [P2] 补齐 panel pitch / CCD pitch / 焦距放大率与 ramp 符号约定后，才允许把 +88.544°、轴间尺度比 1.0859 写入 `ramp_matrix` 或开展硬件零级校正——`next_hw_plan_transfer_candidates_issue247_20261117.md`
- [P2] 180° 分支歧义用非中心对称配准图样（11 图样 / 44 帧）独立观测裁定；未裁定前不冻结 panel→CCD 映射、不写 `slm_geometry_calib.npz`——`next_experiment_plan_and_capture_20261120.md`
- [P2] P3-2 176 帧结构化探针维持暂缓；解锁需 G1（四族同窗位移差 ≤1.0 px、K 1/p 残差 ≤1.5 px、ROI 预测导出）+ P3-1 复审，G2/G3/G4 未过不重采——`hw_plan_consolidated_20261118.md`

**T-B · transfer 科学验收（§2 P2-8 缺口）**
- [P1] `train / selection_validation / final_test` 三层按 `group_id`（相位族/方向/轮次/session）划分，非随机帧切分；`final_test` 全程封存、物理比较前只读一次，`validation_quality` 只接受 `selection_validation` 并显式拒绝 `test`——`transfer_efficiency_and_closed_loop_data_reuse_plan_20261121/plan.md`
- [P1] 验证按轮次序号预注册（如每 5 轮固定 1 轮），不依赖 accepted；manifest 补 `sample_id`/`group_id`/`requested_phase`/`applied_phase`/split 版本/脚本哈希——同上
- [P1] 最终物理比较：同起点、同预算、交错 A–B–B–A、独立 session，适配耗时计入端到端；仅训练损失下降不算效率收益——同上
- [P2] 干净效率窗重采：flat/blaze/shaping 同曝光与暗帧、F0/S0 同一方窗积分域、漂移门 ≤5% 或 ABBA 对消；`clean=false` 时只报 `eta_d_area_cap` 并标「非效率」——`efficiency_match_experiment_plan_20261121.md` + `next_experiment_plan_20261129.md`
- [P2] P4 #233 编码台阶扫描 6 档×5 帧维持暂缓，须 G1+G3+G4 与 G2 解锁后再采；±1 对称门 20% 作废不恢复，泄漏 `gm1/g1` 0.05 仅作诊断——`hw_plan_consolidated_20261118.md` + `efficiency_match_experiment_plan_20261121.md`

**T-C · 方向/强度双门（§2 P0-2 / P1-6 缺口）**
- [P0] E1 重做只保留两独立方向 E1+E2（n_eff=2；M2·E1 −0.992、E3·E2 −0.844），锁曝光 `--exposure-lock-ms auto`、0.08 ms、amps 0.03/0.04/0.05；门 β∈[0.75,1.25]、cos≥0.8、diff_snr≥6、参考漂移≤1.0 px——`e1_local_response_repair_plan_20261202.md`
- [P0] 强度门继续用 `masked_absolute_rel_l2`（未缩放 counts/ms、δ=0.20）而非去尺度 RMSE；方向门 pooled 10/14 的 2×2 交错口径保留，双门未过不得调阈值/换模型翻案——`transfer_upstream_qualification_plan_20261119.md`
- [P1] 自动接收 margin 由 0.0 改为 ≥ MDE(1)=0.1815（单帧噪声底 0.0458），固定小 margin 已禁用——`next_experiment_plan_20261128.md` + `next_experiment_plan_20261129.md`

**T-D · 相差光路对比**
- [P2] 相差光路六方案对比 v1.0（20+4 run、约 2 工作日）另立设备窗口，不并入当前窗口——`hw_plan_consolidated_20261118.md`
- [P2] #238 串扰窗口重设计：同窗口面板相差 / 零级 / 离焦标定、每探针 ≥8 帧、照明束内多组已知邻居距离的单像元探针（旧 9 探针仅 1 个在束内）——`next_experiment_plan_20261128.md`
- [P2] 相位族可辨识性复审：y 锚帧映射偏差 +37–60 px、判据 1 INCONCLUSIVE 属锚点映射问题而非照明漂移，等光稳不会自动解除——`next_experiment_plan_20261127.md`

**T-E · GUI / #252**
- [P1] #252 beam_quality 桌面接入尚未做（分析页已完成、自动曝光与异步分析已修）——`next_experiment_plan_20261124.md`
- [P2] GUI `shaping_efficiency_report()` 卡片须同时给出 F0/E_blaze 原始值与饱和状态；旧三窗口径已弃用，禁跨口径换算——`fix_priority_plan_20261128.md`

**T-G · 优化器物理复验**
- [P1] L-BFGS(lr=1.0) 物理复验：Adam 120 iter vs L-BFGS 早停 ABBA ≥4 次，须在批准窗口内做；离线第 5 迭代达 K=1 终态 cv（≈0.67 s vs 5.91 s，8.9×）、终态 cv −0.15%、energy +2.5%——`hw_plan_consolidated_20261118.md`
- [P2] 二阶/自然梯度（L-BFGS/HVP/多尺度）待前向方向门通过后再评估；方向错误时二阶方法只会更快走错——`next_experiment_plan_20261130.md`

**T-H · #238 定标（暗场 hook 本轮不接，口径须留）**
- [P0] g₂π 仍未正式定标：工作值保持设备回读 993，编码满量程 1023 不可互换；run4 折叠 952.6/946.9 与 993 差 40–46 灰度，不改 LUT、不发布新 g₂π——`issue238_binary_gray_capture_plan_20261119.md`
- [P1] M0/M1 嵌套诊断模型尚未实现（含 period×灰度简并项与漂移项）；未实现前串扰永久报告门槛不触发——`issue238_binary_gray_capture_plan_20261119.md`
- [P1] 下一次有效 g₂π 采集：20 帧/灰度、3 周期点 32/48/64、palindrome、短间隔平场锚点 + 固定灰度重复 + 伪随机灰度序 + 预注册漂移拒收门、900–1023 尾部加密、每周期 ≥2 独立时段——`issue238_binary_gray_capture_plan_20261119.md` + `transfer_efficiency_and_closed_loop_data_reuse_plan_20261121/plan.md`
- [P2] 串扰另用小 cell 8–16 px / gap 0–4 px 的 3×3、5×5 几何探针；旧 128/64 跨不过间隙，维持 `not_assessable`——`issue238_binary_gray_capture_plan_20261119.md`
- [P2] 定标口径留存：无同曝光熄灯暗场时 `--dark-frames N>0` 须 fail-fast，不事后插值暗场、不发布正式标定——`transfer_efficiency_and_closed_loop_data_reuse_plan_20261121/plan.md`

**附加主题**
- [P1] 光路复用门实验系统试跑 `optical_path_reuse_gate.py`：当天 `verdict=ok` 参照、退出码 ∈{0,3} 且与 `reuse_gate` 一致、JSON schema `optical_path_reuse_gate/1`、峰值≤0.7×满量程且 0 饱和、drive_board_id 一致；`failed` 也可接受但须记录原因——`next_hw_plan_optical_path_reuse_gate_trial_20261124.md`
- [P1] 持续整形第三次运行：12×12 端点、模型上限 0.86–0.89、`--on-blocked abort --hold-seconds 60`、corr≥0.90 / rel_l2≤0.50 / cv_field≥0.05、新会话 `center_padded`；**须另行授权**——`next_experiment_plan_20261130.md` + `next_experiment_plan_20261201.md`
- [P1] F01–F10 接入运行管线：`acceptance_gate` / `accept_fixed_aperture` 接入调用方；`fit.py` 合并后补 F02 checkpoint 重载预测回归与 F04 差分监督；`resize_to_panel`（I3/I4）另立验收——`next_experiment_plan_20261202.md`
- [P1] MIL 遗留修正：预测分数每轮系统性偏高 2.0–3.0 未改；`span=110` / 控制网格 384 与实测光瞳 262/524 不一致须修正；`check_module_size.py --check` 告警待清——`next_experiment_plan_20261201.md` + `next_experiment_plan_20261203.md`
- [P1] S1 判据②/⑤裁定：②冻结窗 56–59 px 与 x 光栅实测 93–95 px 冲突、⑤残差 4.7108 px 且冻结文本无容差；待用户裁定，不自改阈值、不据此重采——`a1_alignment_s1_recapture_checklist_20261127.md`
- [P1] 零级 argmax→box centroid 与编码标度进预测链：1023 编码满量程 / 993 物理 2π 灰度须以同一离散映射进入前向与合成对拍，统一 `center_padded`——`next_experiment_plan_20261202.md` + `next_experiment_plan_20261201.md`
- [P2] 多形状阈值冻结：pearson≥0.85 / ee_roi≥0.70 / cv≤0.30 在实测分布无判别力（模型侧 cv 好一量级、energy 权重 2.0 拉不动 ee_roi）；先修物理预测模型与 GS 初相再冻结，禁借 `rel_l2`——`next_experiment_plan_20261128.md` + `fix_priority_plan_20261128.md`
- [P2] 采集降时写盘：异步 npz 写入（`async_capture_write`）接进 `workflow.py` 约省 14 s / 6.6%；`discard_frames` 3→2 暂不改默认值，先离线回归与用户确认——`next_experiment_plan_20261126.md` + `fix_priority_plan_20261128.md`
- [P2] 1500px 方形 `capture_grid` 限制：model grid=128 / fft=512 最大可用半径 245.35 CCD px，500/1000/1500 不可表示（18 条 `skipped_unrepresentable`）；未来大目标 model 相位须标诊断专用——`dynamic_decoupling_experiment_plan_20261120.md`
- [P2] 闭环 G3/G4 门槛：生产口径稳定小时级相对漂移 ≤10%（连续 4 h）与连续 100 轮零 fault 未过前，不排持续整形长时运行——`next_experiment_plan_20261129.md`
- [P2] #238 最小探针：用 11-28 flat 前向扫描的 G′=41.72 做系数空间最优势点；旧 9 探针 8 空加法方案不再复用——`next_experiment_plan_20261129.md`

> 注：盘点中未见「300px 方形 bad ramp_matrix」的明确未执行项；12-03 路线 (b) 已以 262 / 524 / 262 收敛，沿用 §2 P1-4，不另立条目。

## 3. 风险与边界

- **设备纪律**：本文与 issue 评论均为离线；任何后续设备动作须单独做光路探测、锁状态检查与释放确认。当日 run7 的陈旧句柄提示不能靠排队等待解决。
- **口径风险**：物理 2π 灰度 993、编码满量程 1023、孔径半径 262、腰斑 524 四个数字不可互换；β 的 CI 门与点估计门不可互替。
- **数据风险**：帧判据已冻结，修订须新建 `_v2`；无 train 划分时不得重拟合；跨日 ms 不可比；同一方向多幅值样本不得跨曝光合并。
- **交付风险**：当天多份报告仍未跟踪或未登记 provenance；在发布或汇总前须先归位并跑门禁。
- **结论边界**：run6/run7、Step C 与短闭环均为阴性或混合结果；不因代码已落地而改写为阳性结论。
