# 2026-11-27 实验计划更新（基于当日任务完成情况与实验数据）

**性质**：docs/dev 实验计划日更，承接 [next_experiment_plan_20261126.md](next_experiment_plan_20261126.md)。本文只登记已回写的判定与下一步计划，不新增预注册判据；各判据以对应预注册文档为准。
**数据基准**：代码/报告判定引用至 HEAD `6a5ea1b1`（23:04 merge）；`report/shape_trials/time_to_target_20261127/` 与 `docs/dev/efficiency_match_offaxis_prereg_20261127.md` 在工作树中尚未跟踪，引用其工作树版本并在此登记。`scripts/_common/provenance.py` 同日被并行车道改动，新报告的溯源登记仍未收口（见 §2 P5）。
**设备声明**：本次计划整理与 issue 扫描为纯离线操作，未占用 SLM / CCD / 激光。当日全部实验窗口（S1e run_03/04/05、S1f run_01/02、x/y 光栅、统一缺数据 A/B/C 与双窗口、闭环耗时六场、beam quality 门禁两场、time-to-target 八变体与 origin 重采、B 线门禁/短链路、离轴预检）均由对应报告逐场登记 `lock.released=true` / 设备关闭；不得把当日实验清单误读为"均未执行"。

---

## 0. 摘要：当日完成情况一览

| 任务 | 状态 | 关键判定 / 数字 | 证据（短路径） | commit |
|---|---|---|---|---|
| beam quality 隐藏页停渲染 + 逐帧降本 | 完成（离线 + 设备门禁通过） | 640×480 12.85→6.95 ms（−46.0%）、1344×760 30.86→16.50 ms（−46.5%）；二次优化 15.010→12.514 ms（−16.6%）、17.347→13.550 ms（−21.9%）；GPU 批量不采用 | `docs/dev/agent_notes_20261127.md` §1；`data/debug/beam_quality/hidden_gate_hardware_20261127_optimize_v2.json` | `f43b4bc8`、`19e88928`、`8e5116f5`、`0f325628`、`ef01586e` |
| §5 数据缺口离线补齐 | 完成 | 11 passed；重建 7 迭代 / 17 键，`hardware_used=false`、`refit_performed=false`，未覆盖原 `debug_weights/` | `fit/debug_weights_reconstructed/`；notes §6 | `17b9f4e8` → `66f37e47` |
| 闭环分项耗时（6 场） | 部分成功（前 5 场 3 次 fault） | 成功场 7 轮 / `held_s=85.256`；根因依次 128 vs 640 网格失配、cuda:0/cpu 失配、`registration_value=None`；六场均锁释放 | `data/debug/closed_loop_timing_20261127*/session.json` | `9434408`、`ff20cc1c`、`97f8f46d` 等 |
| 闭环 A+B 在线重拟合 / 拒轮登记 | 机制在线实现，收益不稳定 | 9 轮 / manifest 22 行 / 7 次 promotion；`fit_ms` 均值 60.2 s、`adapt_ms` 均值 1.51 s；baseline 1.1906 → r03 1.1035（−7.3%）→ r04–r08 1.3513（+13.5%） | `data/debug/closed_loop_timing_20261127_refit1b/`；notes §7.2 | `ac883106`、`acfabbc6`、`66f37e47`、`da2c22b1`、`7ba198a8` |
| #247 S1e 修复后重采判读 | 判读完成，**S1 仍 BLOCKED** | run_03/04 饱和中止；run_05 0.05 ms 采满 24/24、0 饱和；D1 `inconclusive`（H 有效 4 < 5、最大距离 1.665 px > 1.5）；确定性轴转置消除，随机抖动未改善 | `report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127.md` | `7cc544ee`（前序 `d2735447`、`020e706a`） |
| #247 S1f 抖动归因 | 完成 | run_01 无光作废；run_02 有效 96 帧 / 28 写屏；V1 读取/提取主导，readout 0.820 px、write_screen 0.136 px、ratio 1.165 ≤ 1.3、drift 0.254 px 不材料 | `report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_official_20261127.md` | `aca0b987`、`540aeb83`、`cb2ac1da`、`33639637` |
| S1 判据②–⑥离线判读 | 完成 | ②、④ 已证实无效；③、⑥ 有效；⑤ 证据不足（残差 4.7108 px、冻结容差缺失）；① 不重判 | `report/shape_trials/s1_offline_judge_20261127/judgment.md` | `01b02800`、`1eb39784` |
| x/y 光栅标度独立采集 | 完成 | 9/9 帧、`status=ok`；x 59.3128 px、y 59.1047 px；0 级 (1104.294, 1228.265)；冻结列向窗仅描述性对照 | `data/debug/xy_grating_scale/20261127_2030Z/measurement.json` | `7ba198a8` |
| 缺数据统一采集 A/B/C + 暗/亮配对 | 部分完成 | 1412Z `overall_status=ok`、`blocked_stages=[D,E]`；B 单窗口作废，双窗口配对有效（暗峰 36 counts、`has_signal=false`；信号峰 2571 counts）；12-bit 噪声地板 0.02409% ≪ δ=0.20% | `data/debug/unified_missing_20261127_{1412Z,dark_window,signal_window}/` | `2c90a3b0`、`e253042c` |
| 效率匹配离轴预注册 | 离线备妥，**未采数据** | P=84 平相位离轴泄漏 mean 0.009573 > 0.005 → rejected；P=32 mean 0.004350 / max 0.004595 ≤ 0.005 → 正式 | `docs/dev/efficiency_match_offaxis_prereg_20261127.md` | 未跟踪 |
| 闭环到目标时间 + origin 诊断 | 完成，结论为负 | 8 变体全部早停，CV 1.29–1.73，无一达 0.10 或 0.529；origin 漂移约 170 px，补丁后模型 CV 5.4e-06→2.20、实测仅 1.539→1.4514 ⇒ 三因并存 | `report/shape_trials/time_to_target_20261127/time_to_target_report_20261127.md` | 未跟踪 |
| B 线冻结模型重拟合 | 第 1–4 项完成，第 5 项 INCONCLUSIVE | 判据 2–5 通过（Pearson 0.9924、E(box) 7.6%→9.8%、signed-probe 0.9972）；判据 1 首轮 +157.7%→+44.1%、补采最大残差 21.41% > 20%；y 锚映射偏差 +37–60 px；未接入 driver | 同目录 `b_model_refit_plan_20261127.md`；`data/debug/model_refit_20261127/` | 未跟踪 |
| issue 有效性判定 | 完成（15 条全"有效但未证明/时机未到/部分落地"） | 无新增关闭；当日 14:57 UTC 已对 6 条发评论 | `docs/dev/issue_validity_verdict_20261127.md` | `2c90a3b0` |

---

## 1. 本轮裁定变化（相对 11-26 计划）

1. **优先级改为 B > A > C**（`b_model_refit_plan_20261127.md` §摘要）：origin 同步只是必要前提，不是充分条件；下一步不调 lr / 起步 / 冻结参数，先修冻结物理预测模型。A 线（指标与目标函数）离线并行，C 线维持。
2. **S1 仍 BLOCKED，且解锁路径变窄**：S1e 修复消除了确定性轴转置，但 D1 的随机抖动未改善；S1f 把该抖动归因到相机读取/提取链（V1），S1 判据②/④ 被离线判读证实无效。不得据"确定性错误已修复"升格 S1。
3. **历史指标退役**：CV 0.529 被复算判为低 SNR 伪指标；历史中位 1.8796 在首块即被平场基线 1.84 越过。两者均不得作为整形加速或验收目标；accepted 口径以 0.10 为准。
4. **闭环晋级判据暴露缺陷**：`refit_every=1` 下 7 次内部 validation promotion 后，实测均匀度 r04–r08 反而劣化至 +13.5%。内部损失不能替代实测均匀度判据；`refit_every=1` 暂不作为生产默认。
5. **不可判定项保持不可判定**：`data/debug/efficiency_match/20261127_effmatch_unified_0p04/analysis.json` 判据 1（`energy_check_ratio` 越界）与判据 4（G1 组 SD 超限）仍 `undetermined`，不得据此判 η_s/η_d 匹配。

---

## 2. 下一实验窗口优先级（P1 > P5）

### P1. B 线：y 锚映射修正 + 既有帧重判（#213 / #236，离线优先，硬件需授权）

1. 先解 y 锚帧的相位→远场映射系统偏差（模型 `(82,140)` vs 实测 `(80,80)`，相差 +37–60 px；raw y 轴按 r36 抽样 48/60 相位，y_ramp 半周期 33.783 px，FFT 主峰 64.3/192.2 px）。判据 1 的 INCONCLUSIVE 是锚点映射问题，不是照明漂移，等光稳不会自动解除。
2. 用冻结脚本对既有 39 帧（`b_validation_20261127_fit2.json` 的 12 帧 12-bit 原帧 + 27 帧零相位补采）重判，不重采即可完成的部分不申请窗口。
3. 若必须补采，只采同时刻平相位锚点（0.08 ms，先做光强门禁），不得把判据 2–5 已通过的结论一并作废。
4. 通过全部 5 项判据后，另文申请接入 driver 并重测闭环到指标时间；本轮不做。

### P2. S1 根因闭合：面板旋转/寻址态 + 读取/提取链（#247 / #235，须授权）

1. 在已知寻址态下读 `SLM_Disp_Data` 面板旋转/寻址字段并与三源路由对照——14:57 评论中的根因缺口仍是这一项，驱动只读入口未暴露该字段。
2. 同一 gray 在已知寻址态下重复 `grating_x` / `grating_y` 对照；`grating_y` 列向 ≈59 px 继续作输入一致性基准，全幅 1D `grating_x` 仍不冻结。
3. 随机抖动按 V1 归因处理：优先评估读取/提取链（曝光 0.05 ms、峰值提取口径、噪底），不要再把写屏随机性当主因继续加探针。
4. S1 六帧不按旧清单重采；D1 未达 pass 前不做 D bracket、不升格映射。

### P3. 闭环 promotion 判据与早停（#254，离线先改，硬件后验）

1. 把实测均匀度（而非内部 validation loss）作为 promotion 判据或加入早停，目标是消除 r04 之后连续 5 轮劣化。
2. `fit_ms` 均值 60.2 s 是当前主瓶颈；先做离线降本与批量策略评估，确认判据后再申请硬件复验。
3. 在判据冻结前，`refit_every=1` 只作为实验配置，不进生产默认；`register_rejected_samples=true` 保留（它解开了训练行饥饿）。
4. T6 双门仍未放行，D/E 仍 `blocked`；本轮只改判据与记录口径，不改判 transfer light/none。

### P4. 效率匹配离轴 P32 采集与双门联合重拟合（#234 / #236 / #238 / #254）

1. 离轴预注册用 P=32（泄漏 mean 0.004350 / max 0.004595 ≤ 0.005），P=84 已 rejected 不得复用；采集须用户授权，且先满足 G1 / 漂移约束。
2. 完成 §6.1 方向门 + 强度门联合重拟合（产出 `joint_refit.json`）、倍率口径对齐与 G3 插值对比；当前无该产物。
3. 串扰核（3×3 / 5×5）按稀疏单像元/网格激活测；1×1 LUT 暗场分支已判无可测收益，不重复投入。
4. 所有 η 只报 `η = E_blaze / F0`；PIB、旧 lobe share、GUI `window_fraction` 分母不同，不互算、不跨曝光横比。

### P5. 工程与记录收尾

1. 补登记未跟踪文件：`report/shape_trials/time_to_target_20261127/`、`docs/dev/efficiency_match_offaxis_prereg_20261127.md` 及本文；`scripts/_common/provenance.py::REPORTS` 并行改动收口后一并校验（`sync_report_provenance.py --check`、`test_report_provenance.py`、`ruff check .`）。
2. beam quality 后续按新提交重跑配对基准后再谈推广；GPU 批量已裁定不采用（30 Hz 下新增 0.27–0.53 s 延迟、`torch.median` 偶数中位差 13 counts），不再重试。
3. 关闭 `#223` 选项 2（轴序归一化）的启动条件：选项 1 已落地且 14 项守卫通过，选项 2 与 #247 物理轴路由相互独立，不得合并处理。

---

## 3. issue 侧动作（2026-11-27 晚间）

14:57 UTC 已对 #247 / #235 / #234 / #236 / #238 / #254 发出基于 commit `2c90a3b0` 与 `issue_validity_verdict_20261127.md` 的评论；晚间新增证据（S1e 正式判读、S1f 归因、S1 判据②–⑥、time-to-target 与 B 线、闭环 promotion 实测）未被那批评论覆盖，故追加：[#247](https://github.com/ywzhang909/AO-shaping/issues/247#issuecomment-7222098857)、[#213](https://github.com/ywzhang909/AO-shaping/issues/213#issuecomment-7222099600)、[#236](https://github.com/ywzhang909/AO-shaping/issues/236#issuecomment-7222100342)、[#254](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7222101358)、[#156](https://github.com/ywzhang909/AO-shaping/issues/156#issuecomment-7222102364)。五条均保持 OPEN。

**本轮无 issue 达到"失效或已完成→关闭"条件**：#247 D1 未 pass、#213 B 线未通过、#236 双门未联合判定、#254 T6 未放行、#156 固定 controller 配对闭环仍 blocked；#244 维持已关闭。

---

## 4. 改进分栏

| 维度 | 本轮改进 | 数值 / 证据 |
|---|---|---|
| 算法 | driver 侧 `origin_xy` 同步（`dataclasses.replace`），模型判别力恢复；SLM 写屏连续性守卫消除确定性轴转置；beam quality 分析器大帧步进中值 / 包围盒内标注 / 解析雅可比 | 零相位模型 CV 5.4e-06→2.20、历史最优 0.008→0.098；H 由 `col-type` ~94 px 回 `row-type` ~58 px；640×480 12.85→6.95 ms |
| 算法（未落地） | B 线 y 锚映射修正与判据 1 重判、实测均匀度 promotion / 早停 | 均为 P1/P3 计划项，本轮未改代码、未声称收益 |
| 实验流程 | 暗/亮双窗口配对（`pair_contract` 曝光与灰度 SHA 相等）、采集首帧光强预检 fail-closed、饱和即降曝光重拍、隐藏/可见分段门禁、S1f 无光 run_01 作废留证 | 暗峰 36 counts `has_signal=false`；run_01 flat 峰 41 counts 作废；门禁第 2 场 `1 passed` |
| 实验流程（未落地） | provenance 补登记、离轴 P32 窗口授权、联合 `joint_refit.json` | 见 §2 P4/P5；本轮只做离线准备 |

---

## 5. 证据索引

- 当日总记录：`docs/dev/agent_notes_20261127.md`
- issue 判定表：`docs/dev/issue_validity_verdict_20261127.md`
- 闭环到目标时间与 B 线：`report/shape_trials/time_to_target_20261127/{time_to_target_report_20261127.md,b_model_refit_plan_20261127.md,recapture_checklist_originfix_20261127.md}`
- S1e / S1f / S1 判据：`report/shape_trials/{s1e_postfix_20261126/s1e_postfix_official_20261127.md,s1f_jitter_attribution_20261127/s1f_jitter_attribution_official_20261127.md,s1_offline_judge_20261127/judgment.md}`
- 统一缺数据与光栅：`data/debug/unified_missing_20261127_*/`、`data/debug/xy_grating_scale/20261127_2030Z/measurement.json`
- 闭环耗时：`data/debug/closed_loop_timing_20261127*/`、`docs/dev/agent_notes_20261127.md` §7
- 离轴预注册：`docs/dev/efficiency_match_offaxis_prereg_20261127.md`
