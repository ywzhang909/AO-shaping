# 实验记录扫描与待办台账（2026-12-09）

> **性质**：只读盘点。扫描 `docs/dev` 下的计划/预注册与 `report/shape_trials`、`data/` 中已落盘证据，逐项判定「已执行通过 / 已执行失败 / 阻塞 / 未开始 / 无证据」，供 lead 规划硬件窗口。
> **设备声明**：本轮**未占用** SLM / CCD / 激光，**未**取 `bench.lock`，未执行任何采集；只读文件与既有 JSON/报告。另一硬件会话当前持有设备。
> **写入边界**：只新增本文件；不改既有文件，不 commit / push，不动 `scripts/_common/provenance.py`。
> **判据**：只写有文件证据支撑的结论；找不到证据的写「无证据」，不推测。

---

## 摘要

共盘点 **35** 项计划/预注册条目（覆盖 12-06～12-09 的 6 份计划/预注册，加 11-19/11-24/11-26/11-27/11-28/11-30 的存档预注册与 agent_notes 遗留项）。

| 现状 | 计数 | 条目 |
|---|---|---|
| 已执行通过 | 9 | B2, C2(C1 平场), F0, F2, G1, G2, G3, G5, G8 |
| 已执行失败 | 7 | B1, C1(G 门), C3(C2 方向), G4, G6, G9, G10 |
| 阻塞 | 4 | A1, B4, F1, G7 |
| 未开始 | 13 | A2, A3, A4, A5, B3, C4, E2, E3, E4, E5, E6, G11, G12 |
| 无证据 | 2 | D1, E1 |
| **合计** | **35** | |

一句话结论：**本轮几乎全部上机路线卡在同一个物理前置——SLM #1 控制器打开失败（12-09 `SLM_Ctrl_Open` 返回 -10002）**。离线侧把「代理模型不能当能量验收判据」和「多形状草案阈值物理不可达」两条钉死了，但真正能推进上机的只有先做人工恢复 SLM #1 控制器后的光瞳复核（A1）。

---

## 主表

| 计划项 | 出处（file:line） | 判据 | 现状 | 证据路径 | 缺口与下一步 | 需设备? |
|---|---|---|---|---|---|---|
| **A1** 现场光瞳扫描复现 262（90 vs 262 并列复算） | `next_experiment_plan_20261209.md` §2.1 (L67–72) | 262 复现且与台架门控 CV/峰值方向一致 → 冻结进 `bench_geometry`；否则记「12-02 专有」 | **阻塞** | 12-09 控制器打开失败（`SLM_Ctrl_Open` 返回 -10002），未获帧；无新证据文件；`data/debug/pupil_size_20261202/` 为旧产物 | 人工恢复 SLM #1 控制器可打开后，做一次有真实深落差的现场扫描；**不得**据离线 `max\|diff\|=0` 改默认 | 是 |
| **A2** phase_sign 同相位成对复采（#259/#234） | `next_experiment_plan_20261209.md` §2.2 (L74–78) | 方向梯中位 <0.50 前 `phase_sign` 保持 +1；复采通过才讨论翻转 | **未开始** | 无（阻塞于 A1 的设备恢复） | 与 A1 同批设备窗；同相位 ±1 成对命令 + ±方向步进 | 是 |
| **A3** 全面板命令复采使光瞳门控可裁定（#247/#259） | `next_experiment_plan_20261209.md` §2.3 (L80–83) | 门控内外可辨（能量真正分布到光瞳外） | **未开始** | 无；C5 光瞳门控 `max\|diff\|=0` 逐位恒等，离线无信息 | 与 A1 同批；至少一组大幅值/宽展 Zernike 命令 | 是 |
| **A4** 目标→相位验收阈值重定（离线） | `next_experiment_plan_20261209.md` §2.4 (L85–87) | 把草案线降到物理可达区间（EE_ROI 0.42–0.67、pearson 0.79–0.91），**写进预注册后再采集**，不按数据反推 | **未开始** | 物理上限已在 `report/shape_trials/target_phase_bench_synthesis_20261209/…md` §0.3 量化（EE_ROI 0.451–0.694、pearson 0.806–0.922）；但未见「阈值重定预注册」落盘 | 先出阈值重定预注册；评估目标尺度 80→160 µm | 否 |
| **A5** Daheng 首帧超时 H3 覆盖（离线 + 一次最小探针） | `next_experiment_plan_20261209.md` §2.5 (L89–93) | H3（1 缓冲 + NewestOnly）覆盖；不把 H2 存在反推为历史主因 | **未开始** | 12-08 证据只证 H2：`data/debug/daheng_probe_20261208T134354Z/`、`…trigger_causality_20261208T141800Z/`、`…T143229Z/` | 只读/半写探针覆盖 H3 变体 | 是（最小探针） |
| **B1** 方向幅值门：模板失配 / 漂移 / 估计器（#259/#36/#260） | `next_experiment_plan_20261208.md` §2.1 (L51–56) | cos≥0.8、β∈[0.75,1.25]、diff_snr≥6、漂移 ≤1 px、饱和=0、两块一致 | **已执行失败** | run8 r3 `data/capture/run8_e1e2e3_deviceverify_r3_20261208/`；`docs/dev/agent_notes_20261208.md`（E1/E2/E3 `gradient_usable` 全 false）；C2 `data/analysis/nuisance_recapture_c1_c4_20261208/c2_frozen_analysis.json`（三方向 cosine 全 <0.8） | 估计器升级（#260）在 L2 排除前收益不可归因；先清模板/漂移 | 是（复采）/否（估计器） |
| **B2** 闭环 A/B 增益归因（#156 七因子分解） | `next_experiment_plan_20261208.md` §2.2 (L58–62) | 归因 shaped ROI EE 低于 before 的来源；**不重定** `ee_40x40` 阈值 | **已执行通过** | `report/shape_trials/closed_loop_gain_attribution_20261208/summary.md`（phase_rms 0.188、energy_delta_frac −0.047、ee 0.212→0.204、cv 2.40→2.26） | 归因决定重标定 / 换 B-1 / 改口径；G2/holdout/ABBA 待归因后 | 否 |
| **B3** 物理预测模型物理实验 A/B/C（#234 §4） | `next_experiment_plan_20261208.md` §2.3 (L64–68) | 条件数 / 逐模 peak / leakage / 交叉响应矩阵 + `identifiability_gate` | **未开始** | 无 | 需设备窗；前置光路六步预检 `optical_path_record.json` 通过 | 是 |
| **B4** 离线收尾（F02/F04 回归 + B-1） | `next_experiment_plan_20261208.md` §2.4 (L70–72) | 回归全绿 + B-1 可用 | **阻塞** | `train_split_forward_model_refit_20261203.md` §2 (L19–31)：无合法基座 checkpoint，`--dry-run` 即在 `--checkpoint` 失败 | 补训练用合法 checkpoint，或改走经验 R；F02/F04 回归可先做 | 否 |
| **C1** G1/G2/G3 冻结判据 + 补偿放行 | `nuisance_prereg_20261208.md` G1–G3 (L27–33) | 三读法并列；G3 留一参考 `rms/range ≤ 0.3` | **已执行失败** | 同文件 §2 (L33)：「本批实测 G3 `rms_over_range` 0.36–0.73，**未达 0.3** → 不启用补偿后 CI」 | 冻结判据照报不改判；`compensated` 读法 `diagnostic_only` | 否 |
| **C2** §6 C1 平坦参考采集 | `nuisance_prereg_20261208.md` §6 C1 (L92) | 与 run8/run7 同窗同曝光同物理 2π 灰度 | **已执行通过** | `data/capture/nuisance_c1_flat_20261208T070500Z/`；`data/analysis/nuisance_recapture_c1_c4_20261208/c1_stable_adjudication.json`（2 行 `settled=False` provisional，已裁定） | §6 标「未执行」为陈旧，见文末文档问题 | 是（已用） |
| **C3** §6 C2 单方向已知注入采集 | `nuisance_prereg_20261208.md` §6 C2 (L93) | 正确模板核验方向响应；cos≥0.8、β 区间、diff_snr、两块一致 | **已执行失败** | `data/capture/nuisance_c2_direction_20261208T081809Z/`；`c2_frozen_analysis.json` 三方向 cosine 全 FAIL；`report/shape_trials/nuisance_recapture_20261208/c2_vs_run8_diff_attribution.md` | C3/C4 未启动（按纪律停手） | 是（已用） |
| **C4** §6 C3 低阶像差锚定（Z5–Z11）/ C4 | `nuisance_prereg_20261208.md` §6 C3–C4 (L94–95) | Z5–Z11 逐个注入，非平坦参考下可辨识 | **未开始** | 无 | C2 判负后按纪律停手；待 A1 光瞳澄清后重启 | 是 |
| **D1** P1–P4 前置核对 + D1–D6 采集条件 | `nuisance_recapture_c1_c4_preflight_20261208.md` P1–P4 (L13–16)、D1–D6 (L37–42) | 全 ☐ 勾选才进采集 | **无证据** | 文档 P1–P4 仍全 ☐；但 C1/C2 实际已落盘（见 C2/C3 行）→ 过程证据存在，清单未回填 | 回填实际执行状态，或注明由哪次会话放行 | 否 |
| **E1** S0 离线口径定稿 + `canonical_geometry.json` | `jitter_stable_differentiable_experiment_plan_20261208.md` §2 S0 (L39–56) | `canonical_geometry.json` 写清帧尺寸/ROI/origin/crop/模板来源与缩放 | **无证据** | 全仓库未见 `canonical_geometry.json`（grep 仅命中计划引用） | 先产出 S0 定稿；run8 `crop=128 @ [550,487]` 对原 128 模板为首要嫌疑 | 否 |
| **E2** S1 上机门禁（SN/面板双读/锁/曝光/2π 预检） | `jitter…20261208.md` §3 S1 (L58–64) | 任一失败即停 | **未开始** | 无 | 依赖 S0 与 SLM #1 控制器恢复 | 是 |
| **E3** S2 抖动表征（reference-only） | `jitter…20261208.md` §4 S2 (L66–76) | 最坏漂移 >1 px 即停 | **未开始** | 无（既有 S1f 只归因 ~1.6 px 抖动，不替代本阶段） | 依赖 S1 | 是 |
| **E4** S3 几何短采 | `jitter…20261208.md` §5 S3 (L80–89) | cosine <0.8 即停 | **未开始** | 无 | 用 S0 canonical geometry | 是 |
| **E5** S4 正式 run9 | `jitter…20261208.md` §6 S4 (L91–97) | 按冻结判据逐项判 | **未开始** | 无 run9 capture 目录 | 仅 S1–S3 全过后 | 是 |
| **E6** S5 离线判读 + S6 小闭环 | `jitter…20261208.md` §7–§8 (L99–127) | S5 全过才谈 E2/E3 放行；S6 仅 S5 过后 | **未开始** | 无 | 顺序依赖 | 否 / 是 |
| **F0** 同光路 7 模单模 train 划分采集 | `train_split_capture_checklist_20261203.md` §1、§4 | `--split train`，168 ABBA + 10 标定 | **已执行通过** | `data/debug/slm_transfer/b1_single_mode_train_20261203/`（`.capture_done` probes=178、`early_stopped=false`、config grid=128、178 探针） | 采集已落盘；下游重拟合仍阻塞（见 F1） | 是（已用） |
| **F1** 物理预测模型重拟合（`--checkpoint=frozen_parameters.json`） | `train_split_forward_model_refit_20261203.md` §2 (L19–31) | 需 `fit()` 生成的合法基座 | **阻塞** | 同文件 §2：225 个 checkpoint 均早于 11-24，无 128 网格 B-1 基座；`--dry-run` 在 `--checkpoint` 即失败 | 补合法基座或改走经验 R；不得用 test 行训练绕过 | 否 |
| **F2** 从 train 划分重建经验 R | `train_split_forward_model_refit_20261203.md` §3 (L33–66) | train-only 重建 7×16384 | **已执行通过** | 同文件 §3「经验响应矩阵已重建」 | 经验 R 不能伪装成物理 checkpoint | 否 |
| **G1** `bench_geometry` 写入实测光瞳/PSF | `data/model_in_loop_hw/bench_geometry.json`；`docs/slm/slm_mil_transfer_methodology.md` | `panel_disc_radius` / `aperture` 与实测一致 | **已执行通过** | `bench_geometry.json`：`panel_disc_radius` 262、`aperture_radius_panel_px` 262、`beam_waist_panel_px` 524、`spot_fwhm_camera_px` 15.52 | 262 的可复现性由 A1 处理（本行只判文件已写入且与 12-02 证据一致） | 否 |
| **G2** W1130 方向冻结（六方向 2/2 + 十方向 α/β + blaze2d） | `hw_window_20261130_direction_freeze_prereg.md` §2 (L24–27) | 全部满足才 PASS | **已执行通过** | `report/shape_trials/hw_window_20261130_direction_freeze/verdict/direction_verdict.md`（`direction_freeze_pass=PASS`，A/B/C 均 PASS） | 预注册缺陷 #2（参考角差 90°）已在 §11.5 更正 | 是（已用） |
| **G3** 面板寻址语义基线指纹 | `hw_window_20261128_panel_state_dump_prereg.md` §8–§9 | `addressing_fingerprint` 逐位相同 | **已执行通过** | 基线 `c1a9af41…`（被 W1130 P0-a 引用为对照） | 缺字段则 `not_assessable` | 是（已用） |
| **G4** 多形状验收判据草案（pearson≥0.85 / EE_ROI≥0.70 / CV≤0.30） | `transfer_multishape_acceptance_prereg_20261128.md` §2 (L27–37) | 四条草案阈值 | **已执行失败** | `report/shape_trials/pilot_multishape_20261128/pilot_multishape_20261128.md`（4 形状 `cv_gain` 全负、8/8 `model_only`；阈值保持草案不冻结）；`target_phase_bench_synthesis_20261209` §0.3 证 EE_ROI 全部不可达 | 改为物理可达区间（见 A4）；不得按数据反推 | 否 |
| **G5** 静态 CCD PSF 适配 | `transfer_psf_adaptation_prereg_20261124.md` §1；`report/shape_trials/transfer_psf_adaptation_20261124.md` | 两道冻结门 | **已执行通过** | 报告总结论「两道冻结门全部通过；支持为显式 opt-in，默认关闭」；validation rel-L2 0.602→0.430（−28.6%） | opt-in 未默认启用 | 否 |
| **G6** 几何残差适配 | `transfer_geometry_adaptation_prereg_20261124.md` §1；`report/shape_trials/transfer_geometry_adaptation_20261124.md` | 预注册支持标准 | **已执行失败** | 报告总结论「未达预注册支持标准；`learn_geometry=False` 保持默认」 | 保持默认关闭 | 否 |
| **G7** S1e 同字节远场（D1–D6）+ S1 解锁 | `s1e_postfix_prereg_20261126.md`；`report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127.md` | D1 ≠ 同字节同远场即可解锁 | **阻塞** | 同报告：D1=`inconclusive`（H 有效 4<5、最大两两 1.665 px>1.5），S1 维持 `BLOCKED` | 确定性已修但随机抖动未改善；解锁取决于 D1 | 是（已用） |
| **G8** S1f 抖动归因（三变体分层） | `s1f_jitter_attribution_prereg_20261127.md`；`report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_official_20261127.md` | `ratio ≤ 1.3` | **已执行通过** | 同报告：裁定 V1「读取/提取主导」（readout 0.820 px、write 0.136 px、ratio 1.165）；不改变 S1 `BLOCKED` | 写屏随机性非主因 | 是（已用） |
| **G9** 离轴效率匹配复算 | `efficiency_match_offaxis_prereg_20261127.md`；`report/shape_trials/efficiency_match_overlap_recompute_20261130/window_table.md` | `\|mean d\| ≤ match_abs_d` | **已执行失败** | `window_table.md` §5：判定集合 `['undeterminable']`、可作为效率证据=False、`eta_s` 全负 | 交叠区通量密度高于窗均值，真实干净份额不高于 `eta_d × cap` | 否 |
| **G10** 闭环整形 A/B：G1 → G2/holdout/ABBA | `report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md`；`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md` | 全硬门通过 | **已执行失败** | 同报告：`ee_40x40` 0.05136 < 0.05268（−2.52%），`hard_failures=['ee_40x40']`、`overall_pass=false`；未采 G2/holdout/ABBA | 重定阈值/跳过被禁；归因见 B2 | 是（已用） |
| **G11** #238 二值灰度 v2 全序列采集 | `agent_notes_20261119.md` L33 / L73（原计划 `issue238_binary_gray_capture_plan_20261119.md` §6.1，主树缺失） | `--period-px 32 --frames-per-level 20` 覆盖到 1023 | **未开始** | 笔记明示「v2 二值光栅采集尚未执行」；该计划文件主树不存在（仅 `‎.worktrees/{dynamic-shaping-drift-loop,issue251}/docs/dev/` 有副本） | 需健康设备会话；开跑前 fresh open + 状态自检 | 是 |
| **G12** run8 `capture.probes` 5 参 root fix（#256 类） | `agent_notes_20261208.md`（第 5 参 `best_phase_grid` 破坏旧 4 参 `patch.object`） | 根修，使旧 4 参 probe factory 兼容 | **未开始** | 仅 `scripts/slm/run8_e1e2e3_capture_20261208.py` 加了 shim；root fix 欠 transfer lane | 旧 4 参 factory 需兼容 | 否 |

> 说明：「需设备?」标「是（已用）」表示该项已在上机窗口完成并释放；当前再评估时仍需设备窗。

---

## 硬件窗口优先级建议

按「未定度 × 窗口成本」排序（不确定性高、窗口成本低者优先；且优先解锁其它项的项）：

1. **A1 光瞳几何复核（最高优先，短扫描）** —— 唯一能同时消解 90↔262（约 2.9×）二义、并为 A2/A3/B3 解锁的物理前置。窗口成本小（一次现场剖面扫描，<约 5 min），但未定度最高，且当前因控制器打开失败（`SLM_Ctrl_Open` 返回 -10002）卡死，只能在人工恢复 SLM #1 控制器后立即做。
2. **A2 phase_sign 同相位复采（#259/#234）** —— 结束「refit 改善 vs 部署前向变差」的两跑分歧，判 C1 冲突是模型约定还是物理饱和；窗口中等，未定度高，且与 A1 同批可打包。
3. **B3 #234 §4 物理实验 A/B/C** —— 产出条件数/leakage/交叉响应与 `identifiability_gate`，信息量大；窗口较大（176 帧单模 + 平场），需前置六步预检；但在 A1 未清前不敢定模板，故排其后。
4. **A3 全面板命令复采（#247 门控裁定）** —— 与 A1 同批几乎零额外窗口成本（C5 离线 `max|diff|=0` 无信息，只能靠真实分布到光瞳外的命令）；性价比高，建议与 A1 合并成一次窗口。
5. **C4 低阶像差锚定（Z5–Z11）** —— C2 判负后重启的最近一步，给非平坦参考下的可辨识性；窗口中等。若 lead 只想推主链（光瞳→方向），可让位于 A1+A2。

（可延后：E1–E6 jitter/run9 需先做**离线** S0 定稿，暂不占窗口；G10 的 G2/holdout/ABBA 待 B2 归因结论后再排。）

---

## 口径冲突（并列来源，不作裁定）

1. **光瞳半径 90 px vs 262–270 px（约 2.9×）** —— 同一「受照光瞳半径」判据两套值。
   - 90 px：历史 ratio-band 规则（`next_experiment_plan_20261209.md` §2.1 记 #247 的历史口径；`docs/dev/next_experiment_plan_20261203.md` L12 称「过期 90 px 标注作废」）。
   - 262 / 262.5（另报 240–270）：当前 `decide_profile` 全局 argmin（`data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json`，x radius 270 / y radius 262，取小轴）；`bench_geometry.json` 已写 262/524。
   - 现状：262 未在 12-08/12-09 复现，12-09 判「待复测候选」；两值差 ~2.9× 直接改变门控面积（9.36% vs 58% 量级）。**不裁定**，等 A1。

2. **多形状验收阈值 vs 物理可达上限** —— 同一 EE_ROI / pearson 分母，阈值超过物理上限。
   - 草案线：`transfer_multishape_acceptance_prereg_20261128.md` §2 (L35–37) pearson≥0.85、EE_ROI≥0.70、CV≤0.30。
   - 物理上限：`report/shape_trials/target_phase_bench_synthesis_20261209/…md` §0.3 与 `target_phase_readiness_20261208/…md` —— EE_ROI 上限 square 0.694 / triangle 0.482 / circle 0.665 / star 0.451；pearson 上限 0.922 / 0.842 / 0.918 / 0.806。EE_ROI 对 4 形状全部不可达，pearson 对三角/星不可达。**不裁定**，A4 重定。

3. **采集窗口 / 模板尺度** —— 同 crop=128，不同 origin，且模板来源不同。
   - 设计窗：`nuisance_recapture_c1_c4_preflight_20261208.md` D6 (L42) `crop_origin_xy=[1164,1040]`、`crop=128`（取自冻结设计）。
   - run8 实采：`crop=128 @ [550,487]`（B′ 几何），却对原 128 模板（`jitter…20261208.md` §0.1/§2，L49）。这是 cosine 掉到 0.54–0.65 的首要嫌疑。**不裁定**，E1 定稿。

（次要、同样并列不裁定：`mil_transfer_loop_20261130` §1.2 仍写 `span=110` / 控制网格 384，与 `bench_geometry.json` 262/524 不一致；`phase_sign=−1` 使方向 42/42 翻正但部署前向 l2/cv 变差——`transfer_phase_b_candidates_20261209`。）

---

## 文档自身问题

1. **`nuisance_prereg_20261208.md` §6 标「未执行」已陈旧** —— C1/C2 在 2026-12-08 实际已采并落盘（`nuisance_c1_flat_20261208T070500Z`、`nuisance_c2_direction_20261208T081809Z`），但 §6 表头仍写「仍需设备放行的采集规格（未执行）」。
2. **`nuisance_recapture_c1_c4_preflight_20261208.md` P1–P4 全 ☐ 未回填** —— 与已落盘的 C1/C2 采集矛盾；清单要么补记放行来源，要么说明这些采集走了哪条旁路。
3. **`issue238_binary_gray_capture_plan_20261119.md` 主树缺失** —— 仅存在于 `.worktrees/dynamic-shaping-drift-loop/` 与 `.worktrees/issue251/` 的 `docs/dev/`；`agent_notes_20261119.md` L73 仍指向主树路径 → 断链。
4. **`next_experiment_plan_20261202.md` / `_20261129.md` 主树不存在** —— 被 `next_experiment_plan_20261203.md`、`hw_window_20261130_direction_freeze_prereg.md` 引用（`Test-Path` 均 False）→ 断链。
5. **`mil_transfer_loop_20261130.md` §1.2 陈旧数字未同步** —— 仍写 `span=110` / 网格 384，与 `bench_geometry.json` 的 262/524 不一致（`next_experiment_plan_20261203.md` 已记为未修正项）。
6. **同名校验歧义** —— `report/shape_trials/transfer_psf_adaptation_20261124.md` 与 `…/transfer_psf_adaptation_20261124/`（同名目录，目录内只有 fig1/fig2 PNG、**无 .md**）；`transfer_geometry_adaptation_20261124` 同理。判读者容易把「无 .md 的图片目录」误当报告目录。
7. **缺少当日笔记** —— 最新为 `agent_notes_20261208.md`，无 `agent_notes_20261209.md`；12-09 只有计划文件、无当日复盘。
8. **阈值区间表述不统一** —— `next_experiment_plan_20261209.md` §2.4 写「EE_ROI 0.42–0.67、pearson 0.79–0.91」，与同文件 §0.3 / 综合报告 §0.3 的「EE_ROI 0.451–0.694、pearson 0.806–0.922」略有出入，重定预注册前需统一。
