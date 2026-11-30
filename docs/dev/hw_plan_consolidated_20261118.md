# 2f 整形实验计划（合并版 / 2026-11-18）

> 本文件是 2f 整形**所有待办实验任务与离线判读的唯一入口**（single source of truth）。
> 它把此前分散的三份计划合并为一条「离线优先 → 一次窗口集中实验」的执行线，目标是在
> **保证结论质量的前提下压缩物理设备（SLM #1 + Daheng CCD #0）占用时间**。
>
> 被合并的原子计划（保留作细节依据，状态以本文件为准）：
> - `docs/dev/hw_direction_test_plan_20261117.md`（P1–P5 方向门槛）
> - `docs/dev/next_hw_plan_transfer_candidates_issue247_20261117.md`（K 候选 + #247）
> - `docs/dev/hw_ccd_mode_test_plan_20261118.md`（ccd_mode light/none）
> - `docs/dev/axis_mismatch_independent_capture_plan_20261118.md`（轴失配独立采集与三个变体回验；
>   2026-11-18 新增，预注册已就绪，是 D2 解混淆的必跑段）
>
> 另有下列相关文档，已确认**不构成本次窗口的独立实验任务**（在案，但非本窗口）：
> - `docs/相差光路多方案整形对比实验方案_v1.0.md`：远期六方案对比（20+4 run，约 2 工作日），另立窗口。
> - `docs/自适应 SPGD 光束整形闭环：完整方案总结.md`：SPGD 闭环设计方案稿，非执行计划、无设备段。
> - `report/shape_trials/hw_depth_matched/hw_depth_matched_20261105.md`：`forward_model_transfer_plan` 的
>   P3–P6 闭环阶段**已明确推迟**，门槛与本文决策门 D1（模型方向）同源，模型修好后再议。
>
> 设备纪律见 [hardware_discipline.md](hardware_discipline.md)；六步光路探测见
> [ao-optical-path-calibration SKILL](../../libs/skills/ao-optical-path-calibration/SKILL.md)。
> 任何实验动作前后必须在回复中明确报告：占用设备、做了什么、何时释放、是否正常关闭。
>
> **📌 2026-11-20 状态更新**：本文件的 §2 状态表已按当日证据刷新（transfer 双门 fail → light/none 暂停；
> #238 11-20b 低漂移复采完成但不达标；P1 四口径对账落盘）。当日另有两条**新工作线**，结果不入本合并版执行队列：
> - 动态整形速度解耦采集（30/30 ok，实测约 2.3 fps，瓶颈 SLM 写入+换槽）：
>   `report/shape_trials/speed_decouple_capture_20261120.md`，冻结方案见
>   `dynamic_decoupling_experiment_plan_20261120.md`；后续 GUI 接入见 issue #252。
> - #247/#238 硬件窗口 b（11-20b）与下一步编排：`docs/dev/hw_window_20261120b_issue247_238_results.md`、
>   `docs/dev/next_experiment_plan_and_capture_20261120.md`。两 issue 均维持 OPEN（轴映射矛盾未解；
>   #238 无暗场+4 帧/灰度不达 §6.6 永久报告门槛）。
>
> **📌 2026-11-23 状态更新（council 裁决）**：本文件 P3/P4 行（§2）与 S5/S6 段（§4）按本条重写。
> ① 11-20 已执行的是上游资格轨 **P3a/P3b**（Z5–Z11 ±0.05 rad ×2 pass = 14 对 + Z4–Z11 ×{0.10,0.20} rad
> 78 行），**不是** S5 的 176 帧结构化探针；结果：方向门 pooled **4/14**（fail，仅 Z8 两 pass 都过）、
> 强度门 12/12 fail（worst relL2 **0.8849** vs δ=0.20）。
> ② 但 11-20 数据为 **Mono8**（违反 Mono12 纪律），8-bit 预言机地板审计（同图样另一帧当完美预测）
> relL2 0.191–0.315、**中位 0.244 > δ=0.20** → 强度门判决降级为 **not_assessable**（δ 不放宽，
> 仅注明适用前提：测量地板 ≤ δ/2=0.10）；方向门 4/14 在「#247 映射未冻结前 fail 不能归因于模型本身」
> 治理条款下（`next_experiment_plan_and_capture_20261120.md` §5.3）判为**不可归因**（#247 至 11-23 仍未冻结）。
> ③ 可分辨性审计（pass1 vs pass2 实测差分 Pearson）：6/7 模可分辨
> （Z5 .927 / Z6 .857 / Z8 .976 / Z9 .784 / Z10 .893 / Z11 .853），Z7 两 pass 反号（−0.315）不可分辨。
> ④ P3/P4 改按 **G1–G4** 门控（§3 新增）：P3 拆零设备 P3-1（离线有限差分 Jacobian，立即）+ 176 帧
> P3-2（**暂缓、非删除**，重启前置 = G1 + P3-1 复审）；P4 门控 = G1+G3+G4（强度判决另需 G2）。
> 审计产物 `data/debug/slm_transfer/p3_gate_20261120/{resolvability,strength_floor}_audit.json`；
> 脚本 `scripts/slm/audit_direction_gate_resolvability_20261123.py`、
> `scripts/slm/audit_strength_gate_floor_20261123.py`（均只读归档帧，零设备）。
> ⑤ 同日 P3-1 有限差分审计（`scripts/slm/audit_p3_finite_difference_20261123.py`）：78 行大样本
> （Z4–Z11 ×{0.10,0.20}）方向门 pooled **2/16**（0.10 档 2/8、0.20 档 0/8；Z5–Z11 为 1/14），
> 比 14 对小样本 4/14 **更差**；口径敏感：`phase_sign=+1` → 0/16、残差取反 → 0/16、
> 生产拟合几何 → 0/16，而 `frozen_parameters.json` **无 `phase_sign` 字段**（默认 +1，与门协议 −1 不一致）。
> ⑥ P3-1 Jacobian：可辨识率 **0.143**（1/7，仅 Z11）、列相关 cond **48.8**；同一 P0 配方在本台复算
> 得 **50.4 / 0.143** ⇒ P0 的 `0.0 / 17425` 主要是几何口径产物，**不可相减**；实测 6/7 列两两耦合
> |r| ≥ 0.76–0.92、对角/非对角比 0.88/0.80 < 3 ⇒ 矩阵门不过。

---

## 1. 总原则：集中实验一次，数据分包离线处理

压缩设备时间靠一条主线加三个杠杆。主线是**把确需设备的段合并成一次窗口（集中实验），
窗口一结束立即关闭并释放设备；采集到的数据全部在设备下线后离线处理（而后处理数据）**，
设备只被"采集"占用，不被"分析"占用。三个杠杆按优先级：

1. **窗口前：把已落盘数据先判读完**（§3）。P1/P2/tilt/issue-247 的数据早已采集完成并干净释放，
   但 amp03/amp10 的方向判读、P1 四口径对账仍未做。这些**不占设备**，
   而且结论会决定后续哪些设备段根本不必跑——先做能直接砍掉无谓实验，窗口因此更短。
2. **窗口前：决策门先行**（§3 D1/D2/D2′）：原「离线结论若为『远场形态模型错误主导』则 P3/P4
   直接推掉」条款已于 2026-11-23 撤回（映射未冻结前方向门 fail 不能归因于模型本身，见 §3 G1–G4
   背景）；P3/P4 现按 G1–G4 门控（§2 P3/P4 行）；deswivel 归档回验已判定「直接套标定值做
   #247 闭环」不放行（D2），但物理 xy 轴失配仍未公平否定（D2′），是否为本窗口增加独立采集段
   由 D2′ 决定，不占无谓时间。
3. **窗口内：一次 SLM/CCD open/close 走完所有放行段**（§4）：K 候选验证、ccd_mode light/none、
   （若 D2′ 放行）轴失配独立采集 S7b 合并成一条链，段间冷却 ≥200 s，共用同一份 dataset/checkpoint；
   每段独立 `--out`，采完即释放，不在设备占用期做任何分析。
4. **窗口后：数据统一离线判读**（§4「每窗口后处理」）：S1–S6、S7b 的判读、报告、issue 回写全部在
   设备下线后完成，不重占设备。

一句话：**采集尽可能挤进一次窗口，分析全部搬到窗口外**——这正是压缩物理设备占用时间的关键。

---

## 2. 全量任务状态表（完成标记基于落盘证据）

| # | 任务 | 状态 | 证据 / 产物 | 占设备？ |
|---|------|------|-------------|---------|
| P1 | 零级定心差分刀口（#235） | ✅ 采集完成；✅ 四口径离线对账已落盘（2026-11-20） | `data/debug/issue235_center_20261117/`（`flat.npy`/`summary.json`）；刀口中心 x≈889, y≈590；对账见 `report/shape_trials/issue235_zero_order_four_method_20261120/` | 否（数据已在盘） |
| P2a | 方向门槛 14 帧基线（0.03 rad） | ✅ 采集 + 分析完成 | `report/shape_trials/model_direction_hw_20261117/`；锚点相关 −0.16、N4 预测 4.4e-5 vs 实测 3.68 counts | 否 |
| P2b | 方向门槛 amp03 / amp10 + 新 checkpoint 注入回放 | ✅ **离线判读完成：fresh fit 方向失败** | `report/shape_trials/fresh_checkpoint_direction_gate_20261118/fresh_checkpoint_direction_gate_20261118.md`；新 checkpoint amp03/amp10 各 0/3 ≥0.50；11/07 单模屏上的合成 hybrid 未通过每档 10/14 标准且跨 epoch，不作为 checkpoint 通过证据 | 否 |
| — | 真线性 ±tilt 补采（#247） | ✅ 采集完成并释放 | `data/debug/issue247_tilt_20261117/`（13 组 Mono12，0 饱和，22:06:10 释放） | 否 |
| — | #247 零级/目标级分离判读 | ✅ 完成（报告已写） | `report/shape_trials/issue247_zero_order_20261117/`；零级稳定 ≤2.3 px、目标级分离 109–119 px、+88.544° 轴旋转 | 否 |
| — | #247 旋转映射离线回验（deswivel 三变体） | ✅ 归档数据回验完成（结论：无收益） | `data/debug/deswivel_forward_inverse_20261118/axis_three_arms/report.json`；held-out r² baseline 0.55534 > corrected 0.54347 > axis 0.54242，逆向 CV baseline 1.20561 最低；baseline ramp_matrix 就在 eval 帧上拟合，故只否定“直接替换矩阵”，不否定物理失配 | 否 |
| — | 轴失配**独立**采集 + 三变体回验 | ✅ 完成（结论：无收益，见 §3 D2′） | 新会话 `data/debug/slm_transfer/axis_mismatch_validation_20261118/`（`capture`/`initial`/`fit` 齐全，split 与预注册逐行一致）；回验 `data/debug/deswivel_forward_inverse_20261118/independent_20261118/report.json` + `paired_bootstrap_heldout.json`；held-out corr baseline 0.84352 vs axis 0.84115，`axis − baseline` r² −0.00348 CI95 [−0.00824, +0.00160] 含 0 | 是（已释放，锁 `holder=None`） |
| K | `--candidates K` 代码 + K=1 逐位一致 | ✅ 完成 | `differentiable_candidates.py`、`n_candidates` 主战场、golden「ALL IDENTICAL」；ruff 绿 | 否 |
| K | GPU 微基准（grid×形状×K） | ✅ 完成 | `report/shape_trials/transfer_candidates_timing_20261117/`；单步 7–51 ms、K=8 为 2.45–4.53× | 否 |
| K | K>1（K=4）真闭环验证 | 🔶 **脚本就绪、结果缺** | 采集入口 `scripts/experiments/run_transfer_window_20261119.py --segments k1 k4`；仍无 `transfer_k4` 目录；优化器占端到端 <0.5%，只验「在线实现」 | **是** |
| K | 加速轴公平筛选（K 轴 + L-BFGS，离线 GPU） | ✅ **已完成 2026-11-23（离线）**；物理复验待窗口 | `scripts/slm/sweep_kaxis_frozen_20261123.py --plot`（`5d7c8e05`）：门复现 `max_rel_dev=0.0` PASS；K=4/8 终态 cv 仅 −0.05% 而墙钟 +17.3%/+60.1%、`iters_to_k1_cv` 三档同为 115 ⇒ **K>1 严格支配、淘汰**；**L-BFGS(lr=1.0) 第 5 迭代达 K=1 终态 cv**（≈0.67 s vs 5.91 s，约 8.9×），终态 cv −0.15%、energy +2.5% ⇒ 入围；cosine −0.42% 不入选。产物 `report/slm/differentiable_opt/kaxis_screening_20261123.md`、`data/debug/differentiable_opt/kaxis_screening_20261123/screening.json`；物理复验（Adam 120 iter vs L-BFGS 早停 ABBA ≥4 次）须在批准窗口内做 | 否（离线）；复验为**是** |
| C | ccd_mode light 验证 | ⛔ **上游双门 fail，科学验收暂停**（不进 P5） | 2026-11-20 P4 双门均有效 fail（强度 `relL2=0.8849`≫δ=0.20；方向 4/14<10），见 `transfer_upstream_qualification_plan_20261119.md` §8；实现 + 13 测试就绪但不启动其 `--execute` | 否（暂停） |
| C | ccd_mode none 验证 | ⛔ **上游双门 fail，科学验收暂停**（不进 P5） | 同 light；无实测帧、需 N2 对照段，双门通过前不采 | 否（暂停） |
| C | #238 二值光栅周期扫描 | ✅ **run4 采集完成；11-20b 低漂移复采完成（非正式）** | `data/experiments/issue238_binary_phase_20261119/run4_period_sweep/`；11-20b ABBA 回文 4 段全 ok、段内前后参考变化<0.1%，但仅 4 帧/灰度、无暗场 ⇒ 不发布新 g₂π（见 `docs/dev/hw_window_20261120b_issue247_238_results.md` §3） | 是（已释放） |
| P3 | #234 结构化探针（逐模 Jacobian） | ⏸️ **重路由（2026-11-23，非删除）**：**P3-1 零设备离线有限差分 Jacobian ✅ 已完成 2026-11-23**；P3-2 176 帧采集**暂缓**，重启前置 = G1 映射闭合 + P3-1 复审表明相位族在新映射下可辨识（P0 的 0.0/17425 测于未冻结映射，仅作基线） | 11-20 已执行 P3a/P3b（上游资格轨，≠ S5 的 176 帧）：方向 pooled 4/14（fail）、强度 0.8849（降级 not_assessable：Mono8 + 预言机地板 0.244>δ）；可分辨性 6/7 模（Z7 反号不可分辨）。**P3-1（78 行大样本）**：方向门 pooled **2/16**（0.10 档 2/8、0.20 档 0/8）、Jacobian 可辨识率 **0.143**（仅 Z11）、cond **48.8**、矩阵门不过（6/7 列耦合 \|r\| 0.76–0.92、对角/非对角 0.88/0.80<3）；`frozen_parameters.json` 缺 `phase_sign`（默认 +1，协议按 −1）⇒ 口径不可复现，三变体全 0/16。产物 `data/debug/slm_transfer/p3_gate_20261120/p3_finite_difference_audit.{json,md}` | 否（P3-1 零设备）；P3-2 暂缓 |
| P4 | #233 非线性取证（编码台阶） | ⏸️ **改挂 G1+G3+G4（2026-11-23，非删除）**：G1 映射闭合 + G3 Mono12+同曝光暗场 + G4 零级 PSF 形态自洽；强度判决另需 G2（测量地板 ≤0.10，否则 not_assessable）；方向门为相对量不受 G2 门控；δ=0.20 不放宽，仅注明适用前提 | 无采集机制（暂不编写）；11-23 效率匹配 `undeterminable` ⇒ 无绝对辐射基线 | 否（暂缓） |
| — | 相差光路六方案对比 v1.0（远期总方案） | 📋 规划中，非本次窗口 | `docs/相差光路多方案整形对比实验方案_v1.0.md`；20+4 run、约 2 工作日 | 是（另立窗口） |

图例：✅ 完成 ｜ ⚠️ 数据齐、判读缺 ｜ 🔶 脚本就绪、结果缺 ｜ ❌ 待实验 ｜ ⏸️ 条件门控 ｜ 📋 远期规划

---

## 3. 第一队列：离线判读（不动设备，先做完再决定实验范围）

> 这一队全部读磁盘，不占 SLM/CCD/激光。**必须在下次实验前完成**，因为结论会删减 §4 的设备段。

1. **P2b 方向判读**（完成）：square1000 amp03/amp10 原始方向复核结果均 0/3 ≥0.50；11/18 新 checkpoint 注入回放仍为 0/3（median −0.003 / −0.048）。命令与结果见
   `report/shape_trials/fresh_checkpoint_direction_gate_20261118/fresh_checkpoint_direction_gate_20261118.md`。
   在 11/07 单模屏上诊断性混合旧 defocus/envelope 与 11/18 residual，结果每档 7/14、8/14、7/14，未过 10/14 标准且不是 epoch-matched checkpoint，不能放行硬件闭环。
2. **P1 四口径对账**：对 `flat.npy` 跑 argmax/centroid/box_centroid/ellipse 四法，两两差 ≤3 px
   则默认椭圆中心可用；CCD 侧与 panel 侧刀口中心分开比（不可混减）。
3. **#247 deswivel 回验（已完成）**：`compare_deswivel_forward_inverse_20261118.py` 已在归档
   会话 `20261117_202916` 上跑完三个变体（baseline / corrected 消旋 / axis 不消旋只修轴失配）。
   结果：held-out r² baseline 0.55534 > corrected 0.54347 > axis 0.54242；held-out correlation
   0.79145 > 0.78795 > 0.78750；逆向最终 CV baseline 1.20561 最低（corrected 1.21351、
   axis 1.21645）。交叉评估显示所有相位经 baseline 前向评估 CV 最低、经 axis 最高，差异来自
   物理预测模型而非相位质量。**关键限定**：baseline 的 `ramp_matrix` 就是在这 24 帧上拟合的，
   对 eval 帧有结构性优势；因此该结果只能否定“把标定角/比例直接替换基线矩阵”的做法，
   **不能否定物理上的 xy 轴失配假设**。要判 #247 闭环，必须在从未参与拟合的新会话上做独立验证
   （见 §3 决策门 D2′ 与 §4 段 S7b）。
4. **报告归档**：判读结论落 `report/shape_trials/`，按 [report/AGENTS.md](../../report/AGENTS.md)
   登记 provenance（`sync_report_provenance.py --check` + `test_report_provenance.py` + `ruff check .`）。

**决策门 D1（P2b 结论，已判）**：
- 新鲜 11/17 amp03/amp10 帧上，新 checkpoint 分别 median −0.003 / −0.048，均 0/3 ≥0.50；11/07 单模屏上的旧/新参数 hybrid 也未过既有 10/14 标准，且跨 epoch；
- **P3/P4 不进入硬件闭环验收**。不运行 `shape_transition_timing_20261106.py --execute`，直到当前 epoch 的单模方向屏与绝对强度校准共同证明有合格 checkpoint。详见方向门报告。

**G1–G4 重路由门（2026-11-23 council 裁决，取代「P3/P4 等 D1 放行」的旧门控）**：

> 背景：D1 的方向门 fail（0/3，11-20 复跑 4/14）在「#247 映射未冻结前，方向门 fail 不能
> 归因于模型本身」条款（`next_experiment_plan_and_capture_20261120.md` §5.3）下**不可归因**；
> 且 11-20 强度门数据为 Mono8（违反 Mono12 纪律）、8-bit 预言机地板 0.191–0.315（中位 0.244）
> > δ=0.20 —— 该批数据上连完美预测者都过不了强度门。因此「双门 fail」≠「模型错」，
> P3/P4 改按下列门控（全部先离线/先校准，再谈实验重判）：

| 门 | 判据 | 门控对象 |
|---|---|---|
| G1 映射闭合 | 四族同窗位移差 ≤1.0 px（正交/转置两种几何分别拟合取最优并记录）+ K 的 1/p 位移拟合残差 ≤1.5 px + ROI 由预测位置导出（禁止 fixed core_exclude） | P4 方向门重判、S4、P3-2 重启 |
| G2 测量地板 ≤0.10 | 同图样重复帧 oracle relL2 中位 ≤ δ/2 | 仅强度门判决（不满足 → not_assessable）；方向门是 Pearson 相对量，不受 G2 门控 |
| G3 数据纪律 | Mono12 + 同曝光暗场 + 全幅 + 饱和降曝光重拍 | 所有判决数据 |
| G4 零级 PSF 自洽 | 零级 FWHM ≤25 px + 四口径质心差 ≤3.0 px + 离焦 D 重新登记 | S1 拟合、S3 参考帧 |

- δ=0.20 **不事后放宽**；仅注明适用前提：「δ 只在测量地板 ≤ δ/2 的数据上有效」。
- 11-20 双门数字（方向 4/14、强度 0.8849）保留为**不可归因的历史证据**；G1 闭合后先离线
  重判，Z7 两 pass 反号（可分辨性 −0.315）按同根因候选症状优先零设备排查。

**决策门 D2（deswivel 结论）**：
- 归档数据三变体回验已完成，两个矫正变体的 held-out 均不及 baseline（见 §3.3），**S7（直接套
  标定值做零级校正闭环）不放行、本次窗口不跑**——按原判据“矫正未改善 held-out 不得做零级校正”，
  会越校越偏；
- 但该结论受“baseline 在 eval 帧上拟合”的混淆，物理 xy 轴失配尚未被公平否定 → 新增 **D2′**。

**决策门 D2′（轴失配独立验证，2026-11-18 已执行，判定：不消旋修正无可检出收益）**：
- 预注册已完成（`axis_mismatch_independent_capture_plan_20261118.md`、`probe_plan.json` 指纹
  `6334aeba36f06976`），train/validation 划分与冻结假设已写死；
- **已按 §4 段 S7b 在 2026-11-18 窗口执行**：全新 seed=20261118 的 24 probe 会话（34 行
  manifest，0 饱和，split 与预注册逐行一致）→ bootstrap → fit（early-stop 171）→ 三变体回验；
- 采后判据：仅 `axis − baseline` 在 held-out r²/correlation 上改善且 bootstrap 95% CI 不含 0、
  同时逆向交叉评估不恶化，才判定“不消旋的轴失配修正有收益”，进而重议 #247 闭环；
- **判定结果（按预注册规则）**：held-out correlation `baseline 0.84352 / corrected 0.84115 /
  axis 0.84115`，r² `0.67354 / 0.66998 / 0.67006`；`axis − baseline` 的 correlation
  −0.00237 CI95 [−0.00520, +0.00057]、r² −0.00348 CI95 [−0.00824, +0.00160] 均覆盖 0，
  点估计反向 → **证据不足，无收益**。逆向 CV final `0.83303 / 0.82624 / 0.82605`，差异来自
  前向几何而非相位质量；
- 因此 **#247 零级校正闭环（S7）保持删除**；物理 xy 轴失配本身仍未被否定——要判定它需要
  独立的轴失配测量（旋转标定板 / 正交光栅双向扫描），不是重跑这批三变体。
- 详细执行记录、审计数字与判定见 `axis_mismatch_independent_capture_plan_20261118.md` §9–§10。

---

## 4. 第二队列：一次设备窗口合并执行（open/close 一次，段间冷却 ≥200 s）

> **2026-11-19 执行补记**：首个窗口 `data/experiments/transfer_window_20261119/` 已尝试，整体退出码 1。k4 在 `config.validate()` 因 `side=1200` 超出默认 `window_span=220` 可容纳的 424 px 而失败（约 2 s），未打开 SLM/CCD，未生成 k4 数据；light/none 未执行。证据为窗口根目录的 `window.json`、`released.json` 和 `segments/k4.log`。锁于 `2026-11-19T07:05:44+00:00` 正常释放，`lock_released=true`、`error=null`，复查 `holder=None`。此为失败尝试，不计为完成采集；后续修正参数须使用全新窗口目录。
>
> **科学资格复核（暂缓实验）**：`side=1200` 是历史遗留参数，**离线 `plan` 同样在 `validate()` 失败**（`目标边长 1200 px 超出采样窗能容纳的 424 px`，2026-11-19 复核），并非「可行」。`axis_mismatch_validation_20261118` checkpoint 的方向门未通过；其 `relL2=0.355` 为 in-sample、无 held-out，强度门数值阈值也未预注册。替代 `LocalResponseModel` 的归档 cross-fit 结果仅为诊断（12/14 两折互为镜像、有效 6/7 模式，Z11 不复现；强度 relL2=0.217–0.261 无可用预注册门槛）。因此当前不把 `light/none` 作为科学验收放行段，先冻结独立阈值与联合判据、复核模型/曝光定义；具体结论见 `agent_notes_20261119.md` §Transfer 模型资格复核。

> 只跑 §3 决策门放行后的段。共用同一份 `--dataset` / `--checkpoint`（光路未动的最新 full run）。
> 每段独立 `--out` 目录（capture 目录不可复用）；每段自带 finally：cam.close → slm.close →
> lock.release → `released.json`。

### 前置（窗口开始一次，任一失败即停）

1. `DeviceLock.default().holder()` == None；无竞争硬件进程（采集期**不要**跑含
   `Santec SLM` / `tilt` / `defocus` 关键词的长查询——曾误判为硬件进程致 census 延迟 84 s）。
2. 六步光路探测（曝光不超量程 / SLM 相位自检 / A=0 焦点确认），写 `optical_path_record.json`。
3. `require_drive_board_entry(slm)` + `serial_source()=="driveboard"`；`set_bit_depth(12)` 与
   `effective_full_scale` 双重确认 Mono12（8-bit 下 1 count≈7%，均匀度结论无效）。
4. 启动加 `--wait-until-idle 600`；段间冷却 ≥200 s，**禁止背对背 open/close**（驱动板假死 `ReadSU=-1000`）。

### 合并执行链

| 顺序 | 段 | 命令要点 | 时长估计 | 门控 |
|---|---|---|---|---|
| S0 | 光路探测 + 曝光标定 | 六步 SKILL，0.05 ms 基线 | ~5 min | 无（必跑） |
| S1 | Transfer K=4 闭环验证 | `--candidates 4 --execute`（K=1 基线可复用既有，不必重跑） | ~5 min | 无 |
| 冷却 | — | SLM 关闭 ≥200 s，确认锁空 | 200 s | — |
| S2 | ccd_mode light | `--ccd-mode light --dataset <latest>/capture --checkpoint <latest>/fit/frozen_parameters.json --shapes square --side 80`（≤424；旧写 `--side 1200` 已证超窗） | ~3 min | 无 |
| 冷却 | — | ≥200 s，锁空 | 200 s | — |
| S3 | ccd_mode none | `--ccd-mode none --dataset <同上> --checkpoint <同上>`（不开相机） | ~2 min | 无 |
| 冷却 | — | ≥200 s，锁空 | 200 s | — |
| S4 | N2 none 相位单次拍帧（可选） | 上屏 none 合成相位，用 transfer validate 拍 3 帧 | ~2 min | 有时间才做 |
| 冷却 | — | ≥200 s，锁空 | 200 s | — |
| S5 | P3-2 结构化探针（R=1） | 幅度 {0.02,0.05,0.10}×±×重复，Noll 9 holdout，176 帧 | ~10 min | **暂缓（2026-11-23 重路由）**：本次窗口不执行；重启前置 = G1 映射闭合 + P3-1 离线 Jacobian 复审表明可辨识（§3 G1–G4） |
| 冷却 | — | ≥200 s，锁空 | 200 s | — |
| S6 | P4 编码台阶扫描 | 与 P3 同 session 插入，6 档×5 帧 | ~3 min | **暂缓（2026-11-23 重路由）**：门控 G1+G3+G4；无绝对辐射基线（11-23 效率匹配 undeterminable） |
| 冷却 | — | ≥200 s，锁空 | 200 s | — |
| S7 | #247 零级校正闭环（直接套标定值） | panel-x/y 斜坡，零级漂移 ≤2 px 且目标级按预测移动 | ~5 min | D2 **未放行**（见 §3） |
| S7b | 轴失配独立验证采集 | 全新 seed=20261118、24 probe 的 transfer capture（`--save-dataset`），采后离线三变体回验 | ~10 min + 冷却 | ✅ 已执行（2026-11-18 09:30–09:32 采集，设备已释放；判定见 §3 D2′） |

- D2 已判定不放行 → **S7 本次窗口删去**；S5/S6 按 2026-11-23 重路由为**暂缓**（门控 G1–G4，见 §3），
  不是「随 D1 删去」——P3 拆出零设备 P3-1 立即做，P3-2/P4 保留待 G1 闭合后再排。
- S7b 与 S7 互斥：S7b 采完立即释放设备，三变体回验（compare 脚本）在设备下线后离线完成。
- **S7b 已于 2026-11-18 执行完毕**：`capture`（34 行、0 饱和、split 与预注册一致）→ `bootstrap` →
  `fit`（early-stop 171）→ `compare`（guard 通过）→ 配对 bootstrap；设备锁 `holder=None`。
  结论“无收益”，**不再需要下一窗口重跑**。
- 若 D1 未放行且 S7b 也不跑，本次窗口只剩 S0→S4（约 20 min 设备 + 冷却）。
- 每段记录：SLM/CCD 打开/关闭时间、`slm_closed/camera_closed/lock_released`、exit code、峰值不饱和。

### 执行入口（2026-11-19：transfer 尚未采集；#238 run4 已成功采集）

S0 之后，S1–S3 由**一个**窗口脚本串起来（它负责等锁、段间冷却 200 s、每段独立 `--out`、
释放与 `released.json`/`window.json` 证据）；**不要**手敲逐段 `transfer run`，那会漏掉锁与冷却：

```powershell
# 先 dry-run 核对 argv 与落盘目录（不建目录、不碰设备）
.venv\Scripts\python.exe scripts/experiments/run_transfer_window_20261119.py `
  --window data/experiments/transfer_window_<date> `
  --dataset <latest>/capture --checkpoint <latest>/fit/frozen_parameters.json `
  --segments k1 k4 light none --shapes square

# 说明：`--side` 不给就沿用 transfer 默认 80 px；采样窗半跨 220 px 只容得下 ≤424 px，
# 不要再写历史的 `--side 1200`（会在子段 validate 直接失败）。要更大目标须同时
# 加大 `--window-span`（如 640）并升 `--capture-grid`（如 384）与 `--control-grid`（如 640），
# 否则 FFT 可达窗 / 导出分辨率够不着。

# 获用户授权 + 六步光路探测通过后，再追加 --execute
```

#238 的周期增量走另一个窗口脚本（32/48 px，各约 10 min，段间同样冷却，
`lock_mode="segment"` 由子段各自取放锁）：
`scripts/experiments/run_issue238_period_sweep_20261119.py --run-dir data/experiments/issue238_binary_phase_20261119/run4_period_sweep`。
**run3 因抢锁失败、无数据且目录不可复用，不得引用；已成功采集的是 run4**（见 §7.3）。

两个脚本都只在 `--execute` 下占用设备；无 `--execute` 时只打印计划（不建目录、不导入设备模块）。
数据落盘与采集状态的完整对照见 §7。

### 每窗口后处理（设备下线后，不占设备）

- 判读 S1（墙钟 / loss / 无 0 饱和），S2（A–B–B–A 实测 CV/IoU vs full 基线，退化 <20% 相对可接受），
  S3/S4（none 开环实测 CV 对照 model_cv 0.66 vs 实测 5.01 假收敛量级），S5/S6（按各自判据），
  S7b（设备下线后跑 `compare_deswivel_forward_inverse_20261118.py --fit-dir <S7b>/fit --calibration
  issue247 JSON`，只比较 held-out 行与逆向交叉评估；判据见 §3 D2′）。S7 本次窗口已删去，无后处理。
- 逐项回写 issue（#229/#233/#234/#235/#247）并附 commit id；结论落 report（含 provenance）。

---

## 5. 红线与不做

- 任何饱和 → 当段 abort，不重试；峰值触顶 0.98 满量程 → 降曝光重拍该档，不裁数据。
- 背对背 SLM open/close 禁止；冷却不满不进下一段；驱动板假死 → 停手、手动重启、当日不再续。
- `serial_source` 非 driveboard → 探针无效，不写结论；`--out` 目录已存在 → 换新目录。
- **不改任何 MIL 文件**（`model_in_loop_shaping.py` / `slm_model_in_loop.py` /
  `shaping_controls.py` / `test_model_in_loop_shaping.py`）——已确认全部未动。
- ccd_mode 不并入口径到 GUI（runner 暂不暴露，CLI 先行）。
- 远期「相差光路六方案对比 v1.0」（20+4 run、约 2 工作日）另立窗口，不并入本次。

## 6. 设备占用报告模板（每段粘贴）

```
段 Sx | 占用：SLM #1 / CCD #0 / 激光 | 开始 HH:MM:SS | 释放 HH:MM:SS
动作：<做了什么> | released.json：slm=<t/f> cam=<t/f> lock=<t/f> | exit=<n> | 异常=<无/...>
```

---

## 7. 脚本与数据落盘（2026-11-19 增补）

### 7.1 目录约定

- **新采集统一落 `data/experiments/<experiment>/<window>/<segment>/`**（`data/*` 已在
  `.gitignore` 内，不进 git）。每段一个独立目录：子进程一律 `out.mkdir(exist_ok=False)`，复用会直接拒绝。
- **历史已采数据保持原位不动**（`data/debug/...`）：报告、provenance 与多个脚本按原路径引用，
  搬动会断链；`data_debug_cleanup.py` 的在飞保护也按原目录判断。
- 窗口目录写完即自证：`window_plan.json`（段表 + argv + 冷却/等待参数）、
  `segments/<name>.{json,log}`（起止 UTC / 墙钟 / 退出码 / 子段产物清单）、
  `released.json`（锁释放回读）、`window.json`（总表 + `stopped_after` + `all_ok`）。

### 7.2 脚本清单（transfer 未执行；#238 run4 已执行）

| 脚本 | 覆盖段 | 数据落盘 | 状态 |
|---|---|---|---|
| `scripts/experiments/_window.py` | 共用信封：`wait_until_idle` → 段间冷却 → 每段独立 `--out` → 证据；锁归属由 `lock_mode` 决定（`window` 全程持锁 / `segment` 子段各自取放） | — | 就绪（ruff clean；dry-run 通过，未建目录） |
| `scripts/experiments/run_transfer_window_20261119.py` | S1（`k1`/`k4`）、S2（`light`）、S3（`none`） | `data/experiments/transfer_window_<date>/{k1,k4,light,none}/` | 就绪；**未采集** |
| `scripts/experiments/run_issue238_period_sweep_20261119.py` | #238 run4：32/48 px 二值光栅周期扫描（`lock_mode="segment"`） | `data/experiments/issue238_binary_phase_20261119/run4_period_sweep/period{32,48}/` | ✅ **已执行成功**（见 §7.3）；run3 因抢锁失败、目录不可复用 |

两者都是 `--execute` 门控，且**只做采集不做判读**：

- 无 `--execute`：只打印每段完整 argv 与落盘目录，**不建目录、不导入设备模块**（已验证）；
- `light`/`none` 缺 `--dataset` 或 `--checkpoint` 时在加锁前即拒绝（计划要求显式传，防静默退化）；
- 任一段非零退出 → 停止整个窗口，`stopped_after` 记名，不自动续跑（非零退出多为驱动板/USB 故障）。

**为什么必须包一层**：`python -m ao_shaping.tools.slm.transfer run` 自己不拿 bench
`DeviceLock`、也没有 `--wait-until-idle`；`scripts/slm/issue238_gray_phase_probes.py`
自带锁与等待，但一个窗口里连续跑多周期需要「一把锁贯穿 + 段间冷却」。两条纪律原先都没有实现。

### 7.3 数据采集状态（截至 2026-11-23）

**2026-11-23 本轮**：占用 SLM #1 + 大恒 cam 0 + 1064 nm 激光，完成效率匹配窗口
（16 帧，verdict `undeterminable`）与 #247 波形判别窗口（60 帧，verdict
`patch_position_specific`）；两次采集均正常释放设备与锁。2026-11-20 另外完成动态解耦
T4/T5 速度窗口（30 条 transition，2.3 fps，`data/debug/slm_transfer/speed_decouple_capture_20261120_v2/`）。
同日**零设备**完成两项门审计：方向门可分辨性上限（pass1 vs pass2 实测差分 Pearson，6/7 模可分辨，
Z7 −0.315 不可分辨）与强度门 8-bit 预言机地板（逐 holdout 0.191–0.315、中位 0.244 > δ=0.20）；
产物 `data/debug/slm_transfer/p3_gate_20261120/{resolvability,strength_floor}_audit.json`，
脚本 `scripts/slm/audit_direction_gate_resolvability_20261123.py`、
`scripts/slm/audit_strength_gate_floor_20261123.py`。

| 段 | 状态 | 数据路径 | 备注 |
|---|------|---------|------|
| P1 零级定心（#235） | ✅ 已采集 | `data/debug/issue235_center_20261117/`（`flat.npy`/`summary.json`） | ✅ 四口径离线对账已落盘（2026-11-20，`report/shape_trials/issue235_zero_order_four_method_20261120/`） |
| P2a 方向门槛 14 帧 | ✅ 已采集 + 已判读 | 报告 `report/shape_trials/model_direction_hw_20261117/` | — |
| P2b amp03/amp10 | ✅ 已采集 + 已判读 | `data/debug/square1000_model_diag_20261117b_amp10/` 等；判读 `report/shape_trials/fresh_checkpoint_direction_gate_20261118/` | 方向失败，D1 未放行 P3/P4 |
| 真线性 ±tilt（#247） | ✅ 已采集 | `data/debug/issue247_tilt_20261117/`（13 组 Mono12，0 饱和） | 已判读，报告 `report/shape_trials/issue247_zero_order_20261117/` |
| S7b 轴失配独立采集 | ✅ 已采集 + 已回验 | `data/debug/slm_transfer/axis_mismatch_validation_20261118/`（`capture`/`initial`/`fit`）；回验 `data/debug/deswivel_forward_inverse_20261118/independent_20261118/` | 结论「无收益」，不再重跑 |
| #238 run1（16 px） | ✅ 已采集 + 已判读 | `data/debug/issue238_binary_phase_20261119/run1/` | g₂π≈964 ±13 系统 |
| #238 run2_period32 | ⚠️ 中止、数据退化 | `data/debug/issue238_binary_phase_20261119/run2_period32/` | 725/969 帧（gray 0..928）后 USB `-10032` 中止；缺 936..1023，**不得**用于收紧 |
| #238 run3（32/48 px） | ❌ 抢锁失败、无数据 | `data/experiments/issue238_binary_phase_20261119/run3_period_sweep/` | 子段与父窗口抢同一把锁，0.4 s 拒绝启动、未开设备/未采帧；目录不可复用 |
| #238 run4（32/48 px） | ✅ 已采集 + 已离线拟合（不采纳为标定） | `data/experiments/issue238_binary_phase_20261119/run4_period_sweep/period{32,48}/` | 两段各 969 帧、ok、设备与锁正常释放；fold g₂π=952.6 [948,956] / 946.9 [945,950]，均低于回读 993；漂移 13–32%、残差高、CI 只含帧噪声，不改 LUT/#238 仍 OPEN；判读见 `issue238_binary_gray_capture_plan_20261119.md` §6.5 |
| S1 K=1/K=4 闭环 | ⬜ 未采集 | 计划 `data/experiments/transfer_window_<date>/{k1,k4}/` | 脚本就绪 |
| S2 ccd_mode light | ⬜ 未采集 | 计划 `data/experiments/transfer_window_<date>/light/` | 脚本就绪；强度门 δ=0.20 已预注册，硬件验证仍暂停 |
| S3 ccd_mode none | ⬜ 未采集 | 计划 `data/experiments/transfer_window_<date>/none/` | 脚本就绪；硬件验证仍暂停 |
| 效率匹配 ηs/ηd（2026-11-23） | ✅ 已采集 + 已判读 | `data/debug/efficiency_match/20261123_050735Z/`（`analysis.json` / `EM_REPORT.md`） | 16 帧、0.04 ms、库内同曝光暗帧；verdict `undeterminable`（ηs 越界 + G1 组内离散 + 漂移轮 4），不作物理解释，不改门控 |
| #247 波形判别（2026-11-23） | ✅ 已采集 + 已判读 | `data/debug/hw_window_20261123_issue247_waveform_probe/`（`waveform_probe_analysis.json` / `WAVEFORM_PROBE_REPORT.md`） | 15 图样 × 4 帧 = 60 帧、0 饱和；verdict `patch_position_specific`，axis/scale/patch 门未过；不改映射标定与双门 |

### 7.4 仍未准备脚本的段

- **S5/S6（P3 #234 结构化探针 / P4 #233 编码台阶）**：2026-11-23 重路由为**暂缓（非删除）**，
  门控由「等 D1 放行」改为 §3 的 G1–G4。
  - **P3 = Jacobian 可辨识性审计，拆两段**：**P3-1 零设备、立即做** —— 基于 11-20
    `p3_zernike_20261120`（Z4–Z11 × {0.10, 0.20} rad，78 行）离线构造有限差分 Jacobian，
    重算 structured 可辨识率与条件数；G1 映射闭合后按新映射复审。P0 基线
    （structured=0.0 / cross cond 17425）测于 #247 **未冻结**映射之下，仅作基线，
    不作最终可辨识性判决。
  - **P3-2（176 帧结构化探针）暂缓**：重启前置 = G1 映射闭合通过 **且** P3-1 复审表明相位族
    在新映射下可辨识；原「D1 放行后再补」由该双门替代，采集机制暂不编写。
  - **P4 = 方向门重判 + 强度门重判（采集机制随下轮窗口计划一并编写）**：前置门 = G1（映射闭合：
    四族同窗位移差 ≤1.0 px、ROI 由预测位置导出）+ G3（Mono12 + 同曝光暗场）+ G4（零级 PSF 形态
    自洽：零级 FWHM ≤25 px、四口径质心差 ≤3.0 px）。强度门判决另需 G2（测量地板 ≤ δ/2 = 0.10），
    不满足则强度门记 **not_assessable**、不作模型判决；方向门是相对量（Pearson），不受 G2 门控。
    δ=0.20 不事后放宽，仅注明适用前提：「δ 仅在测量地板 ≤ δ/2 的数据上有效」。
  - 依据：`next_experiment_plan_and_capture_20261120.md` §5.3（映射未冻结前方向门 fail 不可归因）、
    `data/debug/slm_transfer/p3_gate_20261120/{direction,strength}_gate.json`、
    `data/debug/slm_transfer/p3_gate_20261120/{resolvability,strength_floor}_audit.json`。
- **S4（N2：none 相位单次拍帧）**：可选段，用于给 `none` 段补一个实测质量对照；
  当前 `--segments none` 只记录上屏时间戳，判读需另行安排。
