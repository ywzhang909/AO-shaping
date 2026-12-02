# 下一阶段实验计划（2026-11-30）

> 承接 [`next_experiment_plan_20261129.md`](next_experiment_plan_20261129.md)。
> 本文只整理已完成证据、同步 issue 状态并安排下一工作块；**不构成设备启动、长时间运行或参数放宽授权**。
> 设备声明：撰写本文与当日汇总、issue 扫描均**未占用 SLM / CCD / 激光**；文中所有设备数据均引自既有落盘产物。

## 0. 当日执行情况

| 工作项 | 交付 / 证据 | 裁定 | 状态边界 |
|---|---|---|---|
| P0-1 效率窗复算 | `report/shape_trials/efficiency_match_overlap_recompute_20261130/window_table.{json,md}` | 窗口**不干净**：`r0=48`、`r1=60`、`separation=59.1 px`、`overlap=27.2%`、`clean=false`；两会话 `eta_s` 全为负（−0.183…−0.1025 / −0.1681…−0.1275）；`eta_d_area_cap=0.3845–0.4576` | 现窗不能作效率证据；`clean=false` 时只报 `eta_d_area_cap` 并显式标注「非效率」 |
| P0-2 C0 配对 MDE | `report/shape_trials/c0_paired_baseline_20261130/c0_paired_baseline.{json,md}` | `effect=0.06226 < margin_gate=0.18136`、`headroom=−0.15508`、`accepted_gate=false`；`N_req=9`（忽略漂移）/`48`（含漂移），当前 `frames_per_arm=2` | 当前数据不足以宣称候选优于基线；不自动 accept |
| A2（A3）增益标定 | `report/shape_trials/closed_loop_gain_calibration_20261130/gain_calibration.{json,md}` | 实测/预测兑现率均值 **−0.0829**、sd 0.2107；6 轮中 5 轮反号、5 轮 95% CI 跨 0；门禁重放 0 accept | 「模型说变好」不能作为晋级依据；旧「连续 5 轮拒绝」记录在正确门禁下不成立 |
| A5（A7）响应比 | `report/shape_trials/single_mode_response_ratio_20261130/response_ratio.{json,md}` | 归档 ladder 三档 `β=16.81/6.08/2.25`（比值 0.1341），`β·amp=0.336/0.304/0.226` 不恒定 | 归档数据不是相位响应，不能判 B-1；须按 B-1 规格重采 |
| B-1 单模 ABBA 采集 | `data/debug/slm_transfer/b1_single_mode_20261130/`（178 samples、840 帧、Z5–Z11×6 repeats×±0.10 rad，曝光 0.036/0.069 ms，无饱和） | 采集质量可用：同号重复 corr 中位 **0.999**、repeat corr **0.902**、差分 SNR **4.30** | 脚本与分析产物尚在工作树，未提交；只作工作树证据 |
| B-1 方向复核 | `report/shape_trials/single_mode_abba_20261130/abba_analysis.json` | 冻结物理预测模型 `direction_corr` 中位 **0.014**、**0 agree / 42 contradict**；predicted diff RMS **1.01–4.32 counts** vs measured **124–1245 counts**；origin 与实测质心差 **(+92.3, −157.9) px** | 本窗口内冻结物理预测模型不能作梯度/增益先验；需重拟合与几何/零级对齐 |
| W1130 P0-a 面板态 | `data/debug/hw_window_20261130_panel_state/20261130T052205Z/` | **MATCH**：`addressing_fingerprint=c1a9af41…7152`，与 11-28 基线逐位相同，`overall_status=ok` | SLM SDK 只读约 10 s，`slm_released=True`、`residual_processes=0` |
| W1130 P0-b 轴路由 | `report/shape_trials/hw_window_20261130_direction_freeze/route/axis_route_assert.md` | **PASS（批量中位数口径）**：8/8 帧 `axis=row`、8/8 主级可定位；pitch 中位 **58.264 px ∈ [57.46, 59.80]**；单帧 59.847 越上界 0.047 px 列为信息项 | 判门对象在采方向数据前已冻结；轴路由正误由 `axes_seen` 判定 |
| W1130 六方向 / 十方向 | `data/debug/hw_window_20261130_dir_r1_aborted_20261130T1239Z/`（0 帧） | 打开 SLM 即 `-10002 未找到USB设备`，4.6 s 退出，cam 未打开；同时刻 MIL 车道同样失败 | **窗口暂停**；无方向冻结结论，A/B/C 判据不得跨窗口迁移 |
| MIL 10 轮验收 | `docs/dev/mil_transfer_rounds_checklist_20261130.md`、`report/shape_trials/mil_transfer_loop_20261130/` | 代码侧交付自动曝光（`3d40062f`）与模式基缓存（`052e0597`）：`build_fit_model` 稳态 **0.935→0.245 s（3.8×）**、单次 refit **2.504→1.659 s（1.51×）**；孪生 A/B 默认 **2.740→0.902** | 设备侧 10 轮 `rounds=0`、exit 4、锁 211.85 s 后正常释放；**无实测质量/耗时数据**，孪生结果不作设备侧证据 |
| 持续整形复测 | `report/shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md`（11-30 回填） | 定位真实根因：640×640 命令相位被 1:1 居中补零进 1200×1920 面板，前向却按铺满面板解释，过敏 3–4×；按真实交付几何重建后 `phase_gain=1.0` 可复现 9 帧至 corr **0.966–0.974** | 复测 9 轮后 abort；12×12 端点模型可达上限 **0.86–0.89**；第三次设备运行**须另行授权** |
| 可搬光分析整理 | `movable-light` 子命令、`src/ao_shaping/tools/slm/calibration/diffraction_efficiency/` | 复算入口归拢完成 | 离线工具完成不等于效率判据通过；窗口仍以 P0-1 结论为准 |
| 远期路线图 | `docs/dev/roadmap_multimodal_xai_20261130.md`、`docs/diagrams/ao_shaping_target_architecture.*` | 多模态统一表征与人机可解释性列为远期规划，不替换现有运行时骨架 | 非当前实现；不改变本期实验优先级 |
| 设备纪律补充 | `dc04299c`、`7be853a8`、`89de3485` | 登记 `-10002` 为设备不可达、勿反复 open；排队设备运行须配 `--post-acquire-delay-s 210` | 规则性文档，不占设备 |

## 1. Issue 同步结论

当日已在上游 issue 追加带落盘证据的评论；**未关闭任何 issue**，因为没有一项满足整项验收。

| Issue | 当日证据 | 动作 / 状态 |
|---|---|---|
| #247 光路标定：零级探测与可微前向校正 | W1130 P0-a/P0-b PASS；六方向因 `-10002` 中止；B-1 显示模型 origin 与实测质心差 `(+92.3, −157.9) px` | 已评论；**维持 OPEN**。恢复设备后按预注册顺序续跑，不反复 open |
| #254 P0 Transfer 效率与闭环复用 | P0-1 `clean=false` + `eta_s` 全负；P0-2 MDE 拒绝；A3 兑现率 −0.0829；A7 归档不可标定 | 已评论；**维持 OPEN**。T2–T7 未完成，T5/T6 仍阻塞 |
| #235 物理预测模型输入一致性 | B-1 同窗口 direction corr 中位 0.014、0/42 agree；差分幅度偏小 59–1016× | 已评论；**维持 OPEN**。这是输入一致性问题的直接量化证据 |
| #234 物理预测模型迁移实施 | refit 加速已交付；设备侧 10 轮因设备不可达未执行；三档微调/结构化探针/在线回灌仍缺完整报告 | 已评论；**维持 OPEN** |
| #221 现状与下一步 | 测量可重复但冻结方向不可用；效率窗不干净；持续整形根因已定位 | 已评论；**维持 OPEN** |
| #213 收敛效率 / 保真度 / 高维优化 | A3 与 B-1 均指向「前向方向/幅度不可用」，二阶优化不是当前瓶颈 | 已评论；**维持 OPEN** |
| #256/#257/#258 | 当日由 dev 文档迁出的重构任务，尚无实施提交（`offset_runner.py` 仍在 `runners/slm/`） | 新建即 OPEN，未评论、未关闭 |

## 2. 下一工作块：先恢复设备与模型可用性，再谈效率/迁移

| 优先级 | 动作 | 输入 / 验收 | 状态边界 |
|---|---|---|---|
| P0 | 恢复 SLM USB 枚举 | `Get-PnpDevice` 重新出现 Santec/FTDI 类设备；单次 `Open→Close` 成功并落 `released.json` | 物理层问题（电源/线缆/控制器），两车道同时重试无意义；不得反复 open |
| P0 | B-1 重拟合与同数据方向复核 | 用 `b1_single_mode_20261130` 重拟合，按 **B > A > C** 顺序比较；held-out repeat 上 direction corr 与符号一致率显著改善 | 在方向门通过前，冻结 forward 不得用于闭环增益/迁移验收；不调整 B-1 区间 0.8–1.25 |
| P0 | 模型几何 / 零级对齐 | 显式核对 `origin`、缩放、`shift_phase`、panel 灰度/2π 编码；复现 `(+92.3, −157.9) px` 偏移来源 | 与 #235/#247 同源；未对齐前不冻结方向映射 |
| P0 | 干净效率窗重采 | 沿用既有口径，选取 ±1 与 0 级不重叠窗口；`clean=true` 才计算 `eta_s` | 不新增判据；`clean=false` 继续只报 `eta_d_area_cap` 并标「非效率」 |
| P0 | C0 配对补帧 | 每个变体帧数达到 `N≥9`（忽略漂移）或 `N≥48`（含漂移）；复查饱和 | `margin=0` 仍不可接受；禁止自动 accept |
| P1 | #247 六方向 / 十方向补采 | 设备恢复后按 `hw_window_20261130_direction_freeze_prereg.md` §10 续跑；六方向 2/2、十方向 α/β 按原判据 | 每一新窗口重新寻址校验；旧窗口结论不迁移 |
| P1 | MIL 设备侧 10 轮 | 设备恢复后按清单重跑；固定并记录位深（闭环 8 bit / ABBA 12 bit 不可互比）；记录实测质量、耗时、帧门禁 | 孪生 A/B 只作配置旁证；不改代码补测 |
| P1 | 持续整形第三次运行 | 任务型端点 12×12，验收沿用 11-28 契约；模型可达上限 0.86–0.89 | **须当次明确授权**；未授权不排设备窗口 |
| P1 | ABBA 产物入库 | 提交 `scripts/slm/single_mode_abba_*_20261130.py`、`report/shape_trials/single_mode_abba_20261130/`，并登记 provenance | 当前仅工作树证据；未提交前不得作为 issue 关闭依据 |
| 暂停 | transfer light/none 效率比较 | 仅在 #234/#236 双门通过且 #247 映射冻结后恢复 | T6 仍无合格物理配对证据 |
| 暂停 | 二阶/自然梯度优化器 | 待前向方向门通过后再评估 L-BFGS/HVP/多尺度 | 方向错误时二阶方法只会更快沿错误方向走 |

## 3. 数据与报告纪律

1. 当日 ABBA 数据、分析 JSON 与脚本仍为未提交工作树内容；在入库并登记 provenance 前，只能引用为工作树证据。
2. 报告中的设备结论必须带 `released.json` / `device_lock.json` 的 `held_s`、`released`、`release_error` 实测值。
3. 位深必须逐路径固定记录：B-1 ABBA 为 12 bit（峰值 1704–3575、无饱和），MIL 闭环按 8 bit 交付（`full_scale=255`）；两条路径的门禁阈值不可互比。
4. `clean=false` 的效率窗、`accepted_gate=false` 的配对结果、`rounds=0` 的设备运行均不得写成「已完成验收」；局部工具交付不改变整项 issue 状态。
5. 后续设备工作仍须逐次预注册、光路预检、单设备串行与锁释放留痕；本文不构成任何设备启动许可。
