# beam-shaping 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 84 条。

## F-20261225-01 中止与风险

- **日期**：2026-12-25　**状态**：保留为　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[issue000_analytic_init_evidence_20261225.md](../../../beam-shaping/logs/plans/issue000_analytic_init_evidence_20261225.md)
- **设备任务启动脚本**：`scripts/slm/init_ablation_20261226.py`（正文推断）
- **关联排障条目**：T-beam-shaping-04

- **M3 触发（r < 0.4）**：停止可微主张，E2/E3 数据保留为负结果，论文退回「少步搜索 + 解析初相」定位；专利不受影响（独权本就不依赖可微）。
- **M1 不成立（n* > 24）**：专利独权不得以「减少迭代步数」为效果主张，改以「同一矩阵同时定尺度与位置 + 缓存命中判据」为区别特征。
- **设备侧**：SLM 背对背 >200 s 假死、`-10002` 物理层错误按 `libs/skills/slm-open-close-safety` 阶梯处理；GigE 丢帧按 `gige-frame-drop-triage` 分级，不擅自改增益。
- **漂移失控**（参考帧偏差连续 3 次 >0.25）：暂停当臂，判「本窗口不可用」，不降低门限续采。
- **口径风险**：WFS 软件读数与子孔径统计不同源，任何跨口径拼图视为无效证据，需重算后重出图。
- **E7 计时风险**：三段若不能闭合（±5%），不得只报纯求解段；必须同时报端到端与闭合偏差，否则「GPU 求解快」的表述无参照。上传段（T3）若占端到端 80% 以上，结论必须表述为「首帧瓶颈在 USB 上传而非求解」，不得只引用 T1 数字。

## F-20261223-03 自动硬停条件（任一命中立即中止并安全释放设备）

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[issue000_dynamic_closed_loop_shaping_plan_20261223.md](../../../beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-beam-shaping-09, T-beam-shaping-04

1. **物理层与驱动异常**：相机枚举为空、`INCOMPLETE`/`TIMEOUT`连续`≥3`帧、SLM报`-10002`或`require_drive_board()`失败——立即停手，严禁脚本自动重试`open()`。
2. **饱和与漂移保护**：正式帧出现任意饱和像素（`≥4095`）、SLM相邻温度变化`>2°C`或温度读取异常、平场/参考光强瞬时跳变`>30%`超出曝光补偿护栏——立即中止当前任务并归零SLM相位。
3. **闭环失稳兜底上限**：单目标在物理锚定与低维SPGD兜底均触发后连续6轮无改善，或触发3连`duplicate_candidate`且快标定刷新后仍无方向一致性——记录为该目标未达标并按配置停止或转人工确认，严禁静默跳过或无限循环。
4. **并发与锁保护**：`DeviceLock.default("bench")`未获或发现其他台架进程占用——立即退出；跨会话排队强制`--post-acquire-delay-s 210`。

## F-20261223-02 中止与风险

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[issue000_dynamic_closed_loop_shaping_plan_20261223.md](../../../beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-09

### 自动硬停条件（任一命中立即中止并安全释放设备）
1. **物理层与驱动异常**：相机枚举为空、`INCOMPLETE`/`TIMEOUT`连续`≥3`帧、SLM报`-10002`或`require_drive_board()`失败——立即停手，严禁脚本自动重试`open()`。
2. **饱和与漂移保护**：正式帧出现任意饱和像素（`≥4095`）、SLM相邻温度变化`>2°C`或温度读取异常、平场/参考光强瞬时跳变`>30%`超出曝光补偿护栏——立即中止当前任务并归零SLM相位。
3. **闭环失稳兜底上限**：单目标在物理锚定与低维SPGD兜底均触发后连续6轮无改善，或触发3连`duplicate_candidate`且快标定刷新后仍无方向一致性——记录为该目标未达标并按配置停止或转人工确认，严禁静默跳过或无限循环。
4. **并发与锁保护**：`DeviceLock.default("bench")`未获或发现其他台架进程占用——立即退出；跨会话排队强制`--post-acquire-delay-s 210`。

### 主要风险与应对
- **风险1（`C5b`在采集层整改后仍因照明非理想失败）**：提前预案为正式替代判据评审（`R_w`+直接掩膜扫描交叉校验），显式记录替代关系而不偷偷改阈值。
- **风险2（会话间2×光强漂移导致固定曝光过曝或欠曝）**：在硬件ROI闭环中仅针对`+1`级工作区设置开跑前自动曝光定档，并引入单帧安全护栏与在线全局能量缩放因子`α`追踪。
- **风险3（硬件ROI裁剪导致零级状态不可见）**：每30–60s或在保持期插入1帧低曝光全幅/零级子窗健康检查，监控零级漂移与激光功率稳定性。

### 结果记录位置
- 本计划文件仅存冻结设计与执行清单，**不写回实验结论**。
- 原始数据与逐帧记录按阶段落盘至`data/debug/dynamic_closed_loop_20261223/stage{0..4}_<UTC>/`（含`config.json`、`optical_path_record.json`、`device_release.json`、`records.jsonl`、相位与帧数组）。
- 各阶段正式实测结论独立撰写至`report/shape_trials/dynamic_closed_loop_stage{1..4}_<YYYYMMDD>/README.md`，并按文档治理流程登记`scripts/_common/provenance.py::REPORTS`及同步索引。

## F-20261223-01 3. Stage 3 吞吐与零串扰门

- **日期**：2026-12-23　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue000_dynamic_closed_loop_shaping_plan_20261223.md](../../../beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-09

- 硬件ROI + 异步写盘 + 选定`(settle_s, discard_frames, frames)`下，单轮闭环壁钟耗时中位数`≤1.0s`（冲刺目标`≤0.5s`）。
- 相对慢速无串扰参考基线，目标`target_pearson_roi`降幅`≤0.02`、`core_cv_bgsub`升幅`≤0.02`、帧间串扰相对L2误差`≤2%`。
- 连续100轮压测零丢帧、零超时、零`-10002`、零饱和。

## F-20261221-05 5. 失败处理

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[shoulder_flat_capture_spec_20261221.md](../../../beam-shaping/logs/plans/shoulder_flat_capture_spec_20261221.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-01

| 现象 | 判定 | 处理 |
|---|---|---|
| 某档组内 r20_40 std > 2 pp | 条件不稳（面板/光源/气流漂移） | 整批作废重采；同时记录漂移时间尺度 |
| 组内 std 在 1–2 pp | 条件勉强可用 | 补采该档到 10 帧，再算 std；仍 >1 pp 按上一条处理 |
| 各档 r120_300 相对差 > 50% | 外环条件漂移 | 整批作废重采，查刀口是否未完全退出 |
| 峰值饱和或净峰跨度 < 3× | 曝光档位选错 | 重选档位，重采 |
| G4 斜率置信区间横跨 0 且宽度 > 2 pp/3× | 功率不足 | 增加档位（≤5 档）或每档帧数（≤10 帧），不得用区间外推下结论 |

---

## F-20261221-04 4. b 项：两档窗口对照

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：26
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_d2_verdict_20261221.md](../../../beam-shaping/logs/plans/pupil_d2_verdict_20261221.md)
- **设备任务启动脚本**：`scripts/slm/persist_live_geometry.py`（正文推断）
- **关联排障条目**：待归纳

b1/b2 除 lo/hi 外的参数与 a 完全一致（`--steps 64 --exposure-ms 0.15 --frames 7 --repeats 2 --core-radius 40.0 --seed 2024`）。

| 项 | b1 | b2 |
|---|---|---|
| 窗口 lo | (640, 300) | (826, 488) |
| 窗口 hi | (1280, 900) | (1274, 936) |
| 窗口尺寸（半窗） | 640 × 600 | 448 × 448 |
| 退出码 | 0 | 0 |
| 写入路径 | `b1_640x600/illumination_pupil_20261221_110425.json` | `b2_448x448/illumination_pupil_20261221_112346.json` |
| `flat_peak` | 255（定档参考过曝） | 255（定档参考过曝） |
| x：r_half / r_edge / floor | 107.95 / 175 / 0.6167 | 29.72 / 217 / 0.5947 |
| y：r_half / r_edge / floor | 37.38 / 248.5 / 0.5576 | 36.87 / 217 / 0.5875 |

### 4.1 两档差值（用户判据：<5% 判非主因，≥5% 判有贡献）

| 轴 | b1 r_half | b2 r_half | 比值 | 相对差 | 判定 |
|---|---|---|---|---|---|
| x | 107.95 | 29.72 | 0.275 | **72.5%** | ≥5%，外围相位有贡献 |
| y | 37.38 | 36.87 | 0.986 | **1.38%** | <5%，外围相位非主因 |

**两轴方向相反**，不能合成单一结论：x 方向对窗口（即外围相位覆盖范围）高度敏感，y 方向几乎不敏感。

### 4.2 b1 vs a（同轴对照）

x `r_half` 107.95 → 131.56（1.219）；y 37.38 → 108.64（2.906）。窗口收缩后 y 半腰大幅变大、x 只有小幅变化，与 4.1 的方向性一致。

### 4.3 b 项解释的限定条件（必须写在结论旁）

- b1 的 y 剖面左端（309→384）已低于 1（≈0.97），窗口底边可能截到真实光瞳外沿，b1 的 y 半腰解释须限定。
- b2 窗口（半窗 448）比 262 候选半径宽，但 b1/b2 的 `centre_px` 随窗口变化（x 1105→1057、y 632.5→719），说明两档并没有锁定同一物理中心，两档差里混有中心漂移的成分。因此 4.1 的数值是「窗口变化引起的半腰变化」，不是纯净的外围相位响应。

## F-20261221-03 3. a 项：64 步平台 / 复测半腰

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：20
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_d2_verdict_20261221.md](../../../beam-shaping/logs/plans/pupil_d2_verdict_20261221.md)
- **设备任务启动脚本**：`scripts/slm/persist_live_geometry.py`（正文推断）
- **关联排障条目**：待归纳

参数（真实 argv）：`--steps 64 --exposure-ms 0.15 --frames 7 --repeats 2 --core-radius 40.0 --seed 2024`；退出码 0；写入 `a_steps64/illumination_pupil_20261221_103623.json`（派生 `.derived.json` 同目录）。

| 轴 | plateau | floor | r_half_inward_px | r_edge_px | centre_px | edge_px |
|---|---|---|---|---|---|---|
| x（12-16） | 1.0390 | 0.5311 | 193.29 | 240.0 | 1200.0 | 1440.0 |
| x（本轮） | 1.0138 | 0.4037 | 131.56 | 465.0 | 1095.0 | 1560.0 |
| x 比值 | — | 0.760 | **0.681** | **1.9375** | — | — |
| y（12-16） | 1.0451 | 0.5784 | 109.17 | 225.0 | 825.0 | 1050.0 |
| y（本轮） | 1.0867 | 0.4928 | 108.64 | 262.5 | 787.5 | 1050.0 |
| y 比值 | — | 0.852 | **0.995** | **1.1644** | — | — |

几何四键（本轮）：`centre_x=1095.0`、`radius_x=465`、`centre_y=787.5`、`radius_y=262`。与 12-16 的四键比值 0.9125 / 1.9375 / 0.9545 / 1.1644。

裁切检查：两轴扫描窗均未触到相机边界，无裁切。

判读约束（依既定裁定）：12-16 的 240 / 225 本质是 `edge_px − centre_px`，与 `radius_px`（下降段半宽）不是同一个量，两者的比值不能当作「光阑尺寸变化倍数」；本报告只并列两口径，不用它推出光阑放大结论。

## F-20261221-02 静态检查

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue270_differentiable_forward_20261221.md](../../../beam-shaping/logs/plans/issue270_differentiable_forward_20261221.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/differentiable_forward_20261221.py`（正文推断）
- **关联排障条目**：待归纳

.venv\Scripts\python.exe -m ruff check src\ml\phase_retrieval\diff_forward.py `
    scripts\phase_retrieval\differentiable_forward_20261221.py `
    tests\ao_shaping\ml\phase_retrieval\test_diff_forward_20261221.py
```

验证结果：pytest `6 passed`，退出码 `0`；ruff `All checks passed!`，退出码 `0`。产物 `results.json` 记录脚本与前向模块 SHA-256、采集清单与配置 SHA-256、逐帧残差图路径、完整损失曲线与逐帧相位 MAE。

## 6 结论

1. torch 可微前向在 float64 下与冻结 numpy 配方一致，最大相对误差 `5.805e-05 < 1e-4`，可用于梯度实验。
2. 判别实验给出明确否定结论：本前向模型不能解释这批实测帧；泽尼克探针残差等于地板残差，两个随机探针虽可拟合强度形状但恢复相位严重偏离真值。
3. 用 13 帧实测帧做标签的真实自监督微调能把训练损失降到 `4.2e-05` 量级，但相位 MAE 恶化到 `3.16/3.22 rad`，且样本量不足以证明泛化。下一步若继续，应先解决前向模型与实测帧的物理失配（光瞳门控、0 级、尺度标定等），再谈相位反演训练。

## F-20261221-01 2.1 复现锚点的选取与登记（运行前修订）

- **日期**：2026-12-21　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[jepa_budget_scaling_protocol_20261221.md](../../../beam-shaping/logs/daily/jepa_budget_scaling_protocol_20261221.md)
- **设备任务启动脚本**：`scripts/ml/jepa/budget_scaling_task_b.py`（正文推断）
- **关联排障条目**：T-beam-shaping-13

首次完整运行在 24 次档锚点校验处中止（`EXIT=1`），排查结论与修订如下，属**运行前**的锚点修订，未修改任何预算档、臂、指标或统计门槛：

- 冻结主报告运行（`data/debug/jepa/task_b_seed0_rerun`）在进程内训练 B3/B4，其权重与补充报告导出的冻结权重（`manifest_seed0.json`）不是同一份：B0/B1/B2 两处逐行完全一致，B3 最大差 0.0249、B4 最大差 0.0110（ΔStrehl，20 个场景）。
- 本实验按 §2 从 `manifest_seed0.json` 加载 B3/B4，因此与 `supplement_task_b_disturbances/clean` 同源同权重；该目录的 `rows.csv` 与补充报告归档 `raw/task_b/clean/<arm>/rows.csv` 逐字节相同（SHA-256 一致）。
- 锚点因此改为 `data/debug/jepa/supplement_task_b_disturbances/clean`。此修订只改变被比对的既有产物，不改动任何实验条件；24 次档必须与其逐行一致（`atol = 1e-9`，比较 `delta_strehl`、`final_objective`、`calls`）。

## F-20261220-08 6.0.3 ③ `slm_geometry_calib` 是否随 12-11 的 90° 旋转失效

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[pupil_remeasure_g2_fail_forensics_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-beam-shaping-14, T-beam-shaping-04, T-beam-shaping-11, T-beam-shaping-15

| 文件 | `center` | `Kx / Ky` | `rotation_deg` | `fwhm0` | `provenance.measured_at` |
|---|---|---|---|---|---|
| `data/slm_geometry_calib.npz`（当前默认） | (1104.84, 1224.42) | 7551.1 / 7576.7 | **+0.168** | 16.0 | `20261117_022701` |
| `data/slm_geometry_calib_20261111.npz` | (1102.32, 1235.16) | 7555.5 / 7629.0 | **−88.968** | 15.40 | `2026-11-11T10:23:24` |
| `data/slm_geometry_calib_20261023.npz` | — | — | — | — | 2026-10-23 |

- 现役文件 mtime **2026-11-17**，provenance 明确 `measured_at=20261117_022701`、来源 `persist_live_geometry.py`，`rotation_deg=+0.168°` 是**旋转后坐标系下的现场标定**；11-11 那份的 `−88.97°` 正是"旋转前"的旧框架。**结论（已定死）**：12-11 的 90° 物理旋转后，现役标定**已经重测并重写**（11-17），今日扫描轴与 CCD 行列的映射**不是失效标定**。
- 与今日 G2 同源的 `measure_illumination_pupil_20261202.py` 只用 `panel` 绝对坐标扫半平面，**不依赖 `Kx/Ky/rotation_deg`**（不把面板坐标映到 CCD 坐标），因此即使这份标定有偏也不会换轴。**结论（已定死）**：不是"扫错轴"，不是标定随旋转失效。
- **不能定死的部分**：现役标定的 `Kx/Ky` 是 11-17 的，12-11 之后的 12-12 `geom-rotation` A 步只说"x ratio=1.01、y ratio=1.02"（12-16 的几何也已通过），但今日并未重测 K；若担心旋转后 K 有 ±1–2% 缓变，需上机复测（属 d2）。

## F-20261220-07 6.0.2 ② 统一 `flat_centroid` 口径：差异真实，但**不是** G2 异常的成因

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：15
- **证据来源**：标题信号
- **来源报告**：[pupil_remeasure_g2_fail_forensics_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-beam-shaping-11, T-beam-shaping-04, T-beam-shaping-14, T-beam-shaping-15

口径统一为"全峰值 100 px 方窗 + 全图中位数为背景 + 负值截零"，同算法同窗口同时代相机参数：

| 帧 | 窗口法质心 (x, y) | 峰值坐标 | 饱和像素数 |
|---|---|---|---|
| 12-16 `panel_locate/flat.npy` | (1270.2, 1158.3) | (1270, 1159) | 1 |
| 12-20 G1 `exposure_0.05ms.npz` | (1307.6, 1146.0) | (1307, 1147) | 2 |

Δ = **(+37.4, −12.3) px**。**结论（已定死）**：统一口径后差异**没有消失**，此前 100+ px 的差确实主要来自跨版本字段定义（同一天 12-16 的 `illumination_pupil_*.json` 记 `(1271, 1159)`、`flat.npy` 全图质心 `(1296.2, 960.8)`，同一帧两个数差 198 px），但**统一后仍残留 (+37.4, −12.3)**，应记录为真实的平场落点小漂移。**边界**：该量级（37/12 px）远小于今日 G2 中心相对 12-16 的偏差（x +210、y −206 px），且 12-16 与今日 G2 是**同一标定文件、同参**，无法解释"12-16 正常、今日异常"的时间差。**这是排除项，不是成因**。

## F-20261220-06 1 中止记录

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：15
- **证据来源**：标题信号
- **来源报告**：[pupil_remeasure_g2_fail_forensics_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-11, T-beam-shaping-14, T-beam-shaping-15

| 项目 | 内容 |
|---|---|
| 中止文件 | `data/debug/merged_segments_capture/20261220_run1/device_release.json` |
| 中止阶段 | G2 光瞳重测确认门 |
| 判定 | 维持冻结口径，不采用当日实测值覆盖权威 |
| 权威几何 | `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`，SHA `96f19978…27941b`，中心 `(1200.0, 825.0)`，半径 `240.0 / 225.0` |
| 未写文件 | `pupil_remeasure.json`、回填后的 `preflight.json`、段 1/2/3 任何采集 |
| SLM | G1 开 13:24:09Z / 关 13:26:54Z；G2 开 13:37:07Z / 关 13:49:22Z，脚本自身正常关闭并保存配置 |
| 相机 | 第 0 段自检与 G2 均由脚本正常释放 |
| `bench.lock` | 复核已不存在（`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock` 不存在） |
| 激光 | 用户管理，中止期间已关闭并恢复挡光；脚本零处触碰激光 |

现场证据（G1 光路记录与探针、G2 重测 JSON、`device_smoke`、`device_selfcheck_section0/partial`、`dark_smoke_0p1ms*`）全部保留原样，未删除、未改写。

---

## F-20261220-05 G2 光瞳重测超差排查报告（2026-12-20 连续采集中止）

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[pupil_remeasure_g2_fail_forensics_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_g2_fail_forensics_20261220.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-beam-shaping-15, T-beam-shaping-04, T-beam-shaping-11, T-beam-shaping-14

**状态**：离线排查完成，未上机、未改动任何冻结判据与历史证据。
**触发**：`merged_segments_capture` 第 0 段设备自检 PASS、G1 光路探针 PASS 之后，G2 当日光瞳重测四键全部超出 `≤2 px` 确认容差（偏差 200–270 px）。裁定为 **A：维持冻结口径不降级，G2 判 FAIL，本轮连续采集中止**。

---

## 1 中止记录

| 项目 | 内容 |
|---|---|
| 中止文件 | `data/debug/merged_segments_capture/20261220_run1/device_release.json` |
| 中止阶段 | G2 光瞳重测确认门 |
| 判定 | 维持冻结口径，不采用当日实测值覆盖权威 |
| 权威几何 | `data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json`，SHA `96f19978…27941b`，中心 `(1200.0, 825.0)`，半径 `240.0 / 225.0` |
| 未写文件 | `pupil_remeasure.json`、回填后的 `preflight.json`、段 1/2/3 任何采集 |
| SLM | G1 开 13:24:09Z / 关 13:26:54Z；G2 开 13:37:07Z / 关 13:49:22Z，脚本自身正常关闭并保存配置 |
| 相机 | 第 0 段自检与 G2 均由脚本正常释放 |
| `bench.lock` | 复核已不存在（`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock` 不存在） |
| 激光 | 用户管理，中止期间已关闭并恢复挡光；脚本零处触碰激光 |

现场证据（G1 光路记录与探针、G2 重测 JSON、`device_smoke`、`device_selfcheck_section0/partial`、`dark_smoke_0p1ms*`）全部保留原样，未删除、未改写。

---

## 2 今日 G2 实测与偏差

文件 `data/debug/merged_segments_capture/20261220_run1/pupil_remeasure/illumination_pupil_20261220_214922.json`
SHA256 `bd83ddee5af234ed7e81f32844ee50fa372432171eb3270dd23671b719648c8f`
参数与窗口③完全一致：`exposure_ms=0.15`、`steps=32`、`frames=7`、`repeats=2`、`core_radius_px=40`、`seed=2024`、`radius_source=scan_fall_width`。

| 键 | 实测 | 权威 | 偏差 | 容差 | 结论 |
|---|---|---|---|---|---|

…（正文截断，完整证据见来源报告）

## F-20261220-04 5. 离线验证记录（2026-12-20）

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_remeasure_d2_bench_plan_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_d2_bench_plan_20261220.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-beam-shaping-02, T-beam-shaping-01

- 默认路径逐位一致：以 `git show HEAD:` 取旧版驱动与旧版 `beam_extent`，同一组桩、默认参数（`steps=32`、无窗口）对比 12 个字段 × 2 轴，**全部相等**（`data/debug/merged_segments_capture/20261220_run1/offline_prep/dry_run_default_parity.json`）。
- 守卫边界：`--steps 31`/`257` → 退出码 2；`--window-lo 1.5,0`、`--window-hi 1` → 退出码 2；单给 `--window-lo` → 退出码 2；窗口倒置或边长 < 256 px → 退出码 2；`--steps 64` + 合法窗口 → 退出码 0。
- 单元测试：`tests/ao_shaping/tools/slm/test_beam_extent_diagnostic_window_20261220.py`（新增，含窗口内/外掩膜范围断言、`resolve_steps` 边界、`validate_scan_windows` 重叠拒绝、CLI 参数守卫）+ `tests/ao_shaping/tools/slm/test_beam_extent_sweep.py`，共 43 passed。
- 相关既有测试：`tests/ao_shaping/gui/slm/test_exposure_probe.py` 39 passed；`test_cli_help_golden.py -k beam_extent` 2 passed（该工具的 `--help` 面未变）。

## F-20261220-03 4. 代码侧支撑（已离线合入待审）

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_remeasure_d2_bench_plan_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_d2_bench_plan_20261220.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-beam-shaping-02, T-beam-shaping-01

- `src/ao_shaping/tools/slm/panel/beam_extent.py`
  - `resolve_steps()`：`steps` 必须落在 `[32, 256]`，越界抛 `ValueError`。
  - `resolve_window()`：可选窗口 `(x0,y0)`/`(x1,y1)` 必须互不重叠、都在面板内、每边长 ≥ 256 px；无窗口时返回 `None`，行为与冻结全面板扫描**逐位一致**。
  - `validate_scan_windows()`：一组诊断窗口之间不得重叠，也不允许"全面板 + 任一窗口"混用。
  - `sweep_axis()` 新增可选 `window_lo`/`window_hi`，窗口外相位保持 0；结果新增 `sweep_window` 字段（默认 `None`）。
- `scripts/slm/measure_illumination_pupil_20261202.py`
  - `--steps` 走 `resolve_steps` 守卫；新增 `--window-lo X,Y` / `--window-hi X,Y`，必须成对给出，越界在参数解析阶段报错（退出码 2），不静默截断。
  - 仅在显式给窗口时，证据 JSON 追加 `window_lo`/`window_hi`/`measurement_role=diagnostic_only`/`axes.*.sweep_window`；**默认路径写入的键与旧版完全相同**。

## F-20261220-02 瞳孔重测 G2 失败后续：上机判别测量方案（2026-12-20 编制，未执行）

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：16
- **证据来源**：标题信号
- **来源报告**：[pupil_remeasure_d2_bench_plan_20261220.md](../../../beam-shaping/logs/plans/pupil_remeasure_d2_bench_plan_20261220.md)
- **设备任务启动脚本**：`scripts/slm/measure_illumination_pupil_20261202.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-02

## 0. 本文件的性质

- 本文件是**判别测量方案**，不是结论，也不是新的判据。
- 2026-12-20 当日的 G2 实测仍判 **FAIL**；本方案只回答"FAIL 的来源是哪一类"，不改变该判定。
- 本方案所列任何测量值，只能作为**判别证据**；**不得**写入权威几何（`bench_geometry.json` / `data/slm_geometry_calib.npz`）、**不得**作为 segment 1 的数据、**不得**覆盖预注册参数或冻结门禁。
- 判定权仍在冻结判据与原预注册文件；本方案输出的数字一律标注 `measurement_role=diagnostic_only`。
- **本方案不构成设备授权**：任何一次上机都需要用户对"具体时段 + 具体测量项"逐次放行，详见 2.7 节。
- 截至本文件提交时，本节所有测量**均未执行**：2026-12-20 未开 SLM、未开相机、激光保持关闭/封锁状态。

## 1. 已知事实（来自离线取证，非本方案结论）

| 项 | 事实 | 来源 |
| --- | --- | --- |
| G2 实测 | 12-20 重测半径/中心与 12-16 权威几何不符，判 FAIL | `data/debug/merged_segments_capture/20261220_run1/pupil_remeasure/illumination_pupil_20261220_214922.json` |
| 复算 | 12-20/12-16/12-14 同规则复算与存档逐位一致（468/225/187）；12-02 存档 90 为过期值，同规则复算 262 | `.../recompute/` |
| 平场质心 | 统一 100 px 窗口下 12-16 与 12-20 平场质心差 (+37.4, −12.3) px，量级不足以解释 G2 的 200+ px 中心偏移 | `.../g1/`、`data/capture/pupil_geom_rotation_20261216/panel_locate/flat.npy` |
| 几何标定文件 | 当前 `data/slm_geometry_calib.npz` 为 11-17 旋转后版本（`rotation_deg=+0.168°`），本次扫描不读 `K/rot`，"扫错轴"已排除 | `data/slm_geometry_calib.npz` |
| 与 argmin 无关的宽度 | 归一化半深度宽度 2.32×/2.68×，erf 尺度 `w` 1.60×/1.52×，起始位置提前（x 960→900，y 600→375） | 取证报告正文 |
| 采样率 | 12-20 G2 沿 x 步长 60 px，而下降沿仅约 100 px，即下降沿内只有 1 个采样点 | `illumination_pupil_20261220_214922.json` |

已定死（不再讨论）：冻结几何门禁保持原样、不降级判据、G2 维持 FAIL、批次采集在判别完成前全部暂停。

## 2. 四项判别测量

前置条件（全部四项共同）：


…（正文截断，完整证据见来源报告）

## F-20261220-01 3.2 但在 Fourier 远场几何上模型失效

- **日期**：2026-12-20　**状态**：未标注　**证据密度**：20
- **证据来源**：标题信号
- **来源报告**：[issue270_frozen_envelope_20261220.md](../../../beam-shaping/logs/plans/issue270_frozen_envelope_20261220.md)
- **设备任务启动脚本**：`scripts/phase_retrieval/frozen_probe_phases.py`（正文推断）
- **关联排障条目**：待归纳

模型自己所假定的前向算子下，三个冻结探针两种源共 6 组，模型 **0/6** 优于零相位零假设：

| 源 | 探针 | 模型 MAE (rad) | 零假设 MAE (rad) |
|---|---|---|---|
| uniform | `zern` | 0.512392 | 0.419343 |
| uniform | `rand_lp` | 0.501565 | 0.414826 |
| uniform | `rand_hp` | 0.424481 | 0.308455 |
| gaussian | `zern` | 0.512068 | 0.419343 |
| gaussian | `rand_lp` | 0.501546 | 0.414826 |
| gaussian | `rand_hp` | 0.424637 | 0.308455 |

## F-20261219-08 4. 中止位置与错误性质

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pupil_knife_v4_replan_abort_diagnosis_20261219.md](../../../beam-shaping/logs/plans/pupil_knife_v4_replan_abort_diagnosis_20261219.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-03

- 错误信息中的「内存#30」指的是 SLM 内存槽写入失败；码 `-10032` 被 Santec 归类为 USB 通讯类错误。它发生在 x 轴 192 点之后、y 轴开始之前，即两轴切换的那一刻。
- 硬件释放记录显示 SLM 与相机均已关闭、锁已释放，说明异常沿调用栈抛出后由 `finally` 完成清理，**没有残留设备占用，也没有产生误读成光路故障的判断**。
- 该错误在 x 轴连续 192 次写入成功后出现，属偶发的通讯链路失败，不是相位数据本身被拒（前 192 点的相位写入均成功并落盘为帧）。

## F-20261219-07 2. 中止事实

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[pupil_knife_v4_replan_abort_diagnosis_20261219.md](../../../beam-shaping/logs/plans/pupil_knife_v4_replan_abort_diagnosis_20261219.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-03

`manifest.json` 的 `error` 字段记录：

```
SantecError: 写入相位数据到内存#30失败 (错误码: -10032, USB其他错误)
```

`manifest.json` 的 `finished` 字段为 `null`，即清单未走到正常收尾分支。

这与 11-18 之前的首点中止不同：首点中止时只有 index 0000–0002 三组帧；本次 x 轴前 192 个点全部完整落盘。

## F-20261219-06 刀口 v4 复测（低曝光重规划）设备运行中止诊断

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[pupil_knife_v4_replan_abort_diagnosis_20261219.md](../../../beam-shaping/logs/plans/pupil_knife_v4_replan_abort_diagnosis_20261219.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-03, T-beam-shaping-04

**状态**：诊断记录（2026-12-19）。本次为**失败尝试的归档诊断**，不产出刀口拟合结果，不构成任何正式结论。

## 1. 运行标识

- 运行目录：`data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z/`
- 启动：2026-12-18 19:00:16（+0800）
- 硬件释放（`device_release.json`）：2026-12-18 22:51:29（+0800）
- 设备锁获取：2026-12-18 19:00:27（单次 `Santec.open`，`bench.lock` 已释放）
- 曝光：0.025 ms（预注册冻结值 0.031 ms；本实验只替换扫描曝光，`gate_text_unchanged` 声明 G1′/G2–G5/G6′ 与 §3.1 中止条件均为冻结原文）
- 预检依据：`P1_probe_v7/probe_exposure_plan.json`，`p1_probe_sha256 = 1d70467dfe9732d3a6a6fe6ff060ac6d6dc0f77052b577eb44cd2158bfd47b74`

## 2. 中止事实

`manifest.json` 的 `error` 字段记录：

```
SantecError: 写入相位数据到内存#30失败 (错误码: -10032, USB其他错误)
```

`manifest.json` 的 `finished` 字段为 `null`，即清单未走到正常收尾分支。

这与 11-18 之前的首点中止不同：首点中止时只有 index 0000–0002 三组帧；本次 x 轴前 192 个点全部完整落盘。

## 3. 已完成与未完成的范围

| 轴 | 计划点数 | 实际点数 | 覆盖 | 缺口 |
| --- | --- | --- | --- | --- |
| x 轴（`sweep_x`，288.0 → 2224.0，步长 8.0） | 243 | 192（index 0–191，连续无缺） | 288.0 → 1816.0，占全轴 78.9% | 后 51 点（1816.0 之后至 2224.0） |
| y 轴（`sweep_y`，−49.5 → 1886.5，步长 8.0） | 243 | 0 | 0% | 全部 243 点 |

- x 轴 192 个 index 逐点校验连续，无缺失、无重复；末几点（index 185/190/191）均可正常读取为 `(1944, 2592)` `uint16`。
- y 轴与 x 轴后半段完全缺失，因此**无法执行任何需要完整边沿剖面的判定**（G1′/G6′ 均依赖两轴剖面及中心可辨识性）。

## 4. 中止位置与错误性质

- 错误信息中的「内存#30」指的是 SLM 内存槽写入失败；码 `-10032` 被 Santec 归类为 USB 通讯类错误。它发生在 x 轴 192 点之后、y 轴开始之前，即两轴切换的那一刻。
- 硬件释放记录显示 SLM 与相机均已关闭、锁已释放，说明异常沿调用栈抛出后由 `finally` 完成清理，**没有残留设备占用，也没有产生误读成光路故障的判断**。

…（正文截断，完整证据见来源报告）

## F-20261219-05 优化设计（输出与冻结逐位等价）

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：1
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_knife_v4_capture_optimization_20261219.md](../../../beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md)
- **设备任务启动脚本**：`scripts/slm/pupil_knife_v4_capture_optimized_20261219.py`（正文推断）
- **关联排障条目**：待归纳

`scripts/slm/pupil_knife_v4_capture_optimized_20261219.py::capture_axis_sweep_v4_optimized`：

- 每点**一次**相位传输 + **一次** `DWELL_S`；
- 64 帧逐帧 `get_numpy_image(n_sample=1, skip_first=False)`，自行累加 `sum`、
  `sumsq`，并对每帧做 `≥FULL_SCALE-0.5` 计数，`!=0` 立即 `RuntimeError`（与冻结
  同文案、同时机）；
- 均值帧 / 方差 / `_frame_stats` / `_window_energy` / 剖面 / uint16 scale16 保存
  格式全部沿用冻结实现；
- 相位按 `(axis_i, edge)` 缓存，避免重算 `build_halfplane_ramp`；
- 输出 dict 字段与冻结一致（`xs`/`profiles`/`stats`/`mean_total`），另附 `timing`。

## F-20261219-04 关键坑：`n_sample=64` 突发不可用

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pupil_knife_v4_capture_optimization_20261219.md](../../../beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md)
- **设备任务启动脚本**：`scripts/slm/pupil_knife_v4_capture_optimized_20261219.py`（正文推断）
- **关联排障条目**：待归纳

驱动器 `get_numpy_image(n_sample=64)` 只累加 `float64 total` 并返回均值
`AveragedFrame`，**丢弃全部逐帧数据**。若直接用它，冻结循环的「任一单帧
`≥FULL_SCALE` 立即硬停」保证会丢失，只对均值判饱和 —— 这是判据层面的差异，不是
纯提速。故优化版**不用硬件突发**，改为逐帧读取并按帧保留硬饱和检查。

## F-20261219-03 10.4 §7.4：机上仍失败后的处置

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md](../../../beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-03, T-beam-shaping-04

- 单会话只能消除“旧 X 早期异常”与“跨会话泄漏归一尺度台阶”两条根因；第三条 `R–s` 简并是 `V5 |corr(R,s)|≤0.95` 的估计量固有性质。
- 合成网格显示：即使完全没有会话拼接缺陷，只要真实 `s≳95` 且 `R≈226–262`，`V5` 仍会以 `corr_Rs≈-0.95~-0.982` 失败；若真实 `s=116`（v4 干净 Y 三窗诊断拟合 `s=116.23`，仅诊断），`R=226` 场景设计门全过而 `V5` 失败。真实 `R,s` 未知，故 v5 机上 `V5` 失败风险不可忽略，且不能靠名义 S0 排除。
- 单次 v5 成本：优化采集实现下 `486` 点约 `63–72 min`（等价性实测 `7.82 s/点` 至 v4 gap 实测 `8.93 s/点` 外推），加预检、光路探测、参考帧与释放；一次冻结运行成本可控。但同一设计重复运行若仍失败，不产生新的可判信息增量，且不允许以“跑到过”为目标。
- 结案停下：若失败仅重现 `V5` 简并，按冻结规则该数据不能用于 #269 或训练，重复同设计无依据；停止可避免无界上机迭代。
- 另立 v6：只有在提出并离线验证了**不同测量设计**（不放宽既有 `V5` 阈值、不改 v3/v4 冻结文件）时才有意义；否则会退化为反复上机换通过，违背冻结与不重跑协议。
- 建议：默认“机上仍失败即按冻结协议结案停止”；仅当失败暴露了可检验的新根因且用户另行批准新预注册时才启动 v6。该建议待用户裁定，不改变 §7.4 的开放状态。

## F-20261219-02 3.1 中止条件（任一触发即停止，不补采、不改阈值）

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md](../../../beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-01, T-beam-shaping-03

- S0 合成重放未全过；
- 光路记录缺失或 `probe_status!=ok`，预注册未冻结，设备锁冲突；
- 一级峰位移低于 `150` camera px、曝光读回越界、任一帧饱和；
- X 前 40 点稳定性检查超过 §3 第 3 项的拟冻结阈值；
- USB `-10002`／`-10032` 或设备枚举异常；
- 任何试图以诊断口径替换冻结判据的操作。

## F-20261219-01 1. 设计输入：v4 失败的三条根因

- **日期**：2026-12-19　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md](../../../beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v5_prereg_20261219.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-03, T-beam-shaping-04

| 根因（仅诊断） | v4 证据 | v5 对应设计变更 |
|---|---|---|
| 旧会话 X 轴早期点异常，主导宽度虚高 | 旧 X 未扣泄漏 `W_25_75`：全段 `502.55/520.78/532.66` px，去掉索引 0–39 后 `220.00/230.39/234.15` px；新 Y 全段 `219.35/228.81/230.64` px | 两轴在同一个 SLM 开启会话内采完，不跨会话拼接；在 X 前 40 点后设只读稳定性检查，超限即整轮中止，不做后验裁剪 |
| 跨会话零级泄漏归一尺度不同，放大 X=191→192 台阶 | 已扣泄漏台阶 h32/h96/h160 为 `-20464.4/-209790.8/-527627.1`，未扣泄漏台阶仅 `-320.9/-1835.7/-3708.3` | 同一会话、同一平场参考帧与同一零级泄漏归一尺度；合并脚本不再需要跨会话口径配平 |
| 联合拟合 `R`–`s` 强简并，`V5` 的 `|corr(R,s)|≤0.95` 未必可达 | 合并 base 拟合 `corr_Rs=-0.9889`；用新会话干净 Y 三窗离线复算（仅诊断，非门判定）base `R=225.89`、`s=116.23`、`corr_Rs=-0.9752`、`se_cx=0.474`、`rms_frac=0.0095`，gain2 仍 `corr_Rs≈-1` | 设备放行前增加合成可达性门 S0：同一判据实现必须在干净合成剖面上同时通过设计门与 `V1–V8`；不过则不上机，回来请用户裁定 |

## F-20261218-11 5.2 中止点与原因

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-02

平场、两轴一阶参考相位均已落盘，随后进入 X 轴扫描。**X 轴采到第 192 点（index 0–191，
共 192 点，`sweep_x` 与 `sweep_x_h32/h96/h160`、`var_x` 均同步）后**，在写入第 192 点相位时中止
（退出码 2，`manifest.json` 的 `finished` 为空）。运行日志给出的中止原因（逐字引用）：

```
ERROR | ke_v4_device_ready_experiment:run_device:1122 - v4 设备采集失败：写入相位数据到内存#30失败 (错误码: -10032, USB其他错误)
```

即：**不是饱和中止**，而是 SLM 驱动板在写入内部内存槽 #30 相位时返回 `-10032（USB其他错误）`。
设备已按 finally 路径干净释放（`device_release.json`：`slm_closed`/`camera_closed`/`lock_released` 全 true）。

## F-20261218-10 2. 中止点

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261218_runlog.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-02

平场与两轴一阶参考相位均已采到并落盘，随后在**进入任何扫描点之前**硬中止（退出码 1，`manifest.json` 的 `finished` 为空，`frames/` 目录为空）。

运行日志给出的中止原因（逐字引用）：

```
ERROR | __main__:run_device:1122 - v4 设备采集失败：锁曝光扫描帧饱和：saturated_px=4 > 0，禁止 retake/降曝光续采
```

即：曝光被冻结在 `0.031 ms`（`config.json`：`exposure_locked=true`、`retake_policy=forbidden_single_read_hard_stop_on_saturation`），进入扫描后某一帧出现 4 个饱和像素即硬停。按冻结规则**不**调整曝光、**不**补采、**不**改阈值。

可核对的读数（`manifest.json`）：

- 平场 `flat_start`：峰值 3221、饱和 0、背景扣除后总能量 833493（中值背景 15）。
- 一阶参考 X：一阶峰 (1510.57, 1167.52)，相对零级位移 237.69 px（≥150 px，`shift_ok=true`）。
- 一阶参考 Y：一阶峰 (1265.29, 1394.26)，相对零级位移 234.38 px（`shift_ok=true`）。
- `manifest.json` 的 `error` 逐字为上述 `RuntimeError`；`finished` 为空，说明进程未走完清单收尾。

平场峰值 3221 距满量程 4095 尚有 21% 余量；刀口半平面覆盖光瞳后，未遮挡侧的能量相对平场被集中，扫描帧峰值可以越过满量程——这正是该 retake 策略要在第一帧就拦下的情形。

## F-20261218-09 5. 无人值守的已知未就绪项（脚本会照此拒绝）

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[merged_segments_capture_unattended_runbook_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_unattended_runbook_20261218.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-19

- 光瞳门控段缺当日 `optical_path_record.json`（G1）与参考质心漂移实测（G4）：段脚本预演门禁汇总 `all_passed=False`，退出码 2。
- 段 2 四块冻结相位盘当前在工作树内不存在（预演校验 `zero_order_plates_ok=False`），真实采集前需先确认路径或补齐文件。
- 自检证据为模板（`template=true`）：`--live` 直接拒绝。

## F-20261218-08 2. 无人值守时若误发 `--live`，会按顺序触发哪些守卫

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：10
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[merged_segments_capture_unattended_runbook_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_unattended_runbook_20261218.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-19

编排脚本在 `run_live()` 里依次执行，任一处失败即写释放记录并退出（退出码 1），后续段不再执行：

| 序 | 触发点 | 条件 | 写入文件 | 设备状态 |
|---|---|---|---|---|
| 1 | 自检证据缺失 | 未给 `--preflight-json` 或文件不存在/坏 JSON/缺 `segments` | `<本轮>/device_release.json`（`aborted` 写明原因） | 未取锁，未开设备 |
| 2 | 自检证据是模板 | 文件内 `template=true` | 同上 | 未取锁 |
| 3 | 光瞳几何来源/哈希不符 | `pupil_geometry_source` 不是窗口③ 权威文件，或 `sha256` 与当前文件不一致 | 同上 | 未取锁 |
| 4 | 设备锁不可用 | `bench.lock` 在 `--wait-until-idle`（默认 900 s）内没拿到 | 同上（含持锁者信息） | 未开设备 |
| 5 | 段内守卫失败 | 相机 SN/IP 不符、SLM 打开返回 −10002、饱和像素 ≠ 0、暗场不足、曝光与冻结值或平场定档不符、面板门禁未过、光瞳四键缺失或偏差 > 2 px | `<本轮>/device_release.json` 与失败段目录下 `guards.json` | 已释放锁 |
| 6 | 人工门超时 | `--operator-timeout-s`（默认 600 s）内无回车确认 | `device_release.json`；**不写** `gate_log.json` 该段条目 | 已释放锁 |
| 7 | 段间间隔过短 | 相邻两次 SLM 打开间隔 < 200 s | `device_release.json`（含 `wait_rows`） | 已释放锁 |
| 8 | 段子进程非零退出或超时 | 段脚本自身退出码 ≠ 0，或超 `--segment-timeout-s`（默认 21600 s） | 该段 `capture.log`、`device_release.json` | 已释放锁 |

成功或不成功，`device_release.json` 都会包含 `lock_path`、`lock_released`、`aborted`、`wait_rows`、`released_utc`，这是判定设备是否已释放的唯一依据。

## F-20261218-07 3.2 本次丢失的根因

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[merged_segments_capture_plate_restore_record_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_restore_record_20261218.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-beam-shaping-08

1. **忽略规则**：`.gitignore` 第 245 行 `data*`（由 `3d5918e1` 加入）使 `data/debug` 下产物默认不入库；第 26 行 `data/*`、第 38 行 `data/debug/*` 亦为忽略规则。
2. **取消跟踪**：`85eb8a3e`（2026-12-15）从跟踪中移除 73 个 v4 原始 npy，其中 `network_plates_v4` 下 15 个，含两块冻结 `net_tto_gray993.npy`。取消跟踪后只剩本地副本，清理或 worktree 切换即丢。
3. **输出路径只落在被忽略区**：`transfer` 盘从未入库（`git log --all` 零命中），生成命令 `report/shape_trials/target_phase_tool_20261211/commands.md:12` 的 `--out-dir` 指向 `data/debug`，脚本不写任何入库路径。

三者叠加的后果是：产物是否存活取决于本地磁盘，而不是取决于仓库；一旦目录被清理，冻结证据只能靠「可重建」兜底。

## F-20261218-06 2. 补回后的预演核对

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[merged_segments_capture_plate_restore_record_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_restore_record_20261218.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_predict_20261211.py`（正文推断）
- **关联排障条目**：T-beam-shaping-08

补回后重跑合并编排预演（输出根目录置于系统临时目录，不写 `data/`）：

```powershell
.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --dry-run --out-root <临时目录>
```

- 退出码 `0`；`plan.json` 的 `mode` 为 `dry-run`。
- `zero_order_plates_ok` 由补回前的 `false` 变为 `true`。
- `zero_order_plates` 逐盘 `exists=true`、`ok=true`，`actual_sha256` 与 `expected_sha256` 四盘全等。

## F-20261218-05 3.1 复现能力与丢失的关系

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[merged_segments_capture_plate_reproduction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_reproduction_20261218.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-13, T-beam-shaping-02

- `net_tto` 盘虽被取消跟踪，但 blob 仍在 `841ea654`，**可随时用 `git show` 逐字节恢复**（恢复产物 4608128 B，与冻结一致）。
- `transfer` 盘虽从未入库，但其相位输入 `data/debug/target_phase_offzero_20261211/phases/{shape}_transfer_phase_rad.npy` 仍在磁盘，**可用冻结 `gray993()` 直接重算**（无需 GPU、无需重跑优化）。
- 若相位输入也丢失，则 `transfer` 盘只能靠重跑生成脚本（需 CUDA + 离线观测输入 `live/plan/{shape}_transfer_frame.npy` 与 `live/flat/exposure_flat.npy`，当前均在）重建，但会产出与 v4 相位记录不同的中间文件，且依赖生成脚本输出目录约定不变。

## F-20261218-04 3. 三块目录为何在 worktree 切换/清理中丢失

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[merged_segments_capture_plate_reproduction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_reproduction_20261218.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-02, T-beam-shaping-13

四块盘位于三块目录：

| 目录 | 内容 | 当前状态（2026-12-18） |
|---|---|---|
| `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/` | `net_tto_gray993.npy` 等 | 目录存在，仅剩受版本控制的 `manifest.json`；npy 缺失 |
| `…/network_plates_v4/cross/` | `net_tto_gray993.npy` 等 | 同上 |
| `data/debug/target_phase_tool_20261211/phases/` | `star/cross_transfer_gray993.npy` 等 | 整目录不存在 |

成因（三层证据，均与 git 历史一致）：

1. **`data*` 已被忽略**：`.gitignore` 第 245 行 `data*` 由提交 `3d5918e1`（2026-12-11 04:08:03 +0800）加入；第 26 行 `data/*`、第 38 行 `data/debug/*` 亦为忽略规则。故 `data/debug` 下产物默认**不入库**，换 worktree / 清理时不会被带出，旧树删除即丢。
2. **`net_tto` 盘曾被跟踪、后被显式取消跟踪**：提交 `85eb8a3e`（2026-12-15 10:02:57 +0800「取消跟踪 v4 原始 npy 帧（73 个，仅本地保留，不改写历史）」）删除 73 个 npy，其中 `network_plates_v4` 下 15 个（含 `star/net_tto_gray993.npy`、`cross/net_tto_gray993.npy`）。取消跟踪后仅剩本地副本；本地清理 / worktree 切换即丢。当前目录里只剩 `manifest.json`、`nuisance_fit.json`、`probe_plate/manifest.json`（均受版本控制，故在 2026-12-18 08:56 检出时被恢复），npy 未恢复。
3. **`transfer` 盘从未被跟踪**：`git log --all -- data/debug/target_phase_tool_20261211/phases/{star,cross}_transfer_gray993.npy` 零命中。生成命令在 `report/shape_trials/target_phase_tool_20261211/commands.md:12`：

   ```powershell
```

## F-20261218-03 段 2 四块冻结相位盘：离线复现与丢失成因（只读结论）

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[merged_segments_capture_plate_reproduction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_reproduction_20261218.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-02, T-beam-shaping-13

> **状态**：只读诊断，未写 `data/`，未改任何已登记文件，未打开设备，未取锁，未发起 `--live`。
> **依据**：2026-12-18 用户三点裁定 ①——相位盘按 A2-1 走：定位生成脚本、离线重算、核对能否逐位复现四个冻结哈希。
> **前置**：事实基准见 [merged_segments_capture_diag_AB_20261218.md](merged_segments_capture_diag_AB_20261218.md)。
> **冻结出处**：预注册冻结表 `zero_order_suppression_same_exposure_pair_20261215.md` §1.3（仅冻结 `gray993` 盘，不冻结中间相位字节）。

## 1. 结论（一句话）

**四个冻结 `gray993` 哈希全部可以离线逐位复现**：两条 `net_tto` 盘从提交 `841ea654` 的 git blob 逐字节恢复即得，两条 `transfer` 盘用冻结的 `gray993()` 量化公式作用于现存相位输入即得——均与预注册 §1.3 的 SHA-256 完全一致。**无需重新预注册、无需重新上机生成这四块盘。**

## 2. 复现证据

| 盘 | 复现方法 | 复现产物 SHA-256 | 冻结 SHA-256（§1.3） | 一致 |
|---|---|---|---|---|
| `star_net_tto` | `git show 841ea654:…/star/net_tto_gray993.npy` | `5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb` | 同左 | ✅ |
| `cross_net_tto` | `git show 841ea654:…/cross/net_tto_gray993.npy` | `80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799` | 同左 | ✅ |
| `star_transfer` | `gray993(data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy)` | `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085` | 同左 | ✅ |
| `cross_transfer` | `gray993(data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy)` | `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526` | 同左 | ✅ |


…（正文截断，完整证据见来源报告）

## F-20261218-02 5. 校验命令与退出码

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[merged_segments_capture_plate_registration_correction_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_plate_registration_correction_20261218.md)
- **设备任务启动脚本**：`scripts/slm/merged_segments_capture_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-12, T-beam-shaping-17

| 步骤 | 命令 | 退出码 |
|---|---|---|
| 语法 | `.\.venv\Scripts\python.exe -m py_compile scripts/slm/merged_segments_capture_20261217.py` | 0 |
| 静态检查 | `.\\.venv\\Scripts\\python.exe -m ruff check scripts/slm/merged_segments_capture_20261217.py tests/test_merged_segments_offline_selfcheck_20261218.py tests/test_merged_segments_capture_20261217.py` | 0（All checks passed!） |
| 定向测试 | `.\\.venv\\Scripts\\python.exe -m pytest tests/test_merged_segments_capture_20261217.py tests/test_merged_segments_offline_selfcheck_20261218.py tests/test_pupil_gate_g1_date_20261218.py -q` | 0（53 passed in 4.91s） |
| 离线自检 | `.\\.venv\\Scripts\\python.exe scripts\\slm\\merged_segments_capture_20261217.py --onsite-check` | 0（`zero_order_plates` 等五项 `ok: true`，`preflight_evidence` 为 `null`，未给 `--preflight-json`） |

实际执行时间 2026-12-18；`--onsite-check` 的四盘明细：

```
star_net_tto=disk(5d05f17af00f)；cross_net_tto=disk(80de947485d7)
star_transfer=disk(2e31e7ac53a3)；cross_transfer=disk(25ffe48b63e4)
```

## F-20261218-01 0. 开窗前离线自检（不打开设备、不取锁）

- **日期**：2026-12-18　**状态**：未标注　**证据密度**：17
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[merged_segments_capture_onsite_checklist_20261218.md](../../../beam-shaping/logs/plans/merged_segments_capture_onsite_checklist_20261218.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-02

在仓库根目录执行：

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --onsite-check
```

逐项打印离线检查结果，全 PASS 时退出码 0，任一 FAIL 退出码 1。当前预期结果（2026-12-18 实测）：

| 检查项 | 判定条件 | 当前结果 |
|---|---|---|
| `zero_order_plates` | 四块冻结相位盘存在且 SHA-256 与预注册 §1.3 一致 | PASS（四盘已补回，SHA 逐位一致） |
| `geometry_source_sha256` | 窗口③ 权威几何文件哈希 = `96f1997817cb…27941b` | PASS |
| `geometry_structure` | 中心与两轴半径四键齐全且为正 | PASS，中心 `(1200.0, 825.0)`、Rx `240.0`、Ry `225.0` |
| `preflight_evidence` | 自检证据不是模板且无占位符 | 未给 `--preflight-json` 时为 SKIP（不算失败） |
| `excluded_list` | 段 1 登记 excluded 且有原因；`annular` 登记排除且有原因；执行形状 `star`/`cross` | PASS |
| `segment_spacing` | SLM 打开间隔下限 ≥ 200 s、等待上限 ≥ 60 s、段后延迟 ≥ 0、段超时 > 0 | PASS |

失败即停：任一项 FAIL 时不进入真实窗口，先修到全 PASS。

可选：把结果留档

```bash
.\.venv\Scripts\python.exe scripts\slm\merged_segments_capture_20261217.py --onsite-check --onsite-check-out data\debug\merged_segments_capture\onsite_check.json
```

## F-20261217-10 7. 失败即停条款

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pupil_knife_v4_offline_protocol_prereg_20261217.md](../../../beam-shaping/logs/plans/pupil_knife_v4_offline_protocol_prereg_20261217.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01

出现以下任一情形立即停止、不补采、不降要求、不改判据：

1. 平场或任一扫描帧饱和像素 `>0`；
2. 任一拟合 `degenerate=true`（参数贴边界或不收敛）；
3. 任一设计门（G1′、G2、G3、G4、G5、G6′）失败；
4. 逐帧/逐点哈希校验不全一致；
5. 设备或光源被他人改动，或用户撤回设备放行；
6. 单轮采集超出发放时长的两倍仍无法完成。

停止后按「失败即记录」处理：判 `DESIGN_GATE_FAILED_V4`，退出码非零，`criteria_judged=false`，产物全部落 `data/debug/`，不重采同协议。

## F-20261217-09 4. 分析与验证路径

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_centre_knife_recheck_prereg_v4_20261217.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-20, T-beam-shaping-04

1. `--design-check`：用 B2 的合成前向（与 v3 衍射前向逐点一致）在起点外留 `500 px`、三半宽、实测噪声与经验平台起伏下检查 G1′–G6′ 的**设计可达性**；结果写 `data/debug/pupil_knife_v4_20261217/design_check.json`。合成通过不构成机上证据。**实测结果**：名义 `R262_s40_dome` 与 `R262_s40_nodome` 全部设计门通过（`pass=True`）；`R234_s60_dome` 仅 G2 失败（`W_raw≈192–202 px < 25×8 px`，采样密度不足的正确检出，非门定义不可达）。脚本退出码以名义场景全过为准。
2. `--dry-run`：在 v3 冻结剖面上按 v4 判据离线重放，结果写 `data/debug/pupil_knife_v4_20261217/dry_run.json`，用于证明门限未被偷偷放宽。**实测结果**：`DESIGN_GATE_FAILED_V4`，`failed=[G1′, G3, G6′]`——G1′ 因 Y 轴近侧平台段 `cover_ptp=0.134–0.136>0.10`（平台残差 rms `0.036≤0.05` 通过），G3 因 v3 无 `h160` 窗，G6′ 因 Y 轴 `W_rel=-7.92%/-9.75%`（h64/h96）超 `5%`；X 轴 G1′/G6′ 全部通过。与冻结诚实预期一致。
3. `--device`：预注册批准且人工放行后才允许；采前写 `config.json` 冻结全部常数与脚本 SHA，采后写 `manifest.json`、`pupil_knife_v4_profiles.json`、`pupil_knife_v4_result.json` 与 `device_release.json`。本脚本在批准前只输出待执行命令与前置检查清单，不打开 SLM、CCD 或激光。
4. 判定顺序、退出码与非零时不标通过，与 v3 设备包装脚本一致；全部设备数据保存在 `data/debug/`。

## F-20261217-08 3.1 中止条件（任一触发即停止，不补采、不改阈值）

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_recheck_prereg_v4_20261217.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-20

1. 平场或任一扫描帧饱和像素 `>0`，或平场峰值落在 v3 冻结带 `[2050,3450]` 外；
2. 光路六步探测未通过、一级峰位移低于冻结下限、或设备锁/板卡入口检查失败；
3. 设备会话未正常释放，或采集目录非空／位于 v3 目录内；
4. 单轴帧数、曝光、半宽、扫描区间与冻结表不一致，或逐帧 SHA 校验不全一致；
5. 噪声/跨度目标 `0.005` 未达到：记录为设计未达标，不得标注 G6′ 通过；
6. 用户撤回设备放行，或通道/光源状态被他人改动。

## F-20261217-07 2.1 设计门顺序与总判定

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_centre_knife_recheck_prereg_v4_20261217.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-04, T-beam-shaping-20

顺序为 `G1′ → G2 → G3 → G4 → G5 → G6′`；任一设计门失败即判 `DESIGN_GATE_FAILED_V4`，退出码非 0，且 `criteria_judged=false`。只有全部设计门通过才判 v2/v3 原有的 `V1–V8`，其定义与阈值不变。平台增益模型（gain2）只用于 G1′ 的残差判据与诊断，**不得**用来放宽 G6′ 或解释 R/s 退化。

## F-20261217-06 2. 判据（冻结阈值，先判设计门再判验证门）

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：9
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_centre_knife_recheck_prereg_v4_20261217.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-20, T-beam-shaping-04

### 2.1 设计门顺序与总判定

顺序为 `G1′ → G2 → G3 → G4 → G5 → G6′`；任一设计门失败即判 `DESIGN_GATE_FAILED_V4`，退出码非 0，且 `criteria_judged=false`。只有全部设计门通过才判 v2/v3 原有的 `V1–V8`，其定义与阈值不变。平台增益模型（gain2）只用于 G1′ 的残差判据与诊断，**不得**用来放宽 G6′ 或解释 R/s 退化。

### 2.2 G1′ 模型化平台门（替代 v3 G1）

保留 v3 G1 的所有原始输出（`lead_hi`、`trail_lo`、`samples_per_W`、`start_is_plateau`、`end_is_plateau`、`E[0]/span`）作诊断，门判定改为两条，必须同时满足：

1. **几何覆盖**：以本次采集的实测 `W_raw`（原始剖面的 `W_25_75`）为尺，扫描起点到瞳孔近侧边缘的距离 `≥2·W_raw`、终点到远侧边缘的距离 `≥3·W_raw`；两轴、三个半宽共六个窗全部满足。
2. **平台残差**：按冻结 gain2 模型（每轴二次平台增益、每窗幅度与线性背景；26 参数）去掉平台增益与线性背景后，两侧瞳孔外平台段残差 rms `≤0.05·span`；近侧平台段（`xs ≤ cx_fit − R_fit`，与近侧几何覆盖同一边界；2026-12-17 定稿）上校正剖面的四次拟合起伏 ptp `≤0.10·span`。两轴六个窗全部满足。

门阈值 `0.05`、`0.10` 与覆盖比（近侧 `2·W_raw`、远侧 `3·W_raw`）为冻结值；不以 v3 实测 `E[0]/span` 低、Y 轴 `start_is_plateau=false` 为失败依据，也不因模型校正后的高度改善而免除覆盖要求。

### 2.3 G2–G5（不变）

- G2 采样密度：每 `W_raw` 采样点 `≥25`。
- G3 多窗半宽：`{32, 96, 160}` px 三窗全部参与联合拟合；缺任一窗即失败。
- G4 零级扣除：扣除量来自本次采集同曝光平场帧，不沿用 r1/v3 常量。
- G5 同一条件：两轴同半宽、同曝光、同帧数、同窗口与同评价口径。

### 2.4 G6′ 中心可辨识门（替代 v3 G6）

每轴以三窗联合拟合得到中心 `cx_fit`/`cy_fit` 及其标准误；对每个轴、每个半宽窗分别检查：

1. `se_cx ≤ 5 px`（Y 轴为 `se_cy`，同一阈值），两轴三窗全部判定；
2. `|x50 − cx_fit| ≤ 5 px`（Y 轴同理），`x50` 为该窗归一化剖面 25% 与 75% 平台水平的中点；只对 `h96`、`h160` 窗判定（2026-12-17 定稿）。`h32` 受有限窗衍射系统偏移（设计检查无噪前向约 `−10 px`）必然超差，其 `x50` 仍输出作诊断，不参与判定；
3. 模型与实测宽度偏差 `|W_model − W_raw| / W_raw ≤ 0.05`，两轴三窗全部判定。


…（正文截断，完整证据见来源报告）

## F-20261217-05 4. 失败即停规则

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[merged_segments_capture_runbook_20261217.md](../../../beam-shaping/logs/plans/merged_segments_capture_runbook_20261217.md)
- **设备任务启动脚本**：`scripts/slm/merged_segments_capture_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-16

下列任一情形出现，整轮立即停止，不再执行后续段，释放设备并记录失败点；不重试、不降曝光、不绕过守卫：

- 设备自检失败：相机枚举序列号与锚点不一致、相机缺失、SLM 打开返回 −10002。
- 任一段的前置守卫失败（相位盘 SHA 不符、输出目录非空、光瞳中心与面板门禁不过、曝光读回不一致）。
- 任一段出现饱和像素（≥4095）。
- 人工门在超时时间内未获操作员确认。
- 段执行进程非零退出或超时。

冻结协议自身在当前条件下无法执行（例如某项门禁所依赖的当日证据缺失）时，脚本按门禁拒绝该段，不在本轮放宽判据去迁就现场条件。

## F-20261217-04 3.4 人工门记录与段间等待

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[merged_segments_capture_runbook_20261217.md](../../../beam-shaping/logs/plans/merged_segments_capture_runbook_20261217.md)
- **设备任务启动脚本**：`scripts/slm/merged_segments_capture_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-16

每一段的人工门都不只等一次回车，还要在日志里留下可核查的记录：

- `wait_log.json`：每次等待一行，含**等待原因**（`reason`，写明是哪一段、确认几项）、**实际等待时长**（`elapsed_s`，第一段为 0，其余段为上一段结束到本段确认之间的真实秒数）、下限（`min_required_s`，200 s）与记录时刻。
- `gate_log.json`：每段人工门一行，含 `segment`、`operator_confirmed_utc`（操作员确认的时间戳）与 `confirmed_items`（该段必须确认的条目原文）。超时未确认不会写这一行，改为整轮中止并写 `device_release.json`。

**段间 SLM 打开间隔 ≥ 200 s 的等待原因**：同一台 SLM 在短时间内反复打开关闭会带来热漂移与器件风险，本轮把两次打开之间的最小间隔定为 200 s，作为硬件约束。按当前段序（段 1 约 40 分钟、段 2 约 90 分钟、段 3 约 25 分钟）相邻两段的间隔天然远超 200 s，因此正常流程只记录实际间隔、不做额外等待；编排脚本会核对实际间隔，若短于 200 s 就按失败即停中止，不允许人为压缩间隔。若现场需要别的等待理由（例如等环境温度稳定），同样把理由写进本节的清单并在 `wait_log.json` 中记录，不得无记录地等待。

## F-20261217-03 3. 操作员步骤（必须逐条执行）

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：14
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[merged_segments_capture_runbook_20261217.md](../../../beam-shaping/logs/plans/merged_segments_capture_runbook_20261217.md)
- **设备任务启动脚本**：`scripts/slm/merged_segments_capture_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-16, T-beam-shaping-01

真实窗口由现场操作员（用户本人）按下列顺序操作。每个含人工门的段开始前，编排脚本打印指令并**阻塞等待操作员回车确认**；在超时时间内无人确认即整轮中止并释放设备，脚本不会自动继续，也不会替操作员判断光路是否就绪。

### 3.0 开窗准备（进入第一段之前）

1. 确认无他人 `bench.lock` 持有（`data/debug/` 下的锁文件应无人占用）。
2. 确认 SLM 编号 1、波长 1064 nm、面板 1920 × 1200 已就位，相位盘目录可读。
3. 确认相机为大恒相机，序列号与网络地址与本轮设备锚点一致，且未被其他程序占用。
4. 确认激光处于关闭状态，输出快门关闭。
5. 完成设备自检并写自检证据 JSON（路径传给 `--preflight-json`）。编排脚本在每段开始前逐项核对，任一字段缺失或不合规即整轮中止，不重试、不绕过。`--preflight-json` 的结构如下：

```json
{
  "segments": {
    "s2_zero_order_pair": {
      "camera_sn": "<设备序列号>",
      "camera_ip": "169.254.220.100",
      "slm_open_ok": true,
      "saturation_pixels": 0,
      "dark_frame_count": 1,
      "exposure_ms": 1.2,
      "panel_gate_ok": true
    },
    "s3_pupil_gate_capture": {
      "camera_sn": "<设备序列号>",
      "camera_ip": "169.254.220.100",
      "slm_open_ok": true,
      "saturation_pixels": 0,
      "dark_frame_count": 20,
      "exposure_ms": 0.1,
      "exposure_from_flats": {"verdict": "TARGET_WINDOW", "selected_ms": 0.1},
      "panel_gate_ok": true,
      "center_x": 1200.0,
      "center_y": 825.0,
      "radius_x_px": 240.0,
      "radius_y_px": 225.0,
      "pupil_geometry_source": "data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json",
      "pupil_geometry_sha256": "<窗口③ 证据文件当前 SHA-256>"
    },
    "s5_tilt_defocus_recapture": {
      "camera_sn": "<设备序列号>",
```

## F-20261217-02 1.7 复现与停止规则

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue270_yan2026_phase_retrieval_protocol_20261217.md](../../../beam-shaping/logs/plans/issue270_yan2026_phase_retrieval_protocol_20261217.md)
- **设备任务启动脚本**：`scripts/_common/provenance.py`（正文推断）
- **关联排障条目**：T-beam-shaping-13

- 数据/代码/权重不可得时立即停止受影响部分、保存证据、明确标注已完成/阻塞；不宣称完成。
- 缩减协议训练过程中若单模型单 epoch 预计超过 15 min 或出现显存不足，记录日志后停止该模型并记为未完成（不删已经产出的有效证据），不得用仿真替代物理证据。
- 失败与负结果原样记录，不事后修改判据、不筛选有利样本、不以扣台基/零级诊断改写冻结结论。
- 本轮每轮修改前后登记（未完成项、当前证据、待检验假设、改动、对照、停止条件）与结果（版本、命令、退出码、指标、证据路径、下一步）写入计划/报告。

## F-20261217-01 3. 中止与失败处理

- **日期**：2026-12-17　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[issue247_tilt_defocus_recapture_prereg_20261217.md](../../../beam-shaping/logs/plans/issue247_tilt_defocus_recapture_prereg_20261217.md)
- **设备任务启动脚本**：`scripts/slm/merged_segments_capture_20261217.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01

- 任一相位出现饱和（≥4095）像素 → 停止该段，释放设备，记录失败点；不降曝光、不补采。
- 相机曝光读回与设定不一致（>1e-6 ms）→ 停止，记录。
- 设备自检（相机枚举 SN `FJB24112232`、SLM 打开返回非 −10002）失败 → 停止整轮，释放设备，报告失败点。（该锚点于 2026-12-21 追加修正，旧值见 §5。）
- 人工门（如需激光开/关、物理遮挡）按合并脚本打印指令并阻塞等待操作员确认；超时即中止并释放设备。

## F-20261216-05 1. 门失败结论（v3 冻结几何重跑必然复现，与设备状态无关）

- **日期**：2026-12-16　**状态**：未标注　**证据密度**：10
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_v3_gate_diagnosis_20261216.md](../../../beam-shaping/logs/plans/pupil_centre_knife_v3_gate_diagnosis_20261216.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_20261215.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-03, T-beam-shaping-08

| 门 | 结果 | 判据 | 实测 |
|---|---|---|---|
| G1 平台覆盖 | 失败 | 每轴首末采样位于高/低平台，每段 ≥3W | Y 轴 `start_is_plateau=false`，`lead_hi=0`，`E[0]/span=0.8715 < 0.9` |
| G6 可分离性 | 失败 | `\|corr_Rs\|<0.95` 且 `5≤s≤70` 且 `se_R≤300` | `corr_Rs=-0.983`，`s=132.25`，`se_R=18.55` |

G2/G3/G4/G5 通过；V1–V8 因设计门未过而不被采纳（`criteria_judged=false`）。

## F-20261216-04 光瞳中心刀口复测 v3 门失败诊断与 v4 设计方向（2026-12-16）

- **日期**：2026-12-16　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_v3_gate_diagnosis_20261216.md](../../../beam-shaping/logs/plans/pupil_centre_knife_v3_gate_diagnosis_20261216.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_20261215.py`（正文推断）
- **关联排障条目**：T-beam-shaping-03, T-beam-shaping-01, T-beam-shaping-08

状态：**诊断结论（待 v4 预注册确认）**。依据 `data/capture/pupil_knife_v3_20261216_retry/`（`pupil_knife_v3_device_result.json`、`pupil_knife_v3_profiles.json`）与 `scripts/slm/hwverify_pupil_knife_v3_20261215.py` 离线复算。

## 1. 门失败结论（v3 冻结几何重跑必然复现，与设备状态无关）

| 门 | 结果 | 判据 | 实测 |
|---|---|---|---|
| G1 平台覆盖 | 失败 | 每轴首末采样位于高/低平台，每段 ≥3W | Y 轴 `start_is_plateau=false`，`lead_hi=0`，`E[0]/span=0.8715 < 0.9` |
| G6 可分离性 | 失败 | `\|corr_Rs\|<0.95` 且 `5≤s≤70` 且 `se_R≤300` | `corr_Rs=-0.983`，`s=132.25`，`se_R=18.55` |

G2/G3/G4/G5 通过；V1–V8 因设计门未过而不被采纳（`criteria_judged=false`）。

## 2. G6 根因：拟合模型不含半宽，且半宽杠杆埋在噪声下

**结构性根因**：联合拟合模型 `blurred_seg(xs, cx, R, s)`（`hwverify_pupil_knife_v2_20261214.py`）只含 `(cx, R, s)`，**不含一阶窗口半宽 `h`**。三个半宽 `h∈{32,64,96}` 在模型中只改变幅度 `A`，不改变形状——多数窗约束退化为重复的同形状剖面，无法为 R/s 分离提供杠杆。v3 预注册 §2 声称"半宽变化改变弦的曲率杠杆"，但该杠杆**未进入拟合模型**（前向 `_diffraction_raw` 含 `h`，拟合 `blurred_seg` 不含），属设计意图与实现脱节。

**杠杆被噪声淹没（更致命）**：即便把 `h` 加入模型，实测半宽杠杆也低于噪声下限。
- 实测剖面跨半宽归一化形状差：X 轴 h32↔h96 max=0.0349，Y 轴 0.0364。
- 实测噪声/span：X 轴 0.0198–0.0214，Y 轴 0.0334–0.0367。
- 前向模型（`R=233.78`）预测 h32↔h96 形状差 max=0.0382，与实测 0.035 一致，但**该杠杆信号与噪声同量级**，SNR≈1，无辨识力。

**代价景观**：固定 centre 的 (R,s) rms 网格（`blurred_seg`，h=64）呈宽浅脊：
```
     s=0     s=40    s=120   s=132   s=160
R=200  0.0442  0.0404  0.0238  0.0228  0.0246
R=233.8 0.0351  0.0323  0.0227  0.0230  0.0269
R=262  0.0291  0.0270  0.0233  0.0245  0.0295
R=320  0.0240  0.0237  0.0289  0.0309  0.0367
```

## F-20261216-03 5. 失败与边界

- **日期**：2026-12-16　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-01

- 预调失败、锁定曝光下任一帧饱和、曝光/帧数/窗口漂移、未释放设备或锁、任一门/判据失败，均按原纪律中止或记为未通过；不自动重试、不事后放宽、不混用不同曝光的帧。
- 本附文件不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权；结论仍以新采集目录的离线重判与 `report/` 为准。

## F-20261216-02 1. 首次采集失败事实

- **日期**：2026-12-16　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_exposure_lock_addendum_v3_20261216.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-01

- 冻结 wrapper 首次执行退出码 `2`；平场相位调曝光为 `0.068 ms`（峰值 `3585 counts`、饱和像素 `0`）后，X 轴首帧因饱和触发 `S2B1._grab_with_retake`，把曝光降为 `0.032 ms`。
- wrapper 按原冻结 G5 检测到曝光漂移（`0.068 -> 0.032 ms`）后中止，未保存扫描帧，未产出 `pupil_knife_v3_device_result.json`，G1–G6/V1–V8 全部未判定。
- 该结果不是 `DESIGN_GATE_FAILED_V3`、`OFFLINE_CONSISTENT_V3` 或 `UNCONVERGED_V3`，也不产生任何中心/半径结论；不重跑旧目录、不放宽阈值、不补采缺失帧。

## F-20261216-01 6. 失败处理（不放宽）

- **日期**：2026-12-16　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[issue267_halfplane_y_dense_rerun_20261216.md](../../../beam-shaping/logs/plans/issue267_halfplane_y_dense_rerun_20261216.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_halfplane_y_dense_20261216.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-03

- 加密后仍 `C5b` 不过或两遍 R 差 >4.0 px：记为新的 hard_fail，**不再自动加密、
  不自动重采**，回到离线诊断，另行提交补记。
- 出现饱和、曝光超上限、`-10002` 或任何设备异常：立即停采集、释放设备并回报。

## F-20261215-01 8. 设备纪律与中止条件

- **日期**：2026-12-15　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_recheck_prereg_v3_20261215.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v3_20261215.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_pupil_knife_v3_20261215.py`（正文推断）
- **关联排障条目**：T-beam-shaping-09, T-beam-shaping-10

- 设备运行时使用 `DeviceLock`、`wait_until_idle`，打开后调用 `require_drive_board_entry(slm)`，并在 finally 中释放锁。
- SLM 控制器未就绪（当前只读状态检查未通过：SLM_Ctrl_ReadDS 返回 SLM_NG=1，需先解释并通过状态检查）、`require_drive_board_entry` 失败、`wait_until_idle` 不空闲或 C1 饱和时，立即中止并释放锁，不重试。
- 释放锁后，必须记录正向的 `device_release` 证据。
- 本版本的设备采集须由用户手动释放；本任务中不运行 `--device`。

## F-20261214-01 7. 设备纪律与中止条件

- **日期**：2026-12-14　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[pupil_centre_knife_recheck_prereg_v2_20261214.md](../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v2_20261214.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-09, T-beam-shaping-10

- 设备运行时使用 `DeviceLock`、`wait_until_idle`，打开后调用 `require_drive_board_entry(slm)`，并在 finally 中释放锁。
- SLM 控制器未就绪、`require_drive_board_entry` 失败、`wait_until_idle` 不空闲或 C1 饱和时，立即中止并释放锁，不重试。
- 释放锁后，必须记录正向的 `device_release` 证据。

## F-20261212-02 6. 风险与备选（失效模式、早期信号、退出条件）

- **日期**：2026-12-12　**状态**：未标注　**证据密度**：8
- **证据来源**：标题信号
- **来源报告**：[issue266_closed_loop_dual_weight_design_20261212.md](../../../beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_inversion_20261210.py`（正文推断）
- **关联排障条目**：T-beam-shaping-14, T-beam-shaping-06

| # | 失效模式 | 可核查的早期信号 | 退出条件（触发即停/改道） | 备选 |
|---|---|---|---|---|
| R1 | **发散**（A 相位在 B 模型空间跑飞，`step_rms_cap` 兜不住） | `policy_cv` 连续 3 步反弹 > 阈值；`unlocked_rms`/`total_rms` 超出照明加权 RMS 预算 | 反弹即停 A，回退到上一次 `accept` 的相位（`AcceptPolicyTrace` 有 `accepted_flags`/`accepts_after`） | 降 `lr`、降 `step_rms_cap`；改 `update(measured_intensity=实测)` 实测锚定 |
| R2 | **模式坍塌**（B 把实测噪声/0 级残余学进模型，A 依赖它产生同一种形状） | B 重拟合后留出集 `forward_fidelity` L1 不降反升；`gain`/`background` 漂出物理范围；B 的 `target_pearson` 排序一致性 < 随机（9/28 量级） | 判 B 过拟合，弃该次 B 更新，保留旧 B（`fit_adaptive` 的 validation-selected 基线回退现成） | `train_all=False` 保持 train/valid 划分（**本行仅为过拟合回退语境**；正常重拟合路径见 §2.2 S3 的 `train_all=True`，两者不冲突，按当时是否过拟合择一）；`return_noise=True` 用重复帧估计噪声加权；`--capture-count` 增加验证份额 |
| R3 | **B 过拟合到采集噪声**（重复帧噪声被当信号） | `return_noise` 估计的噪声方差 > 信号方差；B 在重复帧上预测方差 ≪ 实测重复帧方差 | 停止回灌，改用 `repeat_noise` 加权（`fit.py:132-136` 的 `noise` 映射） | 增加每相位重复帧数（≥3） |
| R4 | **可微相位优化与实测不一致**（A 在模型空间最优、台上劣化） | A 的 `last_candidate_prediction`（模型）与 `_display_and_grab` 实测的 `forward_fidelity` L1 > 阈值；实测 CV 不降 | 切 `update(measured_intensity=实测)` 锚定路径；暂停 A，先修 B（G2/G3） | 混合路径：模型损失权重 + 实测锚定损失权重 |
| R5 | **数据不充分**（B 训练相位分布单一，回灌自证） | B 拟合后验证集多样性指标（相位间相关性）过高 | 增加采集相位多样性（不同 seed/形状/幅度），不只用 A 收敛解 | 用 `target_phase_inversion_20261210.py` 的 few-shot 形状集作探索相位 |


…（正文截断，完整证据见来源报告）

## F-20261212-01 8.1 EE判据退化根因与披露边界

- **日期**：2026-12-12　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[shaping_route_model_report_20261212.md](../../../beam-shaping/logs/daily/shaping_route_model_report_20261212.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_inversion_20261210.py`（正文推断）
- **关联排障条目**：T-beam-shaping-08

逐例重算表明，留出集12例中，网络＋迁移与Adam-150、Adam-450三种已优化方法的同例EE_ROI跨度（取同例最大值减最小值）最小／中位／最大为0.000038699／0.000481394／0.001044600；同口径核心区CV跨度为0.009044108／0.052003453／0.305627728，Pearson跨度为0.006193091／0.058045933／0.101731468。原报告的「同例EE跨度≤0.0005」与CV、Pearson固定跨度已按逐例数据纠正。含零样本网络的四方法EE跨度最小／中位／最大为0.002766037／0.017018655／0.035105039，不能与三种已优化方法混用。

EE主要回答「光是否进入ROI」，三种已优化方法都已把光送入框内，因此对「成形与成形」的质量差异分辨率有限，仍需CV描述均匀度、Pearson描述形状匹配。EE细微差异主要处于四位小数级，对Adam-150与Adam-450，逐例CV＋Pearson已胜的10例与6例中，分别有6例与5例被EE否决，最终严格联合胜仅4/12与1/12。组中位数平滑个体差异后呈现CV＋Pearson总体优势，但EE仍微幅劣，不能改判三指标联合胜。

这是判据分辨率问题，不能据此认定网络质量缺陷；也不能将EE差值称为已证实的随机噪声或忽略其下降，不同量纲跨度不构成统计显著性证据。处置为**组中位数与单例口径同报，不为翻案调参或调整冻结判据**。后续收益须由物理保真改进与机器对照验证。

## F-20261211-05 步骤 6 — §2.6 Daheng H3 最小探针

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：4
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_gate_capture_runbook_20261211.md](../../../beam-shaping/logs/plans/pupil_gate_capture_runbook_20261211.md)
- **设备任务启动脚本**：`scripts/slm/pupil_gate_capture_20261211.py`（正文推断）
- **关联排障条目**：T-beam-shaping-15

**目的**：用最小探针覆盖 Daheng 首帧 5 s 超时（H3）在当前窗口下是否仍存在，正交于主采集。

**命令 A — 首帧超时取证（离线，不占设备）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/daheng_first_frame_timeout_evidence_20261208.py \
    --json data/capture/pupil_gate_20261211/daheng_h3/first_frame_timeout.json
```

**命令 B — 触发态因果实验（需设备，最小探针）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/daheng_trigger_causality_20261208.py \
    --out data/capture/pupil_gate_20261211/daheng_h3/trigger_causality
```

**预期产物**：
- `data/capture/pupil_gate_20261211/daheng_h3/first_frame_timeout.json`
- `data/capture/pupil_gate_20261211/daheng_h3/trigger_causality/` 下 S0/A/B/C/D/R 证据

**中止**：若触发态因果实验 D 步（单触发等待窗口）超时，记录证据，不判该段成功，不阻塞主采集（H3 为正交覆盖）。

## F-20261211-04 步骤 4 — 光瞳门控采集（§2.1，主任务）

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：5
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[pupil_gate_capture_runbook_20261211.md](../../../beam-shaping/logs/plans/pupil_gate_capture_runbook_20261211.md)
- **设备任务启动脚本**：`scripts/slm/pupil_gate_capture_20261211.py`（正文推断）
- **关联排障条目**：T-beam-shaping-15

**目的**：按预注册冻结的半径口径、增益口径与冻结划分，采集光瞳门控整形数据。

**步骤 4a — 离线预检（不占设备，必须先跑）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/pupil_gate_capture_20261211.py \
    --out data/capture/pupil_gate_20261211/capture \
    --dry-run
```

预检通过条件：退出码 0，manifest 写入成功，所有门禁 G1–G5 通过，冻结划分加载成功，半径扫描点 240 / 262 / 270 px 写入 manifest。
**预检失败则退出码非零，不得进入步骤 4b。**

**步骤 4b — 实际采集（仅在硬件放行、步骤 0–3 全部通过后执行）**：

```bash
.\.venv\Scripts\python.exe scripts/slm/pupil_gate_capture_20261211.py \
    --out data/capture/pupil_gate_20261211/capture \
    --live \
    --slm-number 1 \
    --cam-id <相机编号> \
    --exposure-ms <采集曝光>
```

**门禁**：步骤 4b 执行前，脚本会重新校验 G1–G5；任一未满足则拒绝采集并非零退出。

**脚本冻结参数**（采集前写入 manifest，采集后不得回改）：
- 主变体增益固定 1.0
- 半径敏感性扫描点：240 / 262 / 270 px（仅采集后离线重算用）
- 冻结划分：`data/capture/multishape_20261210/split.json`
- 每形状采集前后各 1 帧参考平场
- 同曝光暗场 ≥ 20 帧（步骤 1 已采，脚本校验帧数）

**预期产物**：
- `data/capture/pupil_gate_20261211/capture/manifest.json`（冻结参数、门禁状态、划分、半径扫描点）
- `data/capture/pupil_gate_20261211/capture/` 下相位帧、参考平场帧、暗场帧
- `data/capture/pupil_gate_20261211/capture/device_release.json`（设备释放记录）

**中止规则**（引用预注册 §6）：
- USB −10002：不循环重试，按 `run_success` 记 `no_success`；零轮运行（rounds==0）不记成功。
- 参考漂移超容限、饱和、窗口无效或零级/+1 窗交叠导致 `available=false`：该段判不可判定，不进入采纳。
- 光瞳中心/半径当日实测与预注册值偏差 > 2 px：记录差异，以实测值重算，不静默沿用预注册值。
- 采纳状态遵循 `proposal → model_pass → device_pass → accepted`；拒绝候选不得成为最终状态，每次采纳须有独立 CCD 证据。

## F-20261211-03 1. 旧方案为什么失败

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：18
- **证据来源**：标题信号
- **来源报告**：[pupil_boundary_signal_redesign_20261211.md](../../../beam-shaping/logs/plans/pupil_boundary_signal_redesign_20261211.md)
- **设备任务启动脚本**：`scripts/slm/hwverify_s2b3_sector_convergence_20261210.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-06

S2b3 的 `signals_v3` 在 S2b2 的三种窗内信号之上新增 `E_peak`，但四者都以**一次性注册的一级窗**为坐标、以**平场**为基线、把**窗内总能量**当作一级信号。直接读帧后确认，三类失败根都有实测依据，且叠加了一个更硬的物理根因。

| 根因 | 实测依据 |
|---|---|
| 固定一级窗错位 | 注册一级窗中心 `(1237.0596, 870.8593)`、半宽 192；`blaze_full` 实测正向一级环质心 `(1236.7, 893.1)`，相距 **22.3 px**；注册位移 231.25 px，实测 237.18 px。窗坐标一旦错位，窗内累加与 `r99` 的起点随之偏移。 |
| 平场基线混入漂移 | S2b3 扫描帧与平场的差在远场质心恒为 `(1297, 972)`、环带剖面跨扇区几乎不变，说明差值主要测到的是曝光/背景残差，而非随探针位置变化的一级衍射。 |
| 零级尾淹没探针 | S2b2/S2b 的窗内能量在整个网格上近似与位置无关（约 50–65k），即测到的是零级宽尾；S2b3 一级环带（相对零级 r=205–265）平场本底就有 26966 counts，单帧探针信号只有约 0.5 counts/px，被宽尾完全盖住。 |
| 物理根因：探针光量过低 | 全幅 blaze 参考把零级核（r<50）压低 −301779 counts、把 r=200–270 环带抬高 +401951 counts，环带径向均值 +14.1 counts/px（峰值 235 px）。40 px 面板半径的 disk 探针只占全幅 blaze 面积比 `(π·40²)/(π·262²) ≈ 2.3%`，按面积比折算环带径向均值仅约 0.4 counts/px；而把 sector_A 全部 506 帧堆叠后，一级环带径向均值峰值实测只有 **0.05 counts/px**（r=269），比面积比折算还低约 8 倍——即盘探针的一级衍射既弱且不方位相干，堆叠也无法把相干特征从本底里提出来。像素噪声约 1.2 counts/px，特征落在噪声底。 |

结论：S2b3 的失败不是「窗口没对准」这一条可以修补的问题，而是**扇区探针搬动的光量低于单帧噪声**；旧信号却仍把窗内总能量累加成 `r99`，于是产生了中位数 166 px、极差 920 px 的无物理意义结果。

## F-20261211-02 2.6 Daheng 首帧超时 H3 覆盖（离线 + 一次最小探针，正交）

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[next_experiment_plan_20261211.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261211.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-02

- 沿用 A5：12-08 链已证 **H2 机制成立**（On+无触发=零帧），但 12-04 09:45 事件仍无法判别；**H3（1 缓冲 + NewestOnly）未覆盖**。
- 下一步只读/半写探针覆盖 H3 变体；**不把 H2 存在反推为历史事件主因**。

## F-20261211-01 0.2 硬件占用（逐项）

- **日期**：2026-12-11　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[next_experiment_plan_20261211.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261211.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-02

| 工作项 | 是否占设备 | 占用说明 |
|---|---|---|
| #1 前向基线 / #2 根因分析 / #3 重标定 | 否 | 纯离线 |
| #4 44 帧采集 | 是（已用） | SLM #1 Santec SLM-200 @1064 nm / CCD Daheng MER2-507 / 激光 1064 nm；单次 open、权威锁全程持有、正常 close，退出码 0 |
| #5/#6 机上对照与 60 帧重复 | 是（已用） | 2026-12-10 20:59:38–21:00:46 本地一次 open/close，日志明确成功关闭 SLM #1，退出码 0、无 -10002 |
| #7 稳健性扫描 | 否 | 纯离线（模型空间） |

## F-20261209-05 4. 产物落盘与溯源

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue265_target_phase_bench_evidence_20261209.md](../../../beam-shaping/logs/plans/issue265_target_phase_bench_evidence_20261209.md)
- **设备任务启动脚本**：`scripts/sync_report_provenance.py`（正文推断）
- **关联排障条目**：T-beam-shaping-03

- 数据：`data/debug/target_phase_bench_capture_20261209/run_<UTC>/`。npy 每帧单独文件、原 dtype、全帧 1944×2592、不 requantize/crop、单文件 <100 MB；目录显式 `.gitignore` 白名单（不用 `-f`）。原始数据不改。
- 结论报告：`report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209_evidence_20261209.md`（登记 `provenance.py::REPORTS`，同步三处，`scripts/sync_report_provenance.py --check` 必须 EXIT=0）。
- **证据级报告未产出**：2026-12-09 三轮均判 non-evidence（见 §0.1），上条报告路径留待证据级采集完成后填写；本轮仅落盘诊断性数据（`data/debug/target_phase_bench_capture_20261209/`），不生成证据级报告、不登记 provenance。
- 流水账：`docs/logs/beam-shaping/`。

## F-20261209-04 9. 执行前置清单（逐项打勾后才可申请设备）

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue000_closed_loop_effect_verification_20261209.md](../../../beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md)
- **设备任务启动脚本**：`scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py`（正文推断）
- **关联排障条目**：T-beam-shaping-09, T-beam-shaping-01, T-beam-shaping-12

- [ ] 检查点确认：`delivery1920_lowfreq`，`selected_stage=full`，离线 `corr=0.9384` / `rel_l2=0.3283`。
- [ ] 画幅/位深确认：全幅 2592×1944、12 bit，binning=1；若设备不支持则停，不改用半幅凑数。
- [ ] 暗场确认：本次会话同曝光暗场已采并落盘。
- [ ] 窗口确认：相位设计窗口覆盖 40×40 判读 ROI；窗口语义与 `beam_waist_panel_px` 的区别已写入会话记录。
- [ ] 目标确认：主目标与至少 1 个 holdout 目标均已预注册；holdout 不参与优化与阈值选择。
- [ ] plan-only 确认：§6 命令退出码为 0；`psf_reject` 原样保留。
- [ ] 判据确认：§4 硬门与 §7 失败即停矩阵已冻结，执行中不回改。
- [ ] 设备确认：无锁残留、无进程残留、SLM 冷却间隔 ≥ 220 s。

---

## F-20261209-03 7. 失败即停矩阵

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：17
- **证据来源**：标题信号
- **来源报告**：[issue000_closed_loop_effect_verification_20261209.md](../../../beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md)
- **设备任务启动脚本**：`scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-09, T-beam-shaping-12

| 失败项 | 触发条件 | 处置 | 禁止动作 |
|---|---|---|---|
| 能量硬门 | shaped 的 40×40 EE < before | 立即停手；记录带符号 `ΔEE`、相对幅度、总能量；判「本配对未通过验证」 | 不重定阈值、不放宽门禁、不改口为「部分有效」 |
| EE 不可判定 | 饱和、平相位同窗能量 ≤ 0、光量比越界、无暗场 | 记 `available=false` + 中文理由；本次配对作废 | 不用历史值补、不换分母凑数 |
| 模型契合 `corr` | 实测 `corr < 0.90` | 该路径点 `waypoint_blocked`，停止该路径点；不进入下一路径点 | 不把模型预测分数当实测分数 |
| 模型契合 `rel_l2` | 实测 `rel_l2 > 0.50` | 同上 | 同上 |
| 平场防骗 | 实测 `cv_field < min_cv_field` | 判「平场骗高相关」，停止判读 | 不把高 `corr` 当整形成功 |
| 饱和 | 饱和像素 ≠ 0 | 停；降曝光后重采整对 | 不用饱和帧算 EE/CV |
| 参考漂移 | > 1 px | 停；重新定位 ROI 后重采整对 | 不按各自质心分别平移后强行配对 |
| 帧间起伏 | > 3% | 停；先排查面板/驱动/曝光稳定性 | 不用起伏超限的帧组下结论 |
| 能量不可分辨 | 相对强度变化 < 0.2% | 判「EE 差异不可判定」，不算通过 | 不把噪声当改善 |
| 画幅/位深不符 | 非全幅或非 12 bit | 停；复位 binning 后重采 | 不用半幅/8 bit 帧作效果证据 |
| 差分项缺失 | 无独立 ± 扰动 ABBA 会话 | 标 `not_applicable` | 不用模型差分替代实测差分 |
| 设备纪律 | 锁残留、进程残留、冷却不足 | 停；等待或人工处置 | 不杀进程、不绕过锁 |

判据来源：`report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md:36-44`；`docs/dev/unified_shaping_measurement_standard_20261201.md:149-151`、`:181-183`；`scripts/slm/continuous_shaping_run_20261128.py:1183-1189`；`src/ao_shaping/gui/slm/continuous_shaping.py:1655-1658`。

---

## F-20261209-02 6. plan-only 自检命令

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：16
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[issue000_closed_loop_effect_verification_20261209.md](../../../beam-shaping/logs/plans/issue000_closed_loop_effect_verification_20261209.md)
- **设备任务启动脚本**：`scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py`（正文推断）
- **关联排障条目**：T-beam-shaping-12, T-beam-shaping-01, T-beam-shaping-09

plan-only 模式只校验参数、检查点与分析窗口，不导入驱动、不占用设备：`scripts/slm/continuous_shaping_run_20261128.py:12-14`、`:1247-1263`；退出码由 `return 0 if ok else 2` 给出：`:1310`。

### 6.1 样例命令（沿用 Step C 的拟合窗口）

```powershell
.venv\Scripts\python.exe scripts/slm/continuous_shaping_run_20261128.py `
  --checkpoint data\debug\grid1920_recalibration_20261203\delivery1920_lowfreq `
  --grid-size 1920 --centre-x 1226 --centre-y 1105 --span 12 `
  --allow-target-below-psf
```

- 2026-12-09 离线实测：**exit 0**；输出 `mode="plan"`、`execute=false`、`checkpoint_exists=true`、`waypoints=3`。
- 若去掉 `--allow-target-below-psf`，同一命令 **exit 2**，`psf_reject` 为「目标 CV 1.957 > 窗口可达上限 0.716」。该拒绝是模型在 ±12 窗口内对默认目标的可达性判断，不是命令解析失败；是否接受该 override 必须作为预注册决定写清，不能默认跳过。

### 6.2 样例命令（效果验证的几何窗口）

```powershell
.venv\Scripts\python.exe scripts/slm/continuous_shaping_run_20261128.py `
  --checkpoint data\debug\grid1920_recalibration_20261203\delivery1920_lowfreq `
  --grid-size 1920 --centre-x 1237.6677 --centre-y 1098.3303 --span 262 `
  --final-hw 20 --final-hh 20 --steps 1 --allow-target-below-psf
```

- 中心取模型原点加注册位移（1228.3177 + 9.35，1100.1403 − 1.81）：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:28-32`。
- 2026-12-09 离线实测：**exit 0**；输出 `mode="plan"`、`execute=false`、`waypoints=2`。
- 该命令只证明参数可解析、检查点可读、窗口可构造；不证明模型在 524×524 窗口内已达到效果判读所需的精度。`psf_reject` 仍会记录「目标 CV 41.688 > 可达上限 17.746」，必须原样保留在会话记录中，不得删除或改写。

---

## F-20261209-01 2.5 Daheng 首帧超时 H3 覆盖（离线 + 一次最小探针）

- **日期**：2026-12-09　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[next_experiment_plan_20261209.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261209.md)
- **设备任务启动脚本**：`scripts/slm/target_phase_bench_capture_20261209.py`（正文推断）
- **关联排障条目**：T-beam-shaping-02, T-beam-shaping-05

- 12-08 链已证 **H2 机制成立**（On+无触发=零帧），但 12-04 09:45 事件仍无法判别；**H3（1 缓冲 + NewestOnly）未覆盖**。
- 下一步只读/半写探针覆盖 H3 变体；**不把 H2 存在反推为历史事件主因**。

## F-20261208-01 2.2 闭环 A/B 增益归因（G1 失败后的第一优先级分析）

- **日期**：2026-12-08　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[next_experiment_plan_20261208.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261208.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-10

- 落实 #156 的七因子分解：在 G1 配对数据（`data/capture/closed_loop_shaping_ab_20261207_g1`）上做零成本 DFT 高阶分量诊断，归因 shaped 变体 40×40 ROI 能量占比低于 before 变体（−2.52%）的来源：LUT/串扰标定残差、幅值响应饱和、0 级光斑污染或背景项。
- 归因结果决定下一步是重标定、换检查点（B-1 重拟合已过门，可作为候选）、还是修正门口径；**不重定 `ee_40x40` 阈值**。
- G2 / holdout / ABBA 会话按预注册计划在归因完成、门禁修订（如有）后再执行，不得跳过。

## F-20261205-05 3. 边界与禁止项

- **日期**：2026-12-05　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[next_experiment_plan_20261205.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261205.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-09

- 不得以模型一致性（corr/rel_l2）代替实测整形效果结论；不得把 CV 改善单独判为成功。
- 不得用低 SNR 块的 β 点值作非线性、饱和或塌缩结论；不得为通过判据而放宽 SNR/余弦门限。
- 不得复用旧批次帧作为 before/shaped 证据；holdout 不参与优化与阈值选择。
- 不得把连续帧模式超时与软件触发丢帧混为同一根因。
- 本计划不授权修改任何已预登记判据与阈值；如需调整，先出补充预注册。

## F-20261205-04 2. 下一工作块（按依赖排序）

- **日期**：2026-12-05　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[next_experiment_plan_20261205.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261205.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-09

1. **run8 失败排查（离线先行，硬件需放行）**：先确认 SLM #1 / Daheng cam 0 无残留锁；连续帧模式首帧 5 s 超时单独定位（曝光量程 20 µs–1000 ms、帧率与 payload、流状态），不得套用软件触发 INCOMPLETE 帧的结论。
2. **方向-幅值 ABBA 重采（硬件，需放行）**：冻结判据不变；采集前按 #260 帧预算把每块帧数提高约 5–31×，叠加帧稳定判据（σ_floor=0.0392、T_effect=0.1175）与相位保持排查；两块一致性（cosine ≥ 0.8、RMS 比 ∈ [0.7,1.4]）为硬门。
3. **闭环 A/B 配对效果验证执行（硬件，需逐次放行）**：严格按 `closed_loop_shaping_ab_plan_20261204.md` 冻结口径，G1/G2 同曝光同 ROI 配对、holdout 目标最后采集、旧帧不复用；硬门 40×40 ROI EE ≥ before。
4. **短闭环口径修正（离线，可立即做）**：统一指标窗口与优化目标窗口（43 vs 688 网格 px），报告一律用与 40×40 相机 px 对应的窗口；去背景后再比较 EE 绝对值；完成前不判模型或权重有效。
5. **#35 读数一致判据实现（离线 + 回归）**：`display_and_average` / `capture_settled` 丢弃帧直到连续两次读数一致；用 flip_gray 与 run7 每探针 6–11% 峰值起伏做对照。
6. **DualSpotFSM 实验系统阶跃整定接入（硬件，需放行）**：仿真侧 SIMC/AMIGO 结论仅作初值参考，不作验收依据。
7. **工程收尾（离线）**：`--split` 采集的 187 文件 / 3.48 GB 样本需核对双相机索引与划分 manifest 后才能重拟合（#254 阻塞项）；12-04 两份回放报告的溯源登记已于本次补齐（登记数 340 → 342，`--check` clean），后续新报告仍须同步登记；共享工作树大量未提交改动按既有纪律分批提交，不在本计划代为提交。

## F-20261205-03 1.1 已评论（2026-12-05，均保持 OPEN）

- **日期**：2026-12-05　**状态**：未标注　**证据密度**：7
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[next_experiment_plan_20261205.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261205.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-09

| Issue | 评论要点 | 不关闭的理由 |
|---|---|---|
| [#260](https://github.com/ywzhang909/AO-shaping/issues/260#issuecomment-7429197025) | run6/run7 按新判据回放：模板门与 CI 三态按设计拦截不可用块；AC1–AC4 未被推翻 | 前置条件（可判读的幅值响应数据）未满足；回放通过 ≠ 采集质量达标 |
| [#259](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7429197573) | β 塌缩在新口径下不可判读；run8 链中止无数据；连续帧超时与软件触发丢帧分开记录 | 编码标度根因未获新实测支持也未被推翻；`phase_reprojection` 路线未变 |
| [#221](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7429198078) | 短闭环失配归因四点结论 + A/B 配对计划预注册（自检退出 0 已复核） | 实测 EE 硬门仍未通过，任意形状整形效果未成立 |
| [#35](https://github.com/ywzhang909/AO-shaping/issues/35#issuecomment-7429198658) | flip_gray 正式报告补齐，`t_settle` ≫ `t_response` 支持「固定等待不可用」 | 报告用的是 10% 幅度收敛判据；`display_and_average` / `capture_settled` 未改为读数一致判据 |
| [#254](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7429199346) | 登记 phase_speed npz 解耦这一离线设备等待收益；配对验收所需梯度证据仍缺 | T6 交错物理配对比较未执行，T7 无输入 |

## F-20261205-02 1. Issue 同步与关闭裁定

- **日期**：2026-12-05　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[next_experiment_plan_20261205.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261205.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-09

### 1.1 已评论（2026-12-05，均保持 OPEN）

| Issue | 评论要点 | 不关闭的理由 |
|---|---|---|
| [#260](https://github.com/ywzhang909/AO-shaping/issues/260#issuecomment-7429197025) | run6/run7 按新判据回放：模板门与 CI 三态按设计拦截不可用块；AC1–AC4 未被推翻 | 前置条件（可判读的幅值响应数据）未满足；回放通过 ≠ 采集质量达标 |
| [#259](https://github.com/ywzhang909/AO-shaping/issues/259#issuecomment-7429197573) | β 塌缩在新口径下不可判读；run8 链中止无数据；连续帧超时与软件触发丢帧分开记录 | 编码标度根因未获新实测支持也未被推翻；`phase_reprojection` 路线未变 |
| [#221](https://github.com/ywzhang909/AO-shaping/issues/221#issuecomment-7429198078) | 短闭环失配归因四点结论 + A/B 配对计划预注册（自检退出 0 已复核） | 实测 EE 硬门仍未通过，任意形状整形效果未成立 |
| [#35](https://github.com/ywzhang909/AO-shaping/issues/35#issuecomment-7429198658) | flip_gray 正式报告补齐，`t_settle` ≫ `t_response` 支持「固定等待不可用」 | 报告用的是 10% 幅度收敛判据；`display_and_average` / `capture_settled` 未改为读数一致判据 |
| [#254](https://github.com/ywzhang909/AO-shaping/issues/254#issuecomment-7429199346) | 登记 phase_speed npz 解耦这一离线设备等待收益；配对验收所需梯度证据仍缺 | T6 交错物理配对比较未执行，T7 无输入 |

### 1.2 本次关闭数：0

当天没有工作项满足任何 open issue 的验收判据：可交付项均为离线等价改写、离线归因/回放、仅计划的预注册、或只覆盖相机的驱动修复；涉及实测效果的判据（40×40 ROI EE、diff_snr ≥ 6.0、cosine ≥ 0.8）全部未通过。因此只做进展登记，不关闭 issue。

### 1.3 已核对但不评论的 issue（避免重复通知）

- **#147**（Daheng 曝光上限去重实验验收）：12-04 修复的是 `get_auto_exposure_state()` 枚举回读，与「探测后工作曝光是否被重新 arm」不是同一判据，不构成其验收证据。
- **#252**（GUI 解耦采集接入）：npz 解耦只改 `tools/slm/phase_speed/measure.py`，未触碰桌面界面。
- **#161 / #223 / #165**：12-04 06:43 已有当日评论，本轮无新增证据。

…（正文截断，完整证据见来源报告）

## F-20261205-01 0.2 设备占用汇总（12-04 实际发生，逐条可追）

- **日期**：2026-12-05　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[next_experiment_plan_20261205.md](../../../beam-shaping/logs/daily/next_experiment_plan_20261205.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-09

| 时段 | 设备 | 事项 | 结果 |
|---|---|---|---|
| 12-03 21:51 – 12-04 | 两台 Daheng MER2-507-23GM NIR | DualSpotFSM 相机层 A–G 检查 | 7/7 通过，结束已归还并干净关闭 |
| 12-04 | 同上两台相机 | AE 回读修复验证 + 软件触发探针 | A 项通过；B 项定位设备/SDK 侧 |
| 12-04 09:45:09–09:45:35 | SLM #1（09:45:27.523 成功打开，1064 nm、2π=993）+ Daheng cam 0 | run8 探针第 1 步 | 连续帧首帧 5 s 超时中止；**日志未记录释放确认**，下次会话前须先确认无残留锁 |
| 12-03（数据于 12-04 汇总） | SLM #1 + 大恒 CCD | 相位翻转灰度差扫描 5 组 | 见 §0.1 第 7 项 |

> **口径更正**：`agent_notes_20261204.md` 的设备声明与「本日无新增实验结论」只覆盖当日上午的离线工作；当日下午另有上表第 9–11 项硬件占用，以及第 5–7 项**带实验口径结论**的离线归因/回放（窗口口径伪影、方向-幅值块不可用、稳定时间与响应时间量级差）。后续引用 12-04 结论一律以本表为准。

## F-20261128-06 图 3 + 结构化数据（库内子命令，取代已删除的 artifacts/make_moved_light_annotated_figure.py）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：3
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[movable_light_20261128.md](../../../beam-shaping/logs/daily/movable_light_20261128.md)
- **设备任务启动脚本**：`scripts/slm/efficiency_match_analyze_20261123.py`（正文推断）
- **关联排障条目**：T-beam-shaping-12

.venv/Scripts/python.exe -m ao_shaping.tools.slm.calibration.diffraction_efficiency movable-light \
  --capture data/debug/efficiency_match/offaxis_20261128_capture_P32 \
  --analysis data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json \
  --out-dir tmp/movable_light \
  --figure-out tmp/movable_light/fig_moved_light_annotated.png
```

- 三条命令的退出码均为 0；断言数分别为 **8 项**（图 1：F0/G0/S0/S 均值 + F0 轮1/轮2 + G1 轮1/轮2）、
  **28 项**（图 2：前述 8 项 + 平相位 6 帧的 `F0`/`S0` + 整形 4 帧的 `G0`/`S`）与
  **8 项**（图 3，同一组聚合，另附 `window_overlap` 交叠诊断），全部 `ok`（相对容差 1e-6）；
  任一不符即退出码 1 且不出图。
- 光度学口径与冻结的 v1 实现 `scripts/slm/efficiency_match_analyze_20261123.py` 一致：`disk_mask` / `square_mask` /
  `integrate` / `refine_centroid` / `global_peak` / `find_order_peaks` 逐字移植进
  `src/ao_shaping/tools/slm/calibration/diffraction_efficiency/movable_light.py`，窗形、半径、方框边长、暗减方式与正式分析完全相同；
  库内不 import 该脚本，二者等价由 8 项对账证明。
- 输入：`data/debug/efficiency_match/offaxis_20261128_capture_P32/`（raw 帧 + `dark_library_0.04ms.npy` + journal + config）；登记值：`.../offaxis_20261128_analysis_P32/analysis_offaxis.json`；判定与门禁：冻结 v2 分析器 `scripts/slm/efficiency_match_offaxis_analyze_20261127.py`。
- 输出：`figures/fig_movable_light_20261128.png`（2015×1368）、`figures/fig_offaxis_20261128_farfield.png`（2253×1426）、
  `figures/fig_moved_light_annotated_20261128.png`（2507×1528，8 项断言全 ok，退出码 0）＋
```

## F-20261128-05 E 线（追加）：efficiency_match 的 +1 级窗与零级窗几何相交（可搬光口径边界）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)
- **设备任务启动脚本**：`scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（正文推断）
- **关联排障条目**：T-beam-shaping-11, T-beam-shaping-01, T-beam-shaping-02, T-beam-shaping-05, T-beam-shaping-15

- 触发：为 `docs/beam_shaping/energy_utilization_20261126/movable_light_20261128.md` 补「在实拍帧上画出计算窗」的图（`artifacts/make_moved_light_annotated_figure.py`），画框时发现 +1 级圆与零级圆在闪耀帧上相交。
- 量化（`figures/fig_moved_light_annotated_20261128.diagnostics.json`；8 项聚合重算 = `analysis_offaxis.json` 登记值，ruff 0，退出码 0）：+1 级峰距零级窗圆心 **58.75–60.95 px**（冻结 `separation_seed_px = 59.1`）< r0+r1 = 108 px；+1 窗内通量 **42.89%**（4 帧均值 91,423.20 counts）落在零级 `r0 = 48 px` 盘内；闪耀帧零级窗残余 48.68%–53.04% F0（均值 51.24%）。
- 推论：把整个交叠区都归给零级残余（最保守），干净 +1 级窗上限 **121,841.86 = 36.22% F0**，而 R = 50.21% F0 ⇒ `R / 干净窗 = 138.60%` > 100%，即本批闪耀（`blaze.period_px = 128`，分离约 59 px）**不是**「可搬光」上界；`R / M0 = 79.18%` 不能读成可搬光占比。报告已在 §0 加口径边界段、§2 加边界条、§6 加图 3 与量化推论。
- 影响面：同一冻结窗口组（r0=48 / r1=60 / separation_seed 59.1）自 2026-11-23 起沿用，`20261123_050735Z`、`20261127_effmatch_unified_0p04` 的 `eta_d` 用同一窗口组，须按同一交叠判读复核（本线未重算那两批登记值，也未改任何冻结 JSON）。
- 下一步候选（待用户裁定）：① 重采与目标位移 `Δrc = −236.37 px` 匹配的闪耀（按 59.1 px ↔ 128 px 比例，周期约 32 px），保证分离 ≥ r0+r1+余量；② 或把 M0 重定义为「r1 盘去掉 r0 盘」并在实验计划里预注册。
- 设备：本轮全程未占用 SLM #1、大恒 cam 0、激光或 GPU，只读 raw 帧与登记 JSON。

## F-20261128-04 2) 采集脚本补记录（阶段时间 / 迭代次数 / 逐迭代指标）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：6
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)
- **设备任务启动脚本**：`scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（正文推断）
- **关联排障条目**：T-beam-shaping-15, T-beam-shaping-01, T-beam-shaping-02, T-beam-shaping-05, T-beam-shaping-11

- `scripts/slm/pilot_multishape_acceptance_live_20261128.py`：外壳命令默认注入 `--dump-history` + `--timing-out`（`_with_default_recording`，调用方显式给过则不重复）；采集返回后自动跑离线复盘（`_run_offline_analysis`），未通过前置自检的空跑路径不受影响；新增 `--skip-analysis` / `--device`。复盘失败只报错，不改采集退出码。
- 复核：`--from-run <run>` 纯离线重跑 exit 0（报告重写到临时路径，不覆盖原 `pilot_report.json`）；pilot 单测 15 项全过（新增默认注入 2 项、缺脚本返回 1 项），`ruff format` / `ruff check` 干净。
- 本 run 的时间账（可复算）：4 形状 × 10 次迭代，迭代合计 0.20–0.70 s / 形状、中位 0.020–0.036 s / 步；总墙钟 174.1 s、24 帧（4 形状 × seed/final × 3 帧）⇒ 单帧 ~7.25 s。**优化器占不到 1%，降时只能从帧数/曝光/settle 下手**（与 `offline_capture_timing_validation_20261128.py` 的 3→2 帧结论同向，本记录不改默认值）。
- 改进（算法）：无。改进（实验流程）：下一轮 run 自带 `history/<shape>.jsonl`（逐步 `gradient_norm` / `increment_rms` / `phase_rms`）、`timing.jsonl`（每形状迭代数、墙钟、末态 `model_cv`）与 `offline_analysis.json`（逐 capture 帧时间戳 + 各阶段时间线 + 逐迭代模型侧 `cv` / `ee_roi` / `target_pearson`），不必再事后补算。

## F-20261128-03 实验重测（CUDA 口径）与「第 4 轮起 refit 失败」归因

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)
- **设备任务启动脚本**：`scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（正文推断）
- **关联排障条目**：T-beam-shaping-01, T-beam-shaping-02, T-beam-shaping-05, T-beam-shaping-11, T-beam-shaping-15

- **实验**：`data/debug/closed_loop_timing_20261128_cuda`，本地 16:23:28→16:24:31（session 08:23:28.76Z→08:24:31.28Z），`exit=0`、`state=stopped`、9 条记录（r00 + r01–r08）。SLM #1 16:23:33 打开、16:24:31 关闭；大恒 cam 0 同区间占用；激光随光路常开未单独改动。两设备进程退出前已释放。
- **有效加速证据只有两轮**：r02/r03 `adaptation=promoted`，`fit_ms` 4565.0 / 3027.6 对 CPU 口径 38592.4 / 46396.5 = **8.5× / 15.3×**；`candidate_ms` 中位 6516.5 → 763.8（8.5×）。r04–r08 的 1430–1741 ms **不是**加速证据（refit 抛异常提前返回，没跑完 40 迭代）⇒ 先前口头引用的「稳态 1620 ms / 37.7×」**作废**。
- **失败原因第一次没拿到**：`rounds.jsonl` 只记 `adaptation` 状态，`AdaptationResult.detail` 未落盘。已给计时脚本 `Timeline.on_event` 补记 `detail`（`session.json`，schema 不变，回归 `test_adaptation_event_records_failure_detail`），提交 `4bc5c892`。
- **离线复现**：`refit_sequence_20261128.py`（`%TEMP%\opencode\`）按生产顺序重放 —— 14 行种子 → 每轮 `forward()` → `refit()` → `add_round(N)`，cuda、缓存开。旧代码在**同一轮 r04** 复现同一失败，异常文本 `重拟合失败：nonfinite validation quality`。
- **根因（生产 bug，非 A/B/C）**：`add_round` 从 `_next_index=0` 取 `sample_NNNN.npz`，与 `seed_from_source` 复制的 14 个种子行同名 ⇒ round_01 覆盖 `reference_start`、round_02/03 覆盖 `ramp_*`；适配器载荷缓存按文件名键，先到者占位，于是 r02/r03 的「训练/验证行」实际是 ramp 载荷。r04 首次把 ramp 载荷带进验证集，`np.corrcoef` 零方差除法出 nan，`validation_quality` 抛 `nonfinite validation quality`。r05–r08 每轮再加一个被顶替行，继续失败。副产品：r02/r03 的在位基线用的是被覆盖后的 `reference_start`，这两轮的晋级数字不能当适配效果验收。

…（正文截断，完整证据见来源报告）

## F-20261128-02 D 生产 bug：候选生成设备错配（本轮暴露并修复）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)
- **设备任务启动脚本**：`scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（正文推断）
- **关联排障条目**：T-beam-shaping-05, T-beam-shaping-01, T-beam-shaping-02, T-beam-shaping-11, T-beam-shaping-15

- **暴露方式**：A 的口径改回生产后，第一次 cuda 实验重测第一轮候选即 fault：`Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`（`data/debug/closed_loop_timing_20261128_cuda` 首跑 `state=fault rounds=1`，SLM 已正常关闭）。
- **根因**：`refine_phase` 的 `device` 参数**没有调用方传**；`forward()` 用 `FrozenDefocusForward(..., device=self.device)`，`self.device=None` 时该类自行解析成 cuda，而 `refine_phase` 把 `init`/`target` 建在 CPU，第一步 `_pearson(cuda, cpu)` 就抛错 ⇒ 有 CUDA 的机器上，生产 GUI 的 `adapt=true` 闭环第一轮候选必 fault。此前被「计时脚本写死 cpu」掩盖。
- **修复**（不改计算式）：`FrozenDefocusForward` 增加公开 `device` 属性；`refine_phase` 在 `device is None` 时取 `getattr(forward, "device", None)`，显式传参仍优先、无该属性的假 forward 仍走 CPU。回归测试 `test_refine_phase_follows_the_forward_device`（无 CUDA 自动 skip）。
- **等价性** `refine_device_equiv_20261128.py`（真实检查点、640 网格、20 迭代、cuda 预热）：cuda 246.9 ms vs cpu 1834.2 ms（7.43×）；端点相位中位差 0、99.99% 像素 ≤ 2.0e-5 rad、最大 1.7e-3 rad（= 0.27 个灰阶，2π/993=6.33e-3 rad）；loss 曲线 max diff 1.2e-4。
- **自检**：`test_closed_loop_shaping.py` **36 passed**（+1 新测试）；ruff 0、compileall 0。

## F-20261128-01 E 线（追加）：efficiency_match 的 +1 级窗与零级窗几何相交（可搬光口径边界）

- **日期**：2026-11-28　**状态**：未标注　**证据密度**：12
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261128.md](../../../beam-shaping/logs/daily/20261128.md)
- **设备任务启动脚本**：`scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（正文推断）
- **关联排障条目**：T-beam-shaping-11, T-beam-shaping-01, T-beam-shaping-02, T-beam-shaping-05, T-beam-shaping-15

- 触发：为 `docs/beam_shaping/energy_utilization_20261126/movable_light_20261128.md` 补「在实拍帧上画出计算窗」的图（`artifacts/make_moved_light_annotated_figure.py`），画框时发现 +1 级圆与零级圆在闪耀帧上相交。
- 量化（`figures/fig_moved_light_annotated_20261128.diagnostics.json`；8 项聚合重算 = `analysis_offaxis.json` 登记值，ruff 0，退出码 0）：+1 级峰距零级窗圆心 **58.75–60.95 px**（冻结 `separation_seed_px = 59.1`）< r0+r1 = 108 px；+1 窗内通量 **42.89%**（4 帧均值 91,423.20 counts）落在零级 `r0 = 48 px` 盘内；闪耀帧零级窗残余 48.68%–53.04% F0（均值 51.24%）。
- 推论：把整个交叠区都归给零级残余（最保守），干净 +1 级窗上限 **121,841.86 = 36.22% F0**，而 R = 50.21% F0 ⇒ `R / 干净窗 = 138.60%` > 100%，即本批闪耀（`blaze.period_px = 128`，分离约 59 px）**不是**「可搬光」上界；`R / M0 = 79.18%` 不能读成可搬光占比。报告已在 §0 加口径边界段、§2 加边界条、§6 加图 3 与量化推论。
- 影响面：同一冻结窗口组（r0=48 / r1=60 / separation_seed 59.1）自 2026-11-23 起沿用，`20261123_050735Z`、`20261127_effmatch_unified_0p04` 的 `eta_d` 用同一窗口组，须按同一交叠判读复核（本线未重算那两批登记值，也未改任何冻结 JSON）。
- 下一步候选（待用户裁定）：① 重采与目标位移 `Δrc = −236.37 px` 匹配的闪耀（按 59.1 px ↔ 128 px 比例，周期约 32 px），保证分离 ≥ r0+r1+余量；② 或把 M0 重定义为「r1 盘去掉 r0 盘」并在实验计划里预注册。
- 设备：本轮全程未占用 SLM #1、大恒 cam 0、激光或 GPU，只读 raw 帧与登记 JSON。

- 回填：`b_model_refit_plan_20261127.md` 新增「改锚点归一协议后复判」节；`time_to_target_report_20261127.md` §8.5 追加协议 v2 段落与裁定。

## F-20261127-01 5.2 采集执行：两次失败根因与修复（均已提交）

- **日期**：2026-11-27　**状态**：未标注　**证据密度**：1
- **证据来源**：标题信号
- **来源报告**：[20261127.md](../../../beam-shaping/logs/daily/20261127.md)
- **设备任务启动脚本**：`scripts/slm/collect_closed_loop_timing_20261127.py`（正文推断）
- **关联排障条目**：T-beam-shaping-05

- 第 1 次（19:01，`data/debug/closed_loop_timing_20261127/`，`ff657cf1` 前）：baseline r00
  gate_ok、score=1.0126，第 1 轮候选生成时 fault：
  `The size of tensor a (128) must match ... b (640) at dimension 2`。根因：采集器
  `--grid-size` 默认 128 生成 128×128 start_phase，但冻结 checkpoint
  `refit_forward/frozen_parameters.json` 的 `grid_size=640`，`FrozenDefocusForward` 按 640
  建 panel_grid，`forward.predict` 严格要 640×640。修复 `9434408`：新增 `checkpoint_grid_size()`
  从 checkpoint 读 `grid_size` 自动对齐 start_phase，`--grid-size` 退化为无检查点兜底；
  plan_doc 上报 `grid_size=640`（生效）与 `grid_size_cli=128`（原输入）。`ff657cf1` 另把
  `source_dataset` 目录契约（须含 `manifest.json`）、`reference_start` 与负 ramp 校验前移到
  占设备之前，避免占机后才抛 `missing negative ramp`。
- 第 2 次（19:14，`data/debug/closed_loop_timing_20261127_rerun/`）：shape 失配已解，baseline
  正常下发 640×640 相位，但第 1 轮候选报 device 失配 `cuda:0 and cpu`。根因：runner 的
  `refine_phase` 调用点不传 device（init/target 在 CPU），而 standalone 采集器构造
  `OnlineTransferAdapter` 未传 device → `FrozenDefocusForward` 默认 cuda。修复 `ff20cc1`：
  采集器 adapter 工厂显式 `device="cpu"`（与离线端到端验证组合一致），plan_doc 记录该值。
  两次均确认 `lock.released=true`、`release_error=null`、SLM 正常关闭、无残留硬件进程。

离线门禁（修复后）：ruff 两文件 exit 0；`pytest ... -q --import-mode=importlib` **15 passed**；
targeted `git diff --check` exit 0；真实 checkpoint 640 网格 `refine_phase` dry-run exit 0；
真实 adapter(device=cpu)+真实 forward+假光斑 bench 端到端 4 轮 state=stopped（固化进测试）。

## F-20261123-02 报告「整形效率」小节补充（11-23 晚，离线）

- **日期**：2026-11-23　**状态**：未标注　**证据密度**：8
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261123.md](../../../beam-shaping/logs/daily/20261123.md)
- **设备任务启动脚本**：`scripts/slm/efficiency_match_capture_20261123.py`（正文推断）
- **关联排障条目**：T-beam-shaping-02, T-beam-shaping-19

`gen_diffraction_efficiency_hw_report.py` 新增「整形效率 (shaping efficiency)」小节：定义
η_shape = pib = 方框内/整帧能量，20 ms 批 1800 px 未饱和 96.88% (frame_peak=160.5)，与设备
满命令 η±1=96.96% / 零级地板 η₀=3.03% 作量级对照（不同归一/条件/日期，不构成上限）；给出
跨条件 GS 保真度近似 ≈96.8%（明确非实测结论）。`_plot_box_fraction` 加设备 η±1 虚线参考
（图注同步说明）。诚实限制三条：非绝对效率（无入射标定）、非转移出零级份额（方框含残余零级）、
三口径（η±1 P=32 / 探针 P=16 19.27% / pib）不可互相代入。

**验证**：生成器重跑 SHA256 前后一致（幂等）、EXIT=0；`sync_report_provenance.py --check`
clean（headers updated 0）；`test_slm_diffraction_efficiency.py` 61 passed；ruff + RUF100 clean；
术语门禁 dry-run 中本文件与报告均 0 行（52 文件为其他会话未提交改动，未触碰）；`graphify update .`
EXIT=0 (66941 nodes)。report provenance 测试 3 failed 均为其他会话未登记报告（tmp_sac_run_showcase /
sensitivity / objective_comparison），与本改动无关。全部改动未提交、未推送，本轮未占用 SLM/CCD/激光。

## F-20261123-01 F0/S0 方窗重测脚本：真实 journal 兼容复核与两处小修（11-23 晚）

- **日期**：2026-11-23　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261123.md](../../../beam-shaping/logs/daily/20261123.md)
- **设备任务启动脚本**：`scripts/slm/efficiency_match_capture_20261123.py`（正文推断）
- **关联排障条目**：T-beam-shaping-19, T-beam-shaping-02

**复核**：`f0s0_square_share_scan_20261123.py --analyze-dir data/debug/efficiency_match/20261123_050735Z`
对真实 16 帧 journal 在线实现（EXIT=0）：角色识别 16/16、暗帧命中、flat 6 帧中 4 帧被
>5% 漂移门剔除，F0 均值由 `flat_pre`+`flat_post_r2` 构成，判 `undeterminable`/
`efficiency_out_of_bounds` —— 与预注册分析器 verdict 同向，验证两脚本口径一致（S/F0 方窗
口径重算同批数据：S 方窗能量高于 F0 盘，占比 >1 被门拦下，无物理解释）。

**两处小修（离线，未碰设备）**：

1. `eta_s` 越界整组置空时，`eta_s_identity_diff` 原残留数值 → 一并置 `null`。
2. `write_results` REPORT 头对 efficiency_match 采集 config（嵌套 `exposure`/`device` 段）
   显示 `None`/None 序列号 → 兼容两种 schema（本脚本 v1 平铺 + efficiency_match 嵌套）。

**新增测试**：`test_out_of_bounds_shares_drop_identity_diff_and_report_exposure`（合成越界
数据走 `--analyze-dir` CLI 路径，锁定字段置空与 REPORT 头回填）。8 passed / ruff clean /
BOM 无 / `--self-test` EXIT=0；真实 journal 复跑 `em_journal=0`。`graphify update .` 已跑。

## F-20261118-01 方向门失败机制归因：主导响应轴符号错配（2026-11-18 晚，离线）

- **日期**：2026-11-18　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[20261118.md](../../../beam-shaping/logs/daily/20261118.md)
- **设备任务启动脚本**：`scripts/slm/direction_model_class_20261118.py`（正文推断）
- **关联排障条目**：T-beam-shaping-02

- 目标：定位为什么冻结模型类里方向门过不了。全程只读归档 npz，未占用 SLM/CCD/激光。报告已补 §4。
- **排除项**（产物均在 `data/debug/offline_refit_20261118_freshep/`）：
  - 消融 14 参数块 + 7 残差留一（ablate_direction_failure_20261118.py）：21 变体无一超 5/7；去全部残差到 5/7 但 Z11 .222。
  - 噪声预算（noise_budget_direction_20261118.py）：逐模式 SNR 2.26–5.04、噪声相关上限 0.914–0.981 ≫ 实测相关 → 非噪声主导。
  - 模型×实测 7×7 交叉匹配（cross_mode_match_20261118.py）：对角线 6/7 行占优，无 sina/cos 整体互换（仅弱 Z7↔Z9 +0.50）→ 非索引错位。
  - 五条外生参数扫描：标尺 s（scale_sweep，Pearson 完全不敏感）、窗口 128→512（window_sweep，128 最好、加宽单调恶化）、
    相机模糊 sigma 0→8（sigma_sweep，零残差 Z7 .306→.428 但仍不过）、离焦 -0.009→0.18（defocus_sweep，Z7 模型平移恒 ~0.10 px vs 实测 1.04 px）。
    **共同特征：通过数封顶 5/7，只是失败模式集合轮换。**
  - 差分域重拟合（diff_domain_refit）：放开 s+残差后 s 被推到 17–40、验证集塌到 ~0，是共线退化，未采用。
- **根因（可证伪核对）**：response_rank_20261118.py 的 7×7 差分 Gram 谱——实测参与比 2.52、PC1 占 0.583；模型(fit11) PC1 占 0.460；
  实测在模型张成空间的投影 0.870（不是装不下，而是方向对不上）。pc1_sign_check_20261118.py：
  **fit11 的"PC1 符号一致集合" {Z5,Z8,Z10,Z11} 与其方向门过门集合完全相同（4/7），零拟合参数。**
  残差把 Z6/Z7/Z9 的 PC1 符号翻反，删残差纠正这三档却把 Z11 翻错 → 解释"通过数永远 5/7、失败集合轮换"的饱和现象。
- **双门严格互斥**（新补测 eval_intensity_no_residual_20261118.py）：无残差候选方向门升到 5/7，但强度门 relL2 0.355→0.582、corr 0.931→0.804。
  注：`PhysicalForwardFit` 把 residual_modes 硬编码 range(5,12)，选择性删残差在 fit 管线里不可表示（KeyError），只能诊断。
- **决定**：冻结模型类内继续搜参数无意义；要过双门须换模型类（数据驱动局部 Jacobian / 可学习像差-平移耦合）或修订门口径，**均需用户先定夺**。
  满足双门前不进锚定闭环。报告 §4 已写入全部数字与复现命令。

## F-20261116-01 当日门禁

- **日期**：2026-11-16　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[20261116.md](../../../beam-shaping/logs/daily/20261116.md)
- **设备任务启动脚本**：`scripts/check_module_size.py`（正文推断）
- **关联排障条目**：T-beam-shaping-05

- `scripts/check_module_size.py --check` → 退出码 0（无新越线）。
- `ruff check` 改动文件 → All checks passed。
- `term_unify` dry-run → **0 个文件**（旧写法统一为 `物理预测模型`）。
- `test_step_b_debug.py` / `test_differentiable_shaping.py` / `test_differentiable_beam*.py` /
  `test_optimizer_doc_coverage.py` → 83 passed（`--import-mode=importlib`）。

## F-20261115-01 本轮之外的报告引用数据丢失（非本轮所为）

- **日期**：2026-11-15　**状态**：未标注　**证据密度**：0
- **证据来源**：标题信号
- **来源报告**：[20261115.md](../../../beam-shaping/logs/daily/20261115.md)
- **设备任务启动脚本**：`scripts/_common/data_debug_cleanup.py`（正文推断）
- **关联排障条目**：待归纳

- 24 个 top 有报告引用但现同时不在 `data/debug/` 与 `dump/` 中：23 个 `sim2f_*`
  （`sim2f_fov` 系列、`sim2f_physical_residual`、`sim2f_shape_trials_production_20261102(_supported)`、
  `sim2f_zero_order_diag_20261103_215142` 等）+ `issue229_structured_probes`。
- 归因已核验为「数据被删」而非新增引用（HEAD 版清单 `fc4d3cf3` 时它们均判存在）。
  报告侧 distinct 缺失路径 **851 → 878（+27）**，丢失体积无从量化。
- **纪律：不恢复、不改动 `report/` 正文，仅记录差异。本轮自身未制造任何新悬空引用**
  （99 条移动路径逐条 `git grep -l -F -- <path> -- report` 核验，99/99 零命中）。

## F-20261014-01 P0（消除静默失效，低-中风险）

- **日期**：2026-10-14　**状态**：未标注　**证据密度**：5
- **证据来源**：标题信号
- **来源报告**：[closed_loop_literature_20261014.md](../../../beam-shaping/logs/daily/closed_loop_literature_20261014.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-beam-shaping-14, T-beam-shaping-03

**P0-1 把 LUT + 串扰标定接进物理预测模型与 Step B**（改变默认行为）
- 现状：`src/ao_shaping/tools/slm/calibration/lut_runner.py`、`calibration.py`、
  `cartographer/phase_grayscale_lut.py` 已实现灰度↔相位 LUT，但 `ForwardBank`
  （`src/ml/shaping/physics.py`）与 `slm_gs_refine` / `slm_model_in_loop` 的相位写入
  **未走 LUT 补偿**，也未建模像素串扰。
- 文献：L7（串扰优化标定）、L8（相位非线性补偿）、L9（模式投影交叉验证）。
- 动作：Step B 下发相位前先经 `lut_inverse`（phase→gray），物理预测模型加入 crosstalk 低通项；
  用 L7 的随机串扰优化式标定替代纯解析 LUT。
- 验收：**独立运行** freeform 验证集 NRMSE 从 0.677–0.800 降到 Zernike 族水平（<0.524），
  且总相关性不掉。

**P0-2 几何 3 写入门哨兵，驱动已有升级阶梯**（中风险，改运行时）
- 现状：42 点几何 sweep（43 写入）每次全跑；3 写入门哨兵（1 平场 + 2 tilt）便宜 14×。
- 文献：L7（10 图案 ~5 min 标定的量级参照）、[online_recal_efficiency §5.2](../../../../report/shape_trials/online_recal_efficiency/online_recal_efficiency.md)。
- 动作：复用 `SlmModelInLoopConfig` 已有的升级阶梯（probe_count 8 / escalate 2 / max 16 /
  连拒 3 中止），**把触发源从 Step A 像差 loss 换成几何哨兵**。
- 验收：光路未动时省 ~14 帧；光路真动时升级阶梯能触发（不"该升不升"）。

**P0-3 Step A 加几何一致性校验，拒绝"几何被当像差"**（中风险）
- 现状：Step A 的 Zernike 拟合会把几何误差吸收进系数，Step B 再冻结（静默失效）。
- 动作：Step A 后检查倾斜/离焦残差的尺度偏差，超阈**拒绝该轮**（不进 Step B）。
- 验收：构造"几何故意错"的对照，确认校验能拦截（对应 online_recal_efficiency §8 的待办）。

**P0-4 加"形状相似度"验收指标**（低风险，纯加法）
- 现状：`accepted` 只表示复合分数高于自身平场，**不代表形状达标**；五角星仅比平场高 0.0228
  也算 accepted。
- 文献：L24（PIB）、L19（CV/EE 权衡）。
- 动作：加 Hausdorff 距离（实测强度轮廓 vs 目标掩模轮廓）或轮廓重合度作为**独立**验收，
  与 CV/EE 并列。
- 验收：五角星/三角形在 Hausdorff 上应显著差于方形（暴露"分数达标但形状不达标"）。

