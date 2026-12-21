# 闭环整形效果验证计划（A/B 配对 · 仅计划）——2026-12-04

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py`](../../../scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py)
> **运行环境**: 离线；计划撰写（执行阶段占 SLM #1 + Daheng CCD，需逐次人工放行）
> **说明**: 闭环整形效果验证 A/B 配对预注册计划（仅计划，本轮不打开设备）：以 delivery1920_lowfreq 为模型检查点，同曝光 before/shaped 配对 + holdout 目标 + 旧帧不复用；40×40 ROI EE ≥ before 为硬门，CV 改善不单独判成功。计划仅自检脚本退出 0 通过（门禁来源行号逐一校验）。
<!-- provenance:end -->

> 状态：**仅计划**。本文件写作阶段未占用 SLM / CCD / 激光。执行需逐次人工放行，且仅在 40×40 ROI 的 EE 不低于 before 且既有门禁通过时下实验整形效果结论；CV 改善不单独判成功。

---

## 1. 目的与检查点

验证闭环（模型驱动）整形相对**同曝光 before 基线**是否带来可归因的实验整形效果，以
`delivery1920_lowfreq` 为模型检查点（证据目录 `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/`，
门禁通过记录 `report/shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md`，`corr 0.9384 ≥ 0.90`、`rel_l2 0.3283 ≤ 0.50`）。

本计划是**预注册**：执行前冻结，执行中不回改判据与阈值。本轮不执行、不打开设备。

## 2. 设计（配对分组 / holdout / 旧帧不复用）

### 2.1 配对分组（paired groups）

每对 A/B 在同一次设备会话、同曝光、同 ROI 下进行：

| 组 | before（变体 A） | shaped（变体 B） | 配对键 |
|---|---|---|---|
| G1 | 平相位/参考帧（before） | 闭环整形后（shaped） | 同一目标、同一会话、同曝光 |
| G2 | 平相位/参考帧（before） | 闭环整形后（shaped） | 同上，独立目标（见 2.2 holdout） |

配对要求：A/B 两个变体必须**同曝光、同暗场、同 ROI、同参考帧**，且 within-pair 除「是否施加坡面相位」外
无其它系统性差异。**不得用不同曝光、不同窗宽或不同 ROI 的 before/shaped 配对。**

### 2.2 holdout（验证集）

- **holdout 目标**：计划预留 **≥1 个目标**（如一个非训练用方形目标或一个不同尺寸目标）仅在最终
  验证时使用，**不参与**闭环优化/模型微调、不参与阈值或窗口选择。
- holdout 的 before/shaped 只在**全部门禁冻结后**采集并判读，先决判据不因 holdout 结果回改。

### 2.3 旧帧不复用

- 执行时**新采集**所有 before/shaped 帧，使用**新目录**（按日期/批次），不引用旧批次的帧作为
  before 或 shaped 证据。
- `before` 必须是当次会话、当次曝光的平相位/参考采集，**不得套用**历史批次的 before 值。

## 3. 门禁值（冻结，带来源行号）

| 门禁 | 门槛 | 来源（文件:行） |
|---|---|---|
| 40×40 ROI EE | shaped ≥ before（同一配对、同 ROI） | `../../../../../beam-shaping/logs/daily/next_experiment_plan_20261203.md:67`（硬门） |
| CV 改善 | 不作成功判据（仅报告） | `../../../../../beam-shaping/logs/daily/next_experiment_plan_20261203.md:67` |
| B-gate 差分 cosine | ≥ 0.8 | `../../../../../../../../device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:162,169-170` |
| B-gate β | ∈ [0.75, 1.25] | 同上 `:162,170` |
| B-gate diff_snr | ≥ 6 | 同上 `:162,169` |
| 两块一致性 | two_block_cosine ≥ 0.8、two_block_rms_ratio ∈ [0.7, 1.4] | 同上 `:170` |
| 无饱和 | 饱和像素 = 0 | 同上 `:163`（C 项）；`transfer_multishape_acceptance_prereg_20261128.md:38` |
| 参考漂移 | ≤ 1 px | `run7_bench_checklist_20261203.md:39` |
| 帧间峰值起伏 | ≤ 0.03 | `run7_bench_checklist_20261203.md:41` |
| 能量项可分辨 | 相对强度变化 ≥ 2×10⁻³（门） | `../../../../../../../../device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md:183` |

**能量项（C）未通过时 A/B 的改善不得写成效率提升**（`unified...md:166`）。
**B 未通过的方向不得用于大步梯度更新**（`unified...md:165`）。

## 4. 执行步骤（逐次人工放行）

1. **Step 0 · 光路六步探测**：占用 SLM #1 + Daheng CCD；按 `../../../docs/dev/hardware_discipline.md` 与
   `libs/skills/ao-optical-path-calibration/SKILL.md`；确认光路有效、设备在线、曝光在量程内、SLM 可调制。
2. **Step 1 · 采集 before**：同曝光、同暗场、同 ROI；记录 `exposure_ms`、ROI、参考帧、帧数。
3. **Step 2 · 闭环整形**：以 `delivery1920_lowfreq` 模型驱动，输出 shaped。
4. **Step 3 · 采集 shaped**：**同曝光**、同 ROI（与 Step 1 完全一致），新目录。
5. **Step 4 · 离线判读**：40×40 ROI EE、CV、B-gate、饱和、漂移、起伏；纯离线不占设备。
6. **Step 5 · holdout 验证**：仅当 G1 全部门禁通过后，再采集 holdout 目标（新目录）并判读。

**人工放行要求**：每步之间报告设备占用/释放，用户逐次放行后才进下一步；任何门禁不过即停，
不以放宽判据换取通过。

## 5. 自检脚本与命令

- **仅计划自检**：`scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py`（离线、不打开设备）
  ——校验本计划 §2 设计不变量（配对分组存在、holdout 存在且独立、旧帧不复用声明、门禁值
  与来源行号一致）与门禁来源行号是否真实存在。
  命令：`.\.venv\Scripts\python.exe scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py`
- **执行命令（人工放行后）**：按 §4 步骤；采集示例（before/shaped 两个变体用**同一个** `--exposure-ms 0.08`，即人为锁定同曝光）：
  `.\.venv\Scripts\python.exe -X utf8 scripts/slm/model_in_loop_hw_runbook.py --stage shape --out data/model_in_loop_hw --region 256 --far-field-size 4096 --collect-disc 262 --zernike-radius 262 --illumination-radius-px 262 --pupil-center 1050,712 --target-cam-px 40 --shape-iterations 150 --weight-uniformity 0.2 --weight-efficiency 0.8 --exposure-ms 0.08 --frames 3 --discard 3 --settle-s 0.5 --max-wait-s 6.0 --slm-number 1 --cam-id 0 --save-frames`
  （runbook **没有** `--exposure-lock-ms` 参数：同曝光靠两个变体显式传同一个 `--exposure-ms` 锁定，并在判读时用峰值/信号级比自检确认两个变体曝光一致——见 `report/shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md` §3.3。规范命令见 `../../../docs/dev/pupil_b_retest_checklist_20261203.md:32`。）

## 6. 边界与禁止

- 不得以**模型一致性**（model corr/rel_l2 通过）代替实验整形效果结论。
- 不得**误引 `shared_1920_formatted.csv`** 作为效果证据（其为离线/派生数据，非本次 A/B 证据）。
- 不得**盲目沿用旧 span 值**；A/B 的 ROI 与窗宽须以本次实测/冻结口径为准（R=262 / span=524）。
- 原始数据只读；新采集用新目录；不回改历史报告与预注册阈值。
- 停止条件：`ReadSU=-1000` 需人工断电；设备不可达先跑只读面板 dump；门禁未达即停。

## 7. 判读产出

报告须给出：每对 A/B 的 before/shaped 的 40×40 ROI EE、ΔEE、CV、B-gate 各项、饱和、漂移、起伏，
以及「EE ≥ before 且全部门禁通过 → 下实验效果结论 / 否则不下结论」的逐对判定。
