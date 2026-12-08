# 闭环整形效果验证 A/B 配对实测报告（G1）——2026-12-07

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/closed_loop_shaping_ab_run_20261207.py`](../../../scripts/slm/closed_loop_shaping_ab_run_20261207.py)
> **复现命令**: `python scripts/slm/closed_loop_shaping_ab_run_20261207.py --execute --group g1 --out-dir data/capture/closed_loop_shaping_ab_20261207_g1 --exposure-ms 0.08 --frames 5 --frames-discard 3 --settle-s 0.5 --roi-side 40 --span 262 --half-width 20 --half-height 20 --slm-number 1 --wavelength 1064 --cam-id 0`
> **运行环境**: 占用 SLM #1 + Daheng CCD（唯一，169.254.220.100）；会话结束已释放，0 残留进程
> **说明**: G1 before/shaped 配对采集与冻结门禁判读，ee_40x40 硬门 shaped 0.05136 < before 0.05268（-2.52%）判定 fail，其余硬门通过，overall_pass = false，hard_failures = ['ee_40x40']。硬门失败即停手（未采 G2/holdout/ABBA），设备已干净释放，正式报告与 gates.json 均已落盘。
<!-- provenance:end -->

## 摘要

按 2026-12-04 冻结的预注册计划（`report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md`）完成 **G1 配对**采集与判读，结论为：

- **冻结硬门 `ee_40x40` 失败**：40×40 ROI 内，shaped 变体能量占比 **0.05136**，before 变体 **0.05268**，差值 **−0.00133**（相对幅度 2.52%，方向为**下降**）。判据为「shaped ≥ before」，实测不满足。
- **其余冻结硬门全部通过**：饱和像素 0/0、参考漂移 1.0 px（限 1.0 px）、帧起伏 0.92%/0.85%（限 3%）、能量可分辨 2.52%（限 0.2%）。
- **CV 改善仅作报告**：3.7628 → 3.4104，按计划不作成功判据。
- **B-gate 冻结判据在本配对不可产出**：4 项均标 `not_applicable`，需独立 ± 扰动 ABBA 会话；补充类比项因模型预测与实测的差分形状不匹配而不可用。
- **总体判定 `overall_pass = false`，`hard_failures = ["ee_40x40"]`**。按「全门禁通过 ⇒ 实验系统效果」的蕴含关系，本次**不能**得出实验系统整形效果结论；不重定阈值、不放宽门禁。
- **按冻结纪律停手**：硬门失败后未采集 G2、holdout 与 ABBA 会话；E1 判读已确定 E2/E3 不放行，本报告不涉及 E2/E3。
- **设备已释放**：SLM #1 与 CCD 均关闭，`release.json` 记 `released=true`，`SLMFunc.dll` 残留进程 0；离线复核 `bench.lock` 不存在、无任何 SLM 进程。

## 1. 配对执行口径

| 项 | 值 | 来源 / 说明 |
|---|---|---|
| 配对组 | G1：before（平相位参考帧）→ shaped（闭环整形相位） | 计划 §2.1；同一目标、同一会话、同曝光 |
| 检查点 | `delivery1920_lowfreq` | `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/` |
| 模型原点 `origin_xy` | [1228.3177, 1100.1403] | `frozen_parameters.json`，全幅坐标 |
| 注册位移 | [9.35, −1.81] px | `frozen_parameters.json` |
| 分析窗口中心 | [1237.6677, 1098.3303] | 原点 + 注册位移（模型空间，用于相位设计） |
| 分析窗 / 采样 | span 262（524×524）；263×263 采样格 | `session.json` / `shaped_phase_meta.json` |
| 目标矩形 | 半宽 20、半高 20（模型空间） | 运行参数 |
| 相位优化 | 零相位起步，60 次迭代，lr=0.02 | `shaped_phase_meta.json` |
| 相位幅度 | RMS 0.1880 rad，p99 绝对值 0.3435 rad | `shaped_phase_meta.json` |
| 下发面板槽 | slot-28 | 采集日志 |
| 曝光 | 请求 = 设备回读 = 0.08 ms | `session.json`，两个变体一致 |
| 位深 / 满量程 | 8 bit / 255 | 采集帧峰值 143（before）、119（shaped），均 < 255 |
| 采集帧尺寸 | 972×1296（半幅，binning=2 残留） | `frames.npz` 实测 |
| 每个变体帧数 / 丢弃帧 | 5 / 3 | `session.json` |
| 相位下发后稳定等待 | 0.5 s | `session.json` |
| 两个变体间隔 | 210 s 静置（关→开），会话总耗时 233.1 s | 计划要求的 ≥210 s 下限 |
| ROI | 40×40，盒 [593, 532, 633, 572]，中心 [613, 552] | 中心取 **before 变体实测质心**，两个变体共用同一盒 |
| ROI 中心来源 | before [613, 552]；shaped [614, 552]；漂移 1.0 px | `gates.json::metrics` |

**配对一致性**：两个变体在同一设备会话内采集，曝光、位深、帧尺寸、ROI、参考帧（before 变体实测质心）完全相同；对子内唯一系统性差异为是否下发闭环整形相位（`apply_phase` 收控制网格弧度，内部转面板灰度，未预转换）。采集使用新目录，before 取自当次会话，未复用任何历史帧。

## 2. 冻结门禁逐项判读

判据与来源行号均取自冻结计划 §3 与 `docs/dev/unified_shaping_measurement_standard_20261201.md`、`report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md`。

| 门禁 | 类型 | 判据 / 阈值 | 实测 | 判定 | 来源 |
|---|---|---|---|---|---|
| `ee_40x40` | 硬门 | 40×40 ROI EE：shaped ≥ before | before 0.052685，shaped 0.051359，ΔEE −0.001325 | **失败** | 计划 §3；`docs/dev/next_experiment_plan_20261203.md:67` |
| `no_saturation` | 硬门 | 饱和像素 ≤ 0 | before 0，shaped 0（满量程 255，峰值 143/119） | 通过 | 统一测量标准 §163；transfer_multishape 预注册 §38 |
| `ref_drift` | 硬门 | 参考漂移 ≤ 1.0 px | 1.0 px（卡限值） | 通过 | run7_bench_checklist §39 |
| `frame_fluctuation` | 硬门 | 峰值 std/mean ≤ 0.03 | before 0.00919，shaped 0.00847 | 通过 | run7_bench_checklist §41 |
| `energy_resolvable` | 硬门 | 相对变化 ≥ 0.002 | 0.02515（2.52%） | 通过 | 统一测量标准 §183 |
| `cv_improvement` | 仅报告 | 不作成功判据 | 3.7628 → 3.4104（改善） | report_only | 计划 §3 |
| `b_gate_diff_cosine` | ABBA 会话 | cosine ≥ 0.8 | 不可产出 | not_applicable | 统一测量标准 §162,169-170 |
| `b_gate_beta` | ABBA 会话 | β ∈ [0.75, 1.25] | 不可产出 | not_applicable | 统一测量标准 §162,170 |
| `b_gate_diff_snr` | ABBA 会话 | diff_snr ≥ 6 | 不可产出 | not_applicable | 统一测量标准 §162,169 |
| `b_gate_two_block` | ABBA 会话 | cosine ≥ 0.8 且 rms_ratio ∈ [0.7, 1.4] | 不可产出 | not_applicable | 统一测量标准 §170 |
| `b_gate_pair_analog_supplementary` | 补充项 | 无冻结阈值，仅报告 | 不可用（`available=false`） | supplementary | — |

**汇总**：`hard_failures = ["ee_40x40"]`，`overall_pass = false`。

### 2.1 EE 失败判读说明

- 40×40 EE 是计划指定的**唯一硬门**：`before 0.05268` vs `shaped 0.05136`，shaped 未达到 before，判据明确不满足。
- `ee_relative_change = +0.0252` 为**相对变化幅度**（`abs(ΔEE)/EE_before`，见编排脚本 `compute_pair_metrics`），方向由 `ee_delta = −0.00133` 给出：本次 EE 为**下降 2.52%**，不是改善。
- `energy_resolvable` 门通过（2.52% ≥ 0.2%）意味着差异已达到可分辨量级，因此 EE 失败不是「噪声淹没、无差异」，而是**可分辨的下降**。
- 两个变体总能量：before 61236.2 → shaped 58369.0（下降约 4.7%），与 EE 下降方向一致。

### 2.2 B-gate 各项来源与不可产出理由

冻结 B-gate（统一测量标准 §4.1）要求**同方向、同幅值的 ± 扰动差分**及两块一致性（cosine / β / diff_snr / 两块 rms_ratio）。G1 配对只有「0 相位 → 闭环整形相位」两个状态，不含 ± 成对扰动结构，因此四项按冻结口径一律标 `not_applicable`，不猜测、不替代。

- 补充类比项 `b_gate_pair_analog` 以「模型预测差分 vs 实测差分」计算 cosine/β/diff_snr，但本次 `predicted_shaped` 与 `predicted_before` 的差分集中在模型 263×263 分析窗四周、量级约 0.01，而实测差分是半幅全帧 972×1296 上的空间重分布，二者形状与尺度不可比，脚本如实记 `available=false`；该项**不是**冻结 B-gate，仅供审计。
- 真实 B-gate 须另立独立 ± 扰动 ABBA 会话产出；本轮硬门失败后按纪律停手，未开展该会话。

## 3. 逐对结论

| 对 | 全部门禁通过？ | 实验系统效果结论 |
|---|---|---|
| G1（before → shaped） | 否：`ee_40x40` 失败，其余硬门通过 | **不能下实验系统整形效果结论**。CV 虽改善但按计划不作成功判据；EE 为可分辨下降。不放松门禁、不重定阈值。 |

预注册计划的蕴含关系为「**全门禁通过 ⇒ 实验系统效果**」。G1 未满足该前提，因此结论只能是「本配对未通过验证」，不得表述为「有效」或「部分有效」。

## 4. 执行偏差与限制（如实记录，不改变上述结论）

1. **采集位深/画幅与检查点不一致**：本次配对采集为 **8 bit（满量程 255）、半幅 972×1296**（binning=2 的设备持久残留），而检查点标定与暗帧库为 **12 bit、全幅 2592×1944**（全幅原点 [1228, 1100] 的一半恰为半幅实测质心 [613, 552]，证实 2× 尺度关系）。两个变体内部条件完全一致，配对内的 EE 对比与位深/画幅无关；但与探针阶段（12 bit，0.08 ms 峰值 2236）的绝对 counts 不可跨批次直接比较。后续批次应复位 binning=1 以与检查点画幅一致。
2. **未扣暗场**：本配对两个变体共用同一背景基底，未使用按序列号归档的暗帧库（补充项 `available=false`）。由于比较在配对内进行且两个变体基底相同，不影响相对结论。
3. **编排脚本退出码非 0**：证据全部落盘后，脚本在判读汇总日志处因日志格式化风格混用（loguru 的 `{}` 占位与标准 logging 的 `%` 格式化）抛出 `TypeError`，退出码为 1。崩溃发生在采集、判读、设备释放及全部 JSON/NPZ 写入**之后**，不影响数据完整性与本报告结论；采集日志可见 `overall_pass=false`、两个变体各 5 帧、slot-28。
4. **SN 标识差异**：相机 SN 预校验请求值与设备枚举回读值在本环境中被替换为不同的脱敏占位文本，但枚举设备数 = 1、按 SN 打开成功（`sn_match=true`、`ok=true`）、`cam_id=0` 对应唯一设备，物理设备无歧义（型号 `MER2-507-23GM NIR`，IP 169.254.220.100）。

## 5. 设备占用与释放

- 占用设备：SLM #1（`22030108`，1064 nm，面板 1920×1200）+ 大恒 CCD（唯一枚举设备）。
- 会话开始前行星光路六步探测已通过（证据：`data/capture/closed_loop_shaping_ab_20261207_g1/step0_optical_path/20261207_050024Z/optical_path_record.json`）。
- 释放证据：`data/capture/closed_loop_shaping_ab_20261207_g1/release.json` 记 `released=true`、`release_error=null`、`released_at_utc=2026-12-07T05:48:47Z`、`residual_slm_processes.count=0`。
- 离线复核：仓库内无 `bench.lock`；`tasklist /m SLMFunc.dll` 无匹配进程。**设备占用已全部报告并释放。**

## 6. 证据清单

全部证据位于 `data/capture/closed_loop_shaping_ab_20261207_g1/`：

| 文件 | 内容 |
|---|---|
| `args.json` | 本次运行参数 |
| `camera_serial_preverify.json` | SDK 唯一枚举 + 按 SN 打开预校验（ok=true） |
| `session.json` | 会话口径、耗时、释放、总体判定 |
| `frames.npz` | 两个变体原始帧栈 `before` / `shaped`，各 5 帧 972×1296 |
| `shaped_phase_control_grid.npy` / `shaped_phase_meta.json` | 下发相位控制网格与优化/预测审计 |
| `gates.json` | 逐指标与逐门禁判读（含来源行号、verdict） |
| `release.json` | 设备释放与残留进程记录 |
| `step0_optical_path/20261207_050024Z/` | 光路六步探测证据（已通过） |

---

*本报告为实测执行报告；门禁判据与阈值沿用 2026-12-04 冻结预注册计划，未作回改。主结论：G1 未通过冻结硬门，按纪律停手。*
