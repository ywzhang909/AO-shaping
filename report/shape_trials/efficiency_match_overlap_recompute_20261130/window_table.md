# 效率匹配两份旧结果的统一窗口口径复算

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/efficiency_match_overlap_recompute_20261130.py`](../../../scripts/slm/efficiency_match_overlap_recompute_20261130.py)
> **复现命令**: `python scripts/slm/efficiency_match_overlap_recompute_20261130.py --out-dir report/shape_trials/efficiency_match_overlap_recompute_20261130`
> **运行环境**: 离线（只读已落盘效率匹配 JSON，无 SLM / CCD / 激光）
> **说明**: 两份旧效率匹配结果按统一窗口口径复算：逐字段 diff=0；窗口几何一致（r0=48, r1=60, sep=59.1，交叠率 0.2718，干净窗上限乘子 0.7282）；shaping eta_s 全部为负（-0.10 ~ -0.18），不得作为效率证据，判定 undeterminable。
<!-- provenance:end -->

- 生成时间（UTC）：2026-11-30T01:17:18+00:00
- 分析脚本：`scripts\slm\efficiency_match_analyze_20261123.py`
- HEAD：`8fb0ec706bda0ef066be2b542d595af2b3a5992b`

## 1. 复算校对

| run | 重跑 | bootstrap | seed | max_abs_diff | 不一致字段 |
|---|---|---|---|---|---|
| 20261123_050735Z | 是 | 2000 | 0 | 0.0 | 0 |
| 20261127_effmatch_unified_0p04 | 是 | 2000 | 0 | 0.0 | 0 |

## 2. 窗口与占比

| run | r0 | r1 | sep | 交叠率 | 干净窗上限乘子 | S0/F0 | G0/F0 | G1/F0 | F0 | 稳定 flat 数 |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261123_050735Z | 48.0 | 60.0 | 59.1 | 0.271780 | 0.728220 | 0.9727 | 0.5461 | 0.5421 | 649699.2 | 1 |
| 20261127_effmatch_unified_0p04 | 48.0 | 60.0 | 59.1 | 0.271780 | 0.728220 | 0.9532 | 0.5143 | 0.5723 | 388109.7 | 6 |

## 3. 同 ROI 配对逐轮

| run | pass | shaping 帧 | eta_s | eta_d | eta_d x 面积上限 | d = eta_s - eta_d |
|---|---|---|---|---|---|---|
| 20261123_050735Z | 1 | 1:shaping#0 | -0.102509 | 0.540130 | 0.393333 | -0.642639 |
| 20261123_050735Z | 1 | 1:shaping#1 | -0.108187 | 0.552811 | 0.402568 | -0.660998 |
| 20261123_050735Z | 2 | 2:shaping#0 | -0.104833 | 0.530156 | 0.386070 | -0.634989 |
| 20261123_050735Z | 2 | 2:shaping#1 | -0.182958 | 0.545198 | 0.397024 | -0.728156 |
| 20261127_effmatch_unified_0p04 | 1 | 1:shaping#0 | -0.127546 | 0.628331 | 0.457563 | -0.755877 |
| 20261127_effmatch_unified_0p04 | 1 | 1:shaping#1 | -0.139269 | 0.580839 | 0.422978 | -0.720108 |
| 20261127_effmatch_unified_0p04 | 2 | 2:shaping#0 | -0.127950 | 0.552125 | 0.402068 | -0.680075 |
| 20261127_effmatch_unified_0p04 | 2 | 2:shaping#1 | -0.168055 | 0.527963 | 0.384473 | -0.696018 |

| run | mean eta_s | mean eta_d | mean eta_d x 上限 | mean d | CI95 | sd eta_s | sd eta_d | 判定 | 门禁 |
|---|---|---|---|---|---|---|---|---|---|
| 20261123_050735Z | -0.124622 | 0.542074 | 0.394749 | -0.666695 | [-0.706777, -0.638814] | 0.055243 | 0.010636 | undeterminable | drift_rounds、energy_out_of_range、group_sd |
| 20261127_effmatch_unified_0p04 | -0.140705 | 0.572314 | 0.416771 | -0.713019 | [-0.740912, -0.688046] | 0.028358 | 0.033582 | undeterminable | energy_out_of_range、group_sd |

## 4. 排除记录

### 20261123_050735Z

- journal 条目：19；被跳过的非帧事件：{'cooldown_after_dark': 1, 'cooldown_after_flat_post': 1, 'cooldown_after_dark_r2': 1}
- 暗帧（能量口径不可用）：['dark', 'dark_r2']
- 饱和帧：无
- flat 帧总数 6，因漂移剔除 5，进入 F0 均值 1；剔除名单：['1:flat_mid#0', '1:flat_post#0', '1:flat_pre#0', '2:flat_mid#0', '2:flat_pre#0']

### 20261127_effmatch_unified_0p04

- journal 条目：19；被跳过的非帧事件：{'cooldown_after_dark': 1, 'cooldown_after_flat_post': 1, 'cooldown_after_dark_r2': 1}
- 暗帧（能量口径不可用）：['dark', 'dark_r2']
- 饱和帧：无
- flat 帧总数 6，因漂移剔除 0，进入 F0 均值 6；剔除名单：无

## 5. 跨跑结论（由数值算出）

- 冻结几何一致：True；干净窗乘子：[0.7282197236721006]
- `eta_s` 全部为负：True
- `|mean d| <= match_abs_d`：False
- 判定集合：['undeterminable']
- 可作为效率证据：False
- 边界：clean_cap_multiplier 为面积口径上限；交叠区通量密度高于窗均值，真实干净份额不高于 eta_d x cap。
