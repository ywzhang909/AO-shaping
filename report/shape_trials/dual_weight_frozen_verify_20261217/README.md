# 双权重闭环离线判据阈值冻结与复核报告（2026-12-17）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/dual_weight_offline_20261215.py`](../../../scripts/slm/dual_weight_offline_20261215.py)
> **数据/关联脚本**: [`scripts/slm/dual_weight_loop_20261214.py`](../../../scripts/slm/dual_weight_loop_20261214.py)
> **数据/关联脚本**: [`scripts/slm/offline_sota_bench_20261210.py`](../../../scripts/slm/offline_sota_bench_20261210.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py`](../../../tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py`](../../../tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py)
> **运行环境**: 离线；未打开或占用SLM/CCD/激光；回放帧取自data/debug/slm_transfer/20261026_094555/capture的train分割存储帧
> **说明**: 双权重闭环判据阈值冻结与离线复核；A目标CV与B相对L1仅由干净基线存档派生取中位数、不加余量，冻结A=0.23089722740005592、B=0.6000237917599613；复核A如实fail（4/8相位高于中位数目标）、B pass，回灌数据有效，闭环单调性仍标未定；不构成真实闭环采纳证据或设备启动授权。
<!-- provenance:end -->

## 摘要

本报告落实 #266 判据阈值冻结裁决（2026-12-17）：阈值只由一轮干净基线存档派生，取中位数、不加人为余量，冻结后以独立产物目录重跑 S0–S4 离线回灌并逐项复核。

- **冻结来源**：干净基线存档 `data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json`（`--rounds 1`，8 相位，种子 20261215，`device_touched=false`）。
- **冻结阈值**：A 目标 CV `T_A=0.23089722740005592`（干净基线 8 相位 `cv_final` 中位数）；B 前向保真相对 L1 `T_B=0.6000237917599613`（干净基线 validation 留出 n=12 的 `relative_l1` 中位数）。登记见 [`issue266_dual_weight_threshold_freeze_20261217.md`](../../beam-shaping/logs/plans/issue266_dual_weight_threshold_freeze_20261217.md)。
- **复核结果（`data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z`，1 轮 × 8 相位，`device_touched=false`）**：
  - A 均匀度收敛：**fail** — 8/8 相位逐步单调不增且终值不高于初始，但 4/8 相位 `cv_final > T_A`（相位 1、3、4、5）。这是「取基线中位数、不加余量」的直接后果；干净基线自身即 4/8 高于中位数，确定性重跑复现同一分布。按裁决如实记录失败，不调阈值、不换统计量。
  - B 前向保真：**pass** — 最终采纳冻结前向在 validation 留出集相对 L1 中位数 `0.6000237917599613 → 0.5494762523881709 ≤ T_B`。
  - 回灌数据有效：**pass** — 初始→终态留出集相对 L1 不升，回放源 `train` 与评估留出 `validation` 互斥。
  - 闭环单调性：**undetermined** — §6 反弹阈值未冻结；复核对仅 1 轮，`round_cv_means=[0.2303400759632001]`，无相邻轮可比较。
  - 非实机回放：**pass** — `device_touched=false`。

**关键限定**：回放帧属于存量样本自身的源相位，A 权产出相位无对应实测远场。本结果只验证阈值执行、离线数据流与判据复核，不构成真实闭环采纳证据，也不构成设备启动授权。

## 1. 依据与方法

### 1.1 依据

判据口径沿用 `../../../../../../../../beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md` §4.2（原表不改写，仅追加指向冻结登记的说明）；阈值冻结值由 2026-12-17 lead 裁决规则自干净基线存档派生：**不加人为余量、取中位数**；复核未达按失败记录，不事后调阈值或换统计量。

### 1.2 代码登记

`scripts/slm/dual_weight_offline_20261215.py` 新增并写入每次 `report.json`：

- 常量 `FROZEN_A_CV_TARGET=0.23089722740005592`、`FROZEN_B_RELATIVE_L1_TARGET=0.6000237917599613`、`FROZEN_THRESHOLD_TOL=1e-9`、`FROZEN_THRESHOLD_SOURCE`。
- `judge_criteria` 的 A 判据：所有相位逐步 CV 非增、终值不高于初始，且每相位 `cv_final ≤ T_A + 1e-9`；B 判据：终态采纳冻结前向在评估留出集 `relative_l1_median ≤ T_B + 1e-9`。两项判定值与冻结来源写入 `verdict` 与顶层 `frozen_thresholds`。
- 闭环单调性仍保持 `undetermined`（反弹阈值未冻结）；回灌数据有效与非实机回放保持既有口径。

## 2. 干净基线存档与分布

### 2.1 存档与配置

- 命令：`.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z --rounds 1`
- 存档：`data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json`（`data*` 被 `.gitignore` 忽略，仅本地存档）
- 关键字段：`schema=ao_shaping.dual_weight_offline_batch/1`、`generated_utc=2026-12-17T01:23:21.779387+00:00`、`status=complete`、`device_touched=false`、`rounds=1`、`phases_per_round=8`、`seed=20261215`、`a_steps=3`、`a_lr=0.02`、`a_cap=0.1`、`exposure_ms=0.2`、`b_iterations=8`、`b_patience=8`、`b_min_delta=1e-4`、`b_learn_lowfreq=false`、`span=160`、`replay_source_split=train`、`eval_holdout_split=validation`、`replay_holdout_disjoint=true`
- 数据集：`data/debug/slm_transfer/20261026_094555/capture`，`dataset_sha256=38cb0b7e09b7f44e8510d1f8202327e375b7ec10b48d9fcdce79d66f65f9ccd3`（manifest 34 行：calibration 10 / train 12 / validation 12）
- 初始冻结前向 checkpoint：`data/debug/slm_transfer/20261026_094555/fit`（`grid_size=128`），SHA256=`562028fe71a3dcf44e9e6a9193322b1dc18a1b4d5aac5f032494cbf411b9c395`
- 第 0 轮 B 重拟合：`round_00/fit_b`，`b_rounds_adopted=[true]`

### 2.2 B 前向保真相对 L1（validation 留出 n=12）

| 样本文件 | relative_l1 | pearson | relative_l2 |
|---|---:|---:|---:|
| `sample_0012.npz` | 0.45643718131462796 | 0.97330967608724761 | 0.24044374388165823 |
| `sample_0013.npz` | 0.47059964986093816 | 0.95071989348807495 | 0.30777649327682044 |
| `sample_0014.npz` | 0.67750820701573577 | 0.92071515145643190 | 0.40867598809364003 |
| `sample_0018.npz` | 0.58742732820176102 | 0.86908809967600875 | 0.48705655153458571 |
| `sample_0019.npz` | 0.68917617321322056 | 0.93317126051751764 | 0.35798254847206201 |
| `sample_0020.npz` | 1.15672096016079660 | 0.82486359512515273 | 0.61104837346484331 |
| `sample_0024.npz` | 0.47850845998003777 | 0.96926848576546332 | 0.24213902865487602 |
| `sample_0025.npz` | 0.49057081925621759 | 0.91478281974341602 | 0.41231749029054088 |
| `sample_0026.npz` | 1.12294466885494670 | 0.83406028773174490 | 0.64592251210736351 |
| `sample_0030.npz` | 0.53257869679512115 | 0.96198013418549599 | 0.26922431055488899 |
| `sample_0031.npz` | 0.61262025531816156 | 0.87473010686085073 | 0.48761867149736865 |
| `sample_0032.npz` | 1.01271848466358240 | 0.86105555726093708 | 0.60304998312272728 |

- `relative_l1`：median=0.6000237917599613，mean=0.690650907052929，min=0.45643718131462796，max=1.1567209601607966，P25=0.48755522943717267，P75=0.770061751075811
- `pearson` median=0.9177489855999239；`relative_l2` median=0.41049673919209045

### 2.3 A 目标 CV（干净基线第 0 轮 8 相位）

| 相位 | cv_initial | cv_final | 逐步单调不增 | 相对 `T_A` |
|---:|---:|---:|:---:|:---:|
| 0 | 0.25154559866478748 | 0.22956463907866956 | true | ≤ 目标 |
| 1 | 0.25371009879381073 | 0.23117602653681846 | true | **> 目标** |
| 2 | 0.24989363523621416 | 0.22849747186270125 | true | ≤ 目标 |
| 3 | 0.25525023479712405 | 0.23182024143372046 | true | **> 目标** |
| 4 | 0.25295471008716525 | 0.23150395000653348 | true | **> 目标** |
| 5 | 0.25841581671090219 | 0.23390677093366308 | true | **> 目标** |
| 6 | 0.25246773145347201 | 0.23061842826329340 | true | ≤ 目标 |
| 7 | 0.24601975342722998 | 0.22563307959020132 | true | ≤ 目标 |

- `cv_final`：median=0.23089722740005592，mean=0.23034007596320011，min=0.22563307959020132，max=0.23390677093366308，P25=0.22929784727467747，P75=0.23158302286333021
- 8/8 相位逐步单调不增且终值不高于初始；`cv_final_mean=0.2303400759632001`

## 3. 冻结阈值与推导

| 阈值 | 推导公式 | 代入干净基线 | 冻结值 |
|---|---|---:|---:|
| A 目标 CV `T_A` | `median(cv_final_1..8)` | `(0.2306184282632934 + 0.23117602653681846) / 2` | **0.23089722740005592** |
| B 前向保真相对 L1 `T_B` | `median(relative_l1_1..12)` | `(0.58742732820176102 + 0.61262025531816156) / 2` | **0.6000237917599613** |

- `margin=0.0`；判定 `≤ 阈值 + 1e-9`，容差只吸收浮点抖动。
- 可复算命令：`.venv\Scripts\python.exe -c "import json, numpy as np; p=json.load(open('data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json', encoding='utf-8')); cv=[x['cv_final'] for x in p['rounds_detail'][0]['per_phase']]; print(repr(float(np.median(cv))), repr(float(p['holdout_initial_relative_l1'])))"`
- 零余量后果：中位数阈值必然把基线自身 8 个相位分成两半，A 判据在逐相位全过口径下按定义会对干净基线自身判 fail（4/8 相位高于中位数）。

## 4. 冻结阈值复核

### 4.1 命令与存档

```bash
.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z --rounds 1
```

退出码 0；复核存档 `data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z/report.json` 顶层 `status=complete`、`device_touched=false`、`rounds=1`、`phases_per_round=8`、`replay_source_split=train`、`eval_holdout_split=validation`、`replay_holdout_disjoint=true`、`b_rounds_adopted=[true]`、`latest_model_published=false`；`verdict.frozen_thresholds` 记录 `A_target_cv=0.23089722740005592`、`B_forward_relative_l1=0.6000237917599613`、`tolerance=1e-9`、`margin=0.0` 与基线来源路径。

### 4.2 复核数值

- A 逐相位 `cv_final`（8 相位）：[0.22956463907866956, 0.23117602653681846, 0.22849747186270125, 0.23182024143372046, 0.23150395000653348, 0.23390677093366308, 0.2306184282632934, 0.22563307959020132]；与干净基线逐项相等；8/8 `cv_monotonic=true`；中位数 0.23089722740005592（= `T_A`）。
- B 前向保真（validation 留出 n=12）：初始 `relative_l1_median=0.6000237917599613`（= `T_B`），终态 `0.5494762523881709`；`pearson_median` 0.9177489855999239 → 0.8487938608616008，`relative_l2_median` 0.41049673919209045 → 0.5315829402360439；`b_guard_audit` 单轮 `adopted=true`、`degraded=false`。

### 4.3 判据逐项

| 判据 | 冻结口径 | 复核结果 | 状态 |
|---|---|---|---|
| A 均匀度收敛 | 逐步 CV 非增、终值不高于初始，且每相位 `cv_final ≤ T_A + 1e-9` | 8/8 单调且终值≤初始；4/8 相位高于 `T_A`（相位 1、3、4、5） | **fail** |
| 闭环单调性 | §6 反弹阈值未冻结 | 单轮 `round_cv_means=[0.2303400759632001]`，`rebound_detected=false` | undetermined |
| B 前向保真 | 终态采纳冻结前向 `relative_l1_median ≤ T_B + 1e-9` | `0.5494762523881709 ≤ 0.6000237917599613`（初始等于 `T_B`） | **pass** |
| 回灌数据有效 | 初始→终态留出集相对 L1 不升 | `0.6000237917599613 → 0.5494762523881709`，`not_worse=true`；`replay_holdout_disjoint=true` | **pass** |
| 非实机回放 | `device_touched=false` | `false`，回放帧属源相位 | **pass** |

判读：B 权采纳守卫在净下降的基线上台格并保持终态下降；回放源/评估留出互斥与阈值执行均按冻结口径工作。A 判据在无余量中位数阈值下如实失败（4/8 相位高于目标），未通过调阈值、换分位数或选择性报告规避；该项按失败记录。闭环单调性因反弹阈值未冻结且单轮无可比相邻轮，仍保持未定。

## 5. 单元测试与回归

新增/更新定向用例（`tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py`）：`test_judge_criteria_three_states` 断言 A/B 冻结目标与通过/失败/未定三态、A 高于目标如实 fail、显式覆盖仅测试判据分支；新增 `test_frozen_thresholds_match_clean_baseline_archive` 从基线存档复算中位数与冻结常量一致，并断言冻结阈值应用于干净基线自身时 A fail（4/8）、B pass。注释已同步三态说明。

执行命令与结果：

```bash
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q
```

汇总行 `33 passed in 89.81s (0:01:29)`，退出码 0。溯源定向回归 `tests/ao_shaping/scripts/test_report_provenance.py -q -k dual_weight_frozen_verify_20261217` 汇总行 `4 passed, 1514 deselected in 1.14s`，退出码 0；`scripts/sync_report_provenance.py --check` 输出 `check: clean`，退出码 0（未登记清单仅既有 `dev_history` 等与本报告无关项）。本机测试输出如夹带 Windows 进程退出期 `0xc0000139` 告警，判定只看汇总行与退出码。

## 6. 局限与下一步

1. **A 目标未达**：在「基线中位数、零余量」冻结规则下，A 目标 CV 等于基线中位数，逐相位全过判据必然对同分布重跑判 fail；这是判据与阈值规则的直接冲突，应作为失败记录上报，若要获得可过目标需另行预注册非中位数口径，不得事后修改。
2. **回放非实测**：A 权产出 8 个相位无对应实测远场；S2 使用存量样本的源相位帧。真实闭环验证仍待 SLM #1 硬件放行与光瞳内门控完成后另立采集计划。
3. **闭环单调性未冻结**：反弹阈值尚无预注册数值，本轮保持 `undetermined`；后续若做多轮真实回灌，应在采集前冻结该阈值。
4. **数据存档仅本地**：干净基线与复核产物位于 `data/debug/`（`.gitignore` 忽略），本报告与计划文档登记路径、命令与可复算数值；如需长期保存须另行归档。

## 7. 复现记录

- 干净基线：`.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z --rounds 1` → EXIT=0
- 冻结复核：`.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z --rounds 1` → EXIT=0
- 定向单测：`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q` → 汇总行 `33 passed in 89.81s (0:01:29)`，PYTEST_EXIT=0
- 溯源定向回归：`.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q -k dual_weight_frozen_verify_20261217` → 汇总行 `4 passed, 1514 deselected in 1.14s`，PYTEST_EXIT=0
- 溯源索引一致性：`.venv\Scripts\python.exe scripts/sync_report_provenance.py --check` → `check: clean`，EXIT=0
- 语法检查：`.venv\Scripts\python.exe -m py_compile scripts/slm/dual_weight_offline_20261215.py tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py` → PYCOMPILE_EXIT=0
