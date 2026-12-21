# 双权重闭环离线判据阈值冻结与复核登记（2026-12-17）

> **GitHub issue**: #266（闭环双权重整形设计立项：可微相位优化权重 × 正向预测权重交替交互） — 本计划服务该 issue 的 §4.2 判据阈值冻结与离线复核。
> **kind**: data-collection
> **采集目的**：仅离线，从 #266 干净基线存档派生并冻结「A 目标 CV」与「B 前向保真相对 L1」两项阈值，再以冻结阈值逐项复核 S0–S4 离线回灌，判定双权重闭环离线判据是否成立。
> **门禁**：两项阈值以本文件登记为冻结（2026-12-17），不加人为余量、取中位数；复核未达按失败记录，不事后调阈值或换统计量；不因报告落地或时间流逝关闭 issue。
> **设备声明**：纯离线 CPU 回放，不打开或占用 SLM/CCD/激光，不建 `bench.lock`，不启动任何设备脚本；本文件不构成设备启动或占用授权。
> **当前状态**：阈值已冻结；复核使用新产物目录独立重跑，结果见第 5 节与结题报告。

## 1. 干净基线存档（阈值唯一来源）

- 命令：`.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z --rounds 1`
- 存档：`data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json`（`data*` 被 `.gitignore` 忽略，仅本地存档）
- 关键字段：`schema=ao_shaping.dual_weight_offline_batch/1`、`generated_utc=2026-12-17T01:23:21.779387+00:00`、`status=complete`、`device_touched=false`、`rounds=1`、`phases_per_round=8`、`seed=20261215`、`a_steps=3`、`a_lr=0.02`、`a_cap=0.1`、`exposure_ms=0.2`、`b_iterations=8`、`b_patience=8`、`b_min_delta=1e-4`、`b_learn_lowfreq=false`、`span=160`、`replay_source_split=train`、`eval_holdout_split=validation`、`replay_holdout_disjoint=true`
- 数据集：`data/debug/slm_transfer/20261026_094555/capture`，`dataset_sha256=38cb0b7e09b7f44e8510d1f8202327e375b7ec10b48d9fcdce79d66f65f9ccd3`（manifest 34 行：calibration 10 / train 12 / validation 12）
- 初始冻结前向 checkpoint：`data/debug/slm_transfer/20261026_094555/fit`（`frozen_parameters.json`，`grid_size=128`），SHA256=`562028fe71a3dcf44e9e6a9193322b1dc18a1b4d5aac5f032494cbf411b9c395`
- 第 0 轮 B 重拟合：`round_00/fit_b`，`b_rounds_adopted=[true]`；留出集（validation，n=12）相对 L1 由 `0.6000237917599613` 降至 `0.5494762523881709`

## 2. 基线分布（逐样本 / 逐相位，可复算）

### 2.1 B 前向保真相对 L1（干净基线初始冻结前向，validation 留出 n=12）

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

- `relative_l1`：median=0.6000237917599613，mean=0.690650907052929，min=0.45643718131462796，max=1.1567209601607966，P25=0.48755522943717267，P50=0.6000237917599613，P75=0.770061751075811
- `pearson`：median=0.9177489855999239；`relative_l2`：median=0.41049673919209045

### 2.2 A 目标 CV（干净基线第 0 轮 8 个相位）

| 相位 | cv_initial | cv_final | 逐步单调不增 |
|---:|---:|---:|:---:|
| 0 | 0.25154559866478748 | 0.22956463907866956 | true |
| 1 | 0.25371009879381073 | 0.23117602653681846 | true |
| 2 | 0.24989363523621416 | 0.22849747186270125 | true |
| 3 | 0.25525023479712405 | 0.23182024143372046 | true |
| 4 | 0.25295471008716525 | 0.23150395000653348 | true |
| 5 | 0.25841581671090219 | 0.23390677093366308 | true |
| 6 | 0.25246773145347201 | 0.23061842826329340 | true |
| 7 | 0.24601975342722998 | 0.22563307959020132 | true |

- `cv_final`：median=0.23089722740005592，mean=0.23034007596320011，min=0.22563307959020132，max=0.23390677093366308，P25=0.22929784727467747，P50=0.23089722740005592，P75=0.23158302286333021
- `cv_final` 全部 8/8 相位逐步单调不增且终值不高于初始；`cv_final_mean=0.2303400759632001`

## 3. 冻结阈值与推导公式（2026-12-17 冻结，无余量）

| 项 | 冻结公式 | 代入基线 | 冻结值 |
|---|---|---:|---:|
| A 目标 CV | `T_A = median(cv_final_1..8)` | `(0.2306184282632934 + 0.23117602653681846) / 2` | **0.23089722740005592** |
| B 前向保真相对 L1 | `T_B = median(relative_l1_1..12)` | `(0.58742732820176102 + 0.61262025531816156) / 2` | **0.6000237917599613** |

- 两项均取干净基线存档分布中位数，`margin=0.0`；判定 `≤` 使用容差 `1e-9`，仅吸收浮点抖动。
- 代码登记：`scripts/slm/dual_weight_offline_20261215.py` 常量 `FROZEN_A_CV_TARGET`、`FROZEN_B_RELATIVE_L1_TARGET`、`FROZEN_THRESHOLD_SOURCE`、`FROZEN_THRESHOLD_TOL`；每次 `report.json` 写入 `frozen_thresholds`。
- 可复算命令（读存档即可，无需重跑模型）：
  ```powershell
  .venv\Scripts\python.exe -c "import json, numpy as np; p=json.load(open('data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json', encoding='utf-8')); cv=[x['cv_final'] for x in p['rounds_detail'][0]['per_phase']]; print(repr(float(np.median(cv))), repr(float(p['holdout_initial_relative_l1'])))"
  ```

## 4. 复核判定口径（采集/复核前冻结）

| 判据 | 冻结口径 | 通过条件 | 未达处理 |
|---|---|---|---|
| A 均匀度收敛 | `T_A=0.23089722740005592` | 所有相位 `cv_final ≤ T_A + 1e-9`，且逐步 CV 非增、终值不高于初始 | 记 `fail`，不调阈值 |
| B 前向保真 | `T_B=0.6000237917599613` | 最终采纳冻结前向在 validation 留出集的 `relative_l1_median ≤ T_B + 1e-9`（同时记录初始前向） | 记 `fail`，不调阈值 |
| 闭环单调性 | 反弹阈值未冻结 | 仅报告是否反弹，维持 `undetermined` | 不扩权 |
| 回灌数据有效 | 初始→最终采纳前向留出集相对 L1 不升 | 保持既有口径 | 记为失败 |
| 非实机回放 | `device_touched=false` | 保持既有口径 | 不得声称闭环采纳证据 |

**零余量后果预先声明**：中位数阈值天然把基线自身 8 个相位分成两半，干净基线即有 4/8 相位 `cv_final > T_A`（相位 1/3/4/5），确定性地复用同一基线重跑仍会 > `T_A`。因此 A 判据在冻结阈值下按逐相位全过口径将如实判 `fail`；B 判据初始值等于 `T_B`、终值 `0.5494762523881709 ≤ T_B` 判 `pass`。上述结果不因是否好看而修改阈值、统计量或判据口径。

## 5. 复核命令与产物

- 复核命令：`.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --out data/debug/dual_weight_frozen_verify_20261217/<ts> --rounds 1`
- 复核存档：`data/debug/dual_weight_frozen_verify_20261217/20261217T014544Z/report.json`
- 结题报告：`report/shape_trials/dual_weight_frozen_verify_20261217/README.md`（登记 `scripts/_common/provenance.py::REPORTS` 与 `report/README.md`）
- 复核逐项判定：见结题报告与 `report.json` 的 `verdict`、`frozen_thresholds` 字段。
- 复核结论（2026-12-17）：A 均匀度收敛 **fail**（8/8 相位逐步单调且终值不高于初始，但 4/8 相位 `cv_final > T_A`：相位 1、3、4、5）；B 前向保真 **pass**（留出集相对 L1 中位数 `0.6000237917599613 → 0.5494762523881709 ≤ T_B`）；闭环单调性 **undetermined**（单轮无反弹可检，反弹阈值仍未冻结）；回灌数据有效 **pass**；非实机回放 **pass**（`device_touched=false`）。逐相位数值与干净基线一致，未调阈值、未换统计量。

## 6. 边界

- 仅离线验证数据流与判据执行；存量回放帧属于其自身源相位，A 产相位无对应实测远场，不构成真实闭环采纳证据，也不构成设备启动授权。
- 不修改既有冻结预注册文档与历史报告；仅在原设计文档追加本登记指向说明。
- 本文件登记后阈值冻结，复核未达即按失败记录；不因报告落地或时间流逝关闭 issue。
