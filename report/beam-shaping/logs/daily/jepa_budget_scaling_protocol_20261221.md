# 任务B黑箱预算扩展实验协议（冻结于运行前）

**日期**：2026-12-21
**范围**：纯离线仿真，未连接或占用 SLM、CCD、变形镜或激光
**关联主报告**：`report/shape_trials/jepa_offline_task_b_dm_wfless_20261218.md`
**关联补充报告**：`report/shape_trials/jepa_offline_supplement_20261219/README.md`
**冻结代码说明**：`docs/slm/jepa_code_freeze_20261218.md`
**冻结协议**：`docs/slm/jepa_offline_protocol_20261217.md`

---

## 1. 目的

既有任务B主报告把「24 次黑箱调用预算」列为 JEPA 臂落后于成对扰动 SPGD 的首要瓶颈，但该判断只来自单预算点：B1、B2、B3、B4 都在 24 次调用下比较，无法区分「预算不足」与「表示/控制器本身效率更低」。

本实验只改变**黑箱调用预算**，在三个预算档上重放同一套冻结臂，回答一个预先登记的问题：

> 把预算从 24 次提高到 48、96 次后，B3（AC-JEPA）与 B4（无动作条件消融）相对 B1（成对扰动 SPGD）的差距是否缩小到不可分辨？

该问题不改变既有主报告的 H0 判定，也不构成翻案；它是主报告 §5「瓶颈诊断」的独立扩展。

## 2. 与既有冻结实验的关系

- 环境、测试划分、评分函数、动作编码、臂定义、超参数均沿用冻结版本，不做修改。
- 唯一被覆盖的配置字段是 `budget_steps`（B1/B2 的 `BaselinesBConfig` 与 B3/B4 的 `ArmsBConfig`）。
- B3/B4 不重新训练：从补充报告交付的冻结权重加载（`weights/manifest_seed0.json`），并在加载时校验 SHA-256 与 `split_sha256`。
- B0 平场在全部预算档下仍只做一次观测，增量必须严格为 0，作为屏幕一致性自检。
- 24 次档必须逐行复现冻结 `supplement_task_b_disturbances/clean` 的 B3/B4 结果；若最大绝对差超过 `1e-9`，立即停止并排查，不进入 48/96 档。
- 新产物写入独立目录，不覆盖、不改写任何既有产物。

### 2.1 复现锚点的选取与登记（运行前修订）

首次完整运行在 24 次档锚点校验处中止（`EXIT=1`），排查结论与修订如下，属**运行前**的锚点修订，未修改任何预算档、臂、指标或统计门槛：

- 冻结主报告运行（`data/debug/jepa/task_b_seed0_rerun`）在进程内训练 B3/B4，其权重与补充报告导出的冻结权重（`manifest_seed0.json`）不是同一份：B0/B1/B2 两处逐行完全一致，B3 最大差 0.0249、B4 最大差 0.0110（ΔStrehl，20 个场景）。
- 本实验按 §2 从 `manifest_seed0.json` 加载 B3/B4，因此与 `supplement_task_b_disturbances/clean` 同源同权重；该目录的 `rows.csv` 与补充报告归档 `raw/task_b/clean/<arm>/rows.csv` 逐字节相同（SHA-256 一致）。
- 锚点因此改为 `data/debug/jepa/supplement_task_b_disturbances/clean`。此修订只改变被比对的既有产物，不改动任何实验条件；24 次档必须与其逐行一致（`atol = 1e-9`，比较 `delta_strehl`、`final_objective`、`calls`）。

## 3. 环境与划分

- 环境：`TaskBEnv`，配置从 `data/debug/jepa/task_b_seed0_rerun/config.json` 的 `env_config` 读取。
- 测试划分：`data/debug/jepa/task_b_data/splits.json`，测试集 20 个场景。
- 划分哈希：`4d50b9253cc6192b9f849b4c9f5d9a0fb9b5cb344c5d70cc08e6c004ecc50022`。
- 场景族：`disc` 与 `ring`；静态与动态 tier 均包含在 20 个测试场景内。
- 设备：CUDA（若不可用则回退 CPU，并在产物中记录）。
- 随机种子：0–4，共 5 个评估种子；每个（预算、臂、场景、种子）组合独立运行。
- 评估种子只控制臂内随机性（B1/B2 的扰动方向、B3/B4 的规划采样）；B3/B4 的训练权重固定为 seed 0，因此本实验不覆盖训练种子方差，报告中必须明确标注。

## 4. 预算档

| 档位 | `budget_steps` | 说明 |
|---|---:|---|
| 冻结档 | 24 | 与主报告一致，作为复现锚点 |
| 扩展档一 | 48 | 2 倍预算 |
| 扩展档二 | 96 | 4 倍预算 |

预算按**付费黑箱调用**计数：`env.reset` 的初始观测不计费；B1/B2 每次探测计 1 次；B3/B4 每步规划后的实测动作计 1 次。B3/B4 的规划本身不额外计入黑箱预算，但实际运行会记录 `calls` 与 `episode_calls`，报告中并列给出。

## 5. 臂与配置

| 臂 | 构造 | 预算来源 |
|---|---|---|
| B0 平场 | `FlatArm` | 忽略预算，固定 1 次观测 |
| B1 成对扰动 SPGD | `SpgdArm` | `BaselinesBConfig.budget_steps` |
| B2 随机搜索 | `RandomSearchArm` | `BaselinesBConfig.budget_steps` |
| B3 AC-JEPA | 冻结权重加载 | `ArmsBConfig.budget_steps` |
| B4 无动作条件 JEPA | 冻结权重加载 | `ArmsBConfig.budget_steps` |

B1/B2 的 `spgd_lr`、`spgd_modes`、`spgd_sigma`、`random_sigma` 与 B3/B4 的 `planning_candidates`、`planning_horizon`、`proposal_sigma`、`goal_frames` 等全部保持冻结值；除 `budget_steps` 外不允许任何调参。

## 6. 运行协议

- 运行入口：`scripts/ml/jepa/budget_scaling_task_b.py`。
- 输出根目录：`data/debug/jepa/budget_scaling_task_b/`。
- 每个（预算、臂）组合输出 `rows.json`、`rows.csv`、`summary.json`；根目录输出 `config.json`、`run.log`、`summary.json`。
- 运行顺序固定为预算 `24 → 48 → 96`，臂顺序固定为 `B0 → B1 → B2 → B3 → B4`，种子顺序 `0 → 1 → 2 → 3 → 4`。
- 每次运行写入新的 run 目录；若目录已存在则拒绝覆盖。
- 全程记录每步 trace（Strehl、目标函数、残余 RMS、电压最大绝对值），供收敛与稳定性分析。

## 7. 指标

主指标与主报告一致：

- `delta_strehl = final_strehl − start_strehl`，由注入相位真值计算，仅用于评估。
- `final_objective` 与 `objective_gain = final_objective − start_objective`。
- `calls`（付费调用数）、`episode_calls`、`per_step_latency_ms`。
- `iters_to_strehl_0.75`（若达到）、`strehl_trace_std`、`residual_rms_rad`。
- 派生效率指标：`delta_strehl_per_call = delta_strehl / calls`，仅作诊断，不替代主指标。

统计单元为（场景，评估种子）配对，每个预算档 20 × 5 = 100 个配对。

## 8. 统计与分析

- 档内检验：各臂相对 B0 与相对 B1 的配对 Wilcoxon 符号秩检验（双侧），族内（同一预算、同一参照系）做 Holm-Bonferroni 校正。
- 跨预算检验：同一臂在 48 vs 24、96 vs 24、96 vs 48 的配对检验，族内 Holm 校正。
- 次级诊断：B3 − B4（动作条件是否带来增益），不纳入 Holm 族，只报告原始 `p` 与 `dz`。
- 效应量：配对差均值 / 配对差标准差（Cohen's dz）。
- 收敛：每个预算档按 trace 步序号取各 episode 的中位 Strehl。

## 9. 预设判定（运行前登记）

以「可分辨差异」定义：`Holm p < 0.05` 且 `|dz| >= 0.3`。在此基础上：

- **R1 差距可由预算解释**：96 次档 B3、B4 相对 B1 均不可分辨，且 B1 相对 B3/B4 的优势在 96 次档也消失。
- **R2 预算不足以翻盘**：96 次档 B3、B4 相对 B1 仍可分辨地更差，且 96 次档差距不低于 24 次档差距的 80%。
- **R3 混合**：差距缩小但未达到不可分辨，或不同 tier/族方向不一致。

三种结果都按实测报告，不因结果调整预算档、臂、指标或统计门槛。若 R1 成立，必须在报告中明确它只推翻「24 次预算下差距完全由预算造成」这一解释，不改变主报告在 24 次档的 H0 判定；若 R2 成立，则主报告的预算瓶颈判断需要收窄为「预算不足以解释全部差距」。

## 10. 复现命令

```bash
.venv/Scripts/python.exe scripts/ml/jepa/budget_scaling_task_b.py \
  --device cuda \
  --splits data/debug/jepa/task_b_data/splits.json \
  --weights report/shape_trials/jepa_offline_supplement_20261219/weights \
  --out data/debug/jepa/budget_scaling_task_b
```

分析：

```bash
.venv/Scripts/python.exe scripts/ml/jepa/analyze_budget_scaling.py \
  --root data/debug/jepa/budget_scaling_task_b \
  --out report/shape_trials/jepa_budget_scaling_20261221
```

## 11. 变更控制

- 本文件在首次运行前冻结；运行开始后不得修改预算档、臂、指标、统计门槛或判定规则。
- 任何实现修正必须在新目录重跑全部预算档，并在报告中说明修正前后的差异；不得只重跑有利档位。
- 首次完整运行在锚点校验处中止后，按 §2.1 修订了被比对的既有产物（锚点目录），其余条款不变；该修订先于任何 48/96 档产物产生。
- 本实验不占用物理设备，不产生任何实机性能声明。
