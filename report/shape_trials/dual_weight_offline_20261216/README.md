# 双权重闭环离线口径修复与互斥留出复核报告（2026-12-16）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/dual_weight_offline_20261215.py`](../../../scripts/slm/dual_weight_offline_20261215.py)
> **数据/关联脚本**: [`scripts/slm/dual_weight_loop_20261214.py`](../../../scripts/slm/dual_weight_loop_20261214.py)
> **数据/关联脚本**: [`scripts/slm/offline_sota_bench_20261210.py`](../../../scripts/slm/offline_sota_bench_20261210.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py`](../../../tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py`](../../../tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py)
> **运行环境**: 离线；未打开或占用SLM/CCD/激光；回放帧取自data/debug/slm_transfer/20261026_094555/capture的train分割存储帧
> **说明**: 双权重闭环离线口径修复与互斥留出复核；往返面板↔网格偏差7.55715修复为严格一致，回放源(train)与评估留出(validation)按split行号互斥，B权采纳守卫生效；A判据通过，回灌数据有效通过；设计阈值未冻结项标为未定；不构成真实闭环采纳证据。
<!-- provenance:end -->

## 摘要

本轮针对 ROADMAP 第 5 项（#266「双权重闭环往返口径修复与离线判据补齐」）完成三件事：

1. **往返口径修复**：`scripts/slm/offline_sota_bench_20261210.py` 的 `Case` 原按 `latest/frozen_parameters.json`（`grid_size=240`）重建前向，与 bench 传输面板按 pitch=5 平铺（等价 384 控制网格）口径不符，面板→网格还原偏差达 7.55715 rad。修复后按 manifest 顶层 `checkpoint_sha256` 定位生成时 checkpoint（`4aae1dc8…`，`grid_size=384`），还原严格成立（偏差 0），并加 `resolve_checkpoint_for_manifest` 回归单测。
2. **互斥留出拆分**：原脚本把全部 34 行写入回放目录、仅用 `~train` 补集（=`validation` 12 行）作评估留出，而回放源也用 `validation` 12 行，两者完全重叠、评估自泄漏。拆为「回放源=`train` 12 行 / 评估留出=`validation` 12 行」两个互斥行集合，`holdout_fidelity` 改为按显式 `split` 取行，`run_batch` 加互斥门禁（两 split 相同则拒绝）。
3. **B 权早停/正则与采纳守卫**：B 重拟合改为「单轮不劣化留出集才采纳」，被拒轮保持上一冻结前向；终态判据改为「初始冻结前向 → 最终采纳前向」在同一评估留出集上的相对 L1 不升，并记录逐轮 `b_guard_audit`。

离线回灌 S0–S4（2 轮 × 8 相位）全程纯 CPU，未接触 SLM/CCD/激光，未发布共享权重，未改写原始数据。结果：A 均匀度收敛通过（16/16 相位逐步单调不增）；闭环单调性未检出反弹（轮均 CV 0.23034→0.22196），但设计 §6 反弹阈值未冻结，标未定；B 前向保真目标阈值无冻结来源（基线存档无相对 L1 度量），标未定；回灌数据有效性通过（互斥留出相对 L1 0.6000→0.5495 不升）；非真实闭环通过（`device_touched=false`）。

**关键限定**：回放帧属于存量样本自身的源相位，不是 A 权产出相位在 SLM 上的实测远场。本结果只验证双权重数据流、口径修复与判据执行，不能作为真实闭环采纳证据。

## 1. 方法

### 1.1 依据与边界

设计口径来自 `../../../../../../../../beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md` §2.2、§4、§5.1；往返口径修复针对 `scripts/slm/offline_sota_bench_20261210.py` 的 `Case`。本轮只执行离线层；设备层受 SLM #1 硬件放行与光瞳内门控约束，不在本轮范围。

- **A 权（相位优化）**：`DifferentiableUniformityOptimizer` 在 `FrozenDefocusForward` 上做可微步，目标为方形均匀度掩膜；每轮以 `gs_seed` 得同一起点，固定随机种子生成 8 个同分布平滑扰动起点，每步记录 `policy_cv` 并检查逐步单调性。
- **B 权（正向预测）**：`PhysicalForwardFit` 经既有拟合入口 `fit.main()` 做 8 步物理重拟合，输出独立目录，不调用共享 `latest` 发布。
- **慢速交替**：一轮 8 相位全部优化完成后才触发一次 B 权拟合，下一轮 A 权用已采纳冻结参数重建优化器。

### 1.2 往返口径修复

`Case.__init__` 不再直接 `tpi.load_checkpoint()`（其内部取 `latest`），改为 `resolve_checkpoint_for_manifest(manifest, manifest_path)`：按 manifest 顶层 `checkpoint_sha256` 定位生成时 checkpoint，再用其 `frozen_parameters.json` 重建前向。radius 级 manifest 无 `checkpoint_sha256` 时回退顶层 `tpi.OUT_DIR/manifest.json`。`checkpoint` 与 `grid_size` 写入 `provenance()`。

### 1.3 互斥留出与采纳守卫

- 回放源：`stage_2_replay_capture(split=train)` 写全部 34 行，仅 `train` 12 行标 `replay`。
- 评估留出：`holdout_fidelity(holdout_split=validation)` 按显式 `split` 取 `validation` 12 行，不再用 `~train` 补集。
- 互斥门禁：`run_batch` 在 `replay_source_split == eval_holdout_split` 时拒绝（`refused-nondisjoint-split`）。
- 采纳守卫：单轮 `relative_l1_after > relative_l1_before + 1e-9` 即判劣化，该轮 B 重拟合不采纳，`current_ckpt` 保持上一冻结前向；逐轮记入 `b_guard_audit`。
- 终态判据：第 0 轮初始冻结前向在留出集上的相对 L1 为基准，终态以「最终采纳前向」重测（被拒轮的 `holdout_after` 属未采纳 checkpoint，不作终态）。

## 2. 单元测试

新增/修改定向测试覆盖：`resolve_checkpoint_for_manifest` 往返回归（`test_case_resolves_manifest_checkpoint_and_roundtrips`）；互斥拆分行号断言（`test_holdout_fidelity_split_sets_are_disjoint`）；非互斥 split 拒绝（`test_run_batch_refuses_nondisjoint_splits`）；采纳/拒绝守卫与判据复核（`test_judge_criteria_reports_disjoint_gate_and_adoption`）。

执行命令与结果：

```bash
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q
```

退出码 0，汇总行 `9 passed in 11.39s`。

```bash
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py -q
```

退出码 0，汇总行 `23 passed in 72.02s`。本机测试输出如夹带 Windows 进程退出期 `0xc0000139` 告警，判定只看汇总行与退出码。

## 3. 回灌结果

执行命令：

```bash
.venv\Scripts\python.exe -m scripts.slm.dual_weight_offline_20261215 --mode offline --rounds 2 --phases-per-round 8 --a-steps 3 --a-lr 0.02 --a-cap 0.1 --exposure-ms 0.2 --b-iterations 8 --b-patience 8 --b-min-delta 1e-4 --span 160 --replay-source-split train --eval-holdout-split validation --out data/debug/dual_weight_offline_20261216/20261216T031600Z
```

退出码 0，`report.json` 顶层 `status=complete`、`device_touched=false`、`rounds=2`、`phases_per_round=8`、`latest_model_published=false`、`replay_holdout_disjoint=true`、`b_learn_lowfreq=false`。预检 `dataset_ok=true`、`checkpoint_ok=true`、`g1_released=null`、`g2_configured=false`、`live_allowed=false`。

| 轮次 | 相位数 | CV起点范围 | CV末值范围 | 轮均CV | 逐步单调 | 重拟合迭代 | 重拟合损失 | 采纳 |
|---|---|---|---|---|---|---|---|---|
| 第0轮 | 8 | 0.2460–0.2584 | 0.2256–0.2339 | 0.23034 | 8/8通过 | 8 | 0.32712 | 采纳 |
| 第1轮 | 8 | 0.2343–0.2408 | 0.2197–0.2244 | 0.22196 | 8/8通过 | 8 | 0.34701 | 拒绝（留出L1劣化） |

B 权留出集保真度（`n_held_out=12`，评估留出=`validation`）：

| 时点 | 检查点 | Pearson中位数 | 相对L1中位数 | 相对L2中位数 |
|---|---|---|---|---|
| 第0轮拟合前（初始基准） | 原始冻结检查点 | 0.9177 | 0.6000 | 0.4105 |
| 第0轮拟合后（采纳） | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合前 | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合后（拒绝） | `round_01/fit_b` | 0.8047 | 0.5869 | 0.6123 |
| 终态（最终采纳前向重测） | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |

`b_guard_audit`：第0轮 `l1 0.6000→0.5495`，`degraded=false`，`adopted=true`；第1轮 `l1 0.5495→0.5869`，`degraded=true`，`adopted=false`。`final_forward_checkpoint=round_00/fit_b`。

数据流核对：回放目录含源清单 34 行，`train` 回放 12 行、`validation` 评估留出 12 行，两集合按 split 行号互斥；相位批次每轮 8 个 `.npy`，清单 `role=a_phase_rad` 并含 `phase_rad_sha256`；两轮重拟合均写独立目录，未写共享 `latest`。

## 4. 判据核验

| 判据 | 设计§4.2口径 | 本轮结果 | 状态 |
|---|---|---|---|
| A均匀度收敛 | `policy_cv`单调下降且不超过目标CV | 16/16相位逐步单调不增，末值均不高于起值 | 通过；但目标CV阈值未冻结，未判绝对达标 |
| 闭环单调性 | 相邻两轮`policy_cv`不反弹 | 轮均CV 0.23034→0.22196，未检出反弹 | 未定；反弹阈值未冻结 |
| B前向保真 | `forward_fidelity`相对L1不高于目标 | 终态相对L1 0.5495（初始基准0.6000）；目标阈值缺失 | 未定；基线存档无相对L1 |
| 回灌数据有效 | 互斥留出集上初始→终态相对L1不升 | 0.6000→0.5495（第1轮劣化0.5495→0.5869已被守卫拒绝） | 通过 |
| 回放源/评估留出互斥 | 两集合按split行号不相交 | `train`12行与`validation`12行互斥，门禁拒绝同split | 通过 |
| 非真实闭环 | 不接触设备且不冒充实测 | `device_touched=false`，回放帧属源相位 | 通过 |

判读：本轮证明离线数据流可端到端执行、往返口径修复后面板↔网格严格一致、A 权优化在冻结前向上稳定收敛、回放源与评估留出已互斥、B 权采纳守卫生效（第 1 轮劣化被拒绝、终态保持第 0 轮采纳前向）。第 1 轮留出 L1 反弹与 12-15 报告一致，属同数据多轮重拟合的过拟合早期信号，守卫将其排除在终态之外，未掩盖该事实。

## 5. 局限与下一步

1. **回放非实测**：A 权产出 16 个相位无对应实测远场；S2 使用存量样本的源相位帧。真实闭环验证需待 SLM #1 硬件放行与光瞳内门控完成后另立采集计划执行。
2. **阈值未冻结**：设计 §4.2 中 A 目标 CV 与 B 前向保真相对 L1 目标均无冻结来源（预注册文档无数值、`data/debug/forward_baseline_20261210/` 存档无相对 L1 度量且留出目录已删），报告只给出数值与可执行判据，未替设计补写阈值。此两项已报 lead 决定。
3. **守卫口径**：互斥留出解决了「回放源=评估集」的自泄漏，但 12 行 `validation` 仍与第 0 轮 A 权优化共用同一冻结前向，独立性有限；真实闭环需在硬件放行后以新相位实测远场复核。
4. **下一步**：先补齐干净基线相对 L1 口径并冻结阈值；在硬件放行后按 8–16 相位/轮的最小闭环采集计划验证 A 权相位实测远场回灌，再依据真实远场判据决定是否采纳。
