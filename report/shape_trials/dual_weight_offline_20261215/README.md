# 双权重交替闭环离线批量回灌验证报告（2026-12-15）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/dual_weight_offline_20261215.py`](../../../scripts/slm/dual_weight_offline_20261215.py)
> **数据/关联脚本**: [`tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py`](../../../tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py)
> **运行环境**: 离线；未打开或占用SLM/CCD/激光；回放帧取自data/debug/slm_transfer/20261026_094555/capture的validation分割存储帧
> **说明**: 双权重交替闭环离线批量回灌；数据流完整，相位优化权重判据通过，留出集不劣化判据在第二轮失败；设计阈值未冻结项标为未定；不构成真实闭环采纳证据。
<!-- provenance:end -->

## 摘要

本轮按设计文档完成双权重交替闭环的离线批量回灌：相位优化权重在冻结前向模型上每轮批量产生8个相位，共2轮；慢速交替下，上一轮正向模型更新完成后才重建下一轮优化器；正向预测权重用存量留出样本重拟合；最后按设计文档§4.2逐项核验判据。全程纯离线CPU，未接触SLM、CCD、激光，未发布共享权重，未改写原始数据，未提交。

结果分层如下：
- 数据流与格式闭环完整：`status=complete`、`device_touched=false`、`latest_model_published=false`；回放目录重建12行留出样本，相位批次以现有记录器格式落盘并带逐文件哈希。
- 相位优化权重判据通过：2轮共16个相位的逐步CV全部单调不增，且末值不高于起值。
- 闭环单调性未检出反弹：轮均CV由0.23034降至0.22196，但设计§6反弹阈值未冻结，只能记未定。
- 回灌数据不劣化判据在第二轮失败：第一轮重拟合使留出集相对L1由0.6000降至0.5495，第二轮重拟合又由0.5495升至0.5869。
- 前向保真目标阈值缺失：设计文档要求从既有基线存档冻结相对L1阈值，该存档无相对L1度量，故该项只能标未定。

**关键限定**：回放帧属于存量样本自身的源相位，不是相位优化权重产出相位在SLM上的实测远场。本结果只验证双权重数据流与判据执行，不能作为真实闭环采纳证据。

## 1. 方法

### 1.1 依据与边界

设计口径来自`../../../../../../../../beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md`§2.2、§4、§5.1。本轮只执行离线层；设备层受SLM #1硬件放行与光瞳内门控约束，不在本轮范围。

相位优化权重（A权）使用`DifferentiableUniformityOptimizer`在`FrozenDefocusForward`上做可微步，目标为方形均匀度掩膜；每轮以`gs_seed`得到同一起点，再用固定随机种子生成平滑扰动，得到8个不同但同分布的起点相位。每步记录`policy_cv`，并检查逐步CV单调性。

正向预测权重（B权）使用`PhysicalForwardFit`，经既有拟合入口`fit.main()`做8步物理重拟合，每轮重拟合输出到独立目录；不调用共享`latest`发布。慢速交替：一轮8个相位全部优化完成后才触发一次B权重拟合，下一轮A权重新加载新的冻结参数构造优化器，避免在A权优化中途更换前向模型。

### 1.2 数据流与落盘

- S0：预检数据集与检查点可用性；本脚本任何模式均不打开设备，`--mode live`直接拒绝。
- S1：每轮运行8个相位的A权优化，记录初始/末尾CV、SHA-256与单调性。
- S2：用存量`validation`分割行重建回放目录，逐文件保留哈希并写入合成完成标记；A权相位批次使用现有`Recorder`格式写入`a_phases_dir`，角色标为`a_phase_rad`，并带`phase_rad_sha256`。回放帧不是A权相位的实测帧，这一点写入报告与元数据。
- S3：以当前冻结检查点为起点，在回放目录上做8步物理重拟合；每轮结束后把重拟合目录作为下一轮A权的前向模型。
- S4：在同一留出集上比较拟合前后的逐行Pearson、相对L1与相对L2，并按§4.2输出判据状态。

原始数据`data/debug/slm_transfer/20261026_094555/`只读引用，`manifest.json`的SHA-256为`38cb0b7e09b7f44e8510d1f8202327e375b7ec10b48d9fcdce79d66f65f9ccd3`。派生输出位于`data/debug/dual_weight_offline_20261215/20261215T154325Z/`，含`report.json`、`replay_capture/`、两轮`round_00/`与`round_01/`的相位批次和重拟合目录。

## 2. 单元测试

新增定向测试文件`tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py`，覆盖：
- 每轮相位数的8–16口径校验；
- A权批量相位起点互异、有限且平滑；
- `cv_monotonic`对反弹的识别；
- `judge_criteria`的通过、失败、未冻结三态及反弹标记；
- 真实检查点上8个A权相位的可微优化与单调性；
- `Recorder`格式相位落盘的清单字段与哈希一致性；
- 真实存量回放目录上B权留出保真度（12行留出样本）；
- `live`模式拒绝且不接触设备。

执行命令与结果：

```bash
.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py -q
```

退出码0，汇总行`8 passed in 21.64s`。另回归运行既有双权重测试：

```bash
.venv\Scripts\python.exe -m pytest tests/ao_shaping/algorithm/signal_processing/test_dual_weight_offline_sim.py tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py -q
```

退出码0，汇总行`17 passed in 56.47s`。本机测试输出如夹带Windows进程退出期`0xc0000139`告警，不影响上述退出码与汇总行。

## 3. 回灌结果

执行命令：

```bash
.venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --mode offline --rounds 2 --phases-per-round 8 --a-steps 3 --b-iterations 8 --span 160 --out data/debug/dual_weight_offline_20261215/20261215T154325Z
```

退出码0，`report.json`顶层`status=complete`、`device_touched=false`、`rounds=2`、`phases_per_round=8`、`latest_model_published=false`。预检`dataset_ok=true`、`checkpoint_ok=true`、`g1_released=null`、`g2_configured=false`、`live_allowed=false`。

| 轮次 | 相位数 | CV起点范围 | CV末值范围 | 轮均CV | 逐步单调 | 重拟合迭代 | 重拟合损失 |
|---|---|---|---|---|---|---|---|
| 第0轮 | 8 | 0.2460–0.2584 | 0.2256–0.2339 | 0.23034 | 8/8通过 | 8 | 0.32712 |
| 第1轮 | 8 | 0.2343–0.2408 | 0.2197–0.2244 | 0.22196 | 8/8通过 | 8 | 0.34701 |

B权留出集保真度（`n_held_out=12`）：

| 时点 | 检查点 | Pearson中位数 | 相对L1中位数 | 相对L2中位数 |
|---|---|---|---|---|
| 第0轮拟合前 | 原始冻结检查点 | 0.9177 | 0.6000 | 0.4105 |
| 第0轮拟合后 | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合前 | `round_00/fit_b` | 0.8488 | 0.5495 | 0.5316 |
| 第1轮拟合后 | `round_01/fit_b` | 0.8047 | 0.5869 | 0.6123 |

数据流核对：S2回放目录含源清单34行、`validation`回放12行；相位批次每轮8个`.npy`，清单中`role=a_phase_rad`并含`phase_rad_sha256`；两轮重拟合均写入独立目录，未写共享`latest`。

## 4. 判据核验

| 判据 | 设计§4.2口径 | 本轮结果 | 状态 |
|---|---|---|---|
| A均匀度收敛 | `policy_cv`单调下降且不超过目标CV | 16/16相位逐步单调不增，末值均不高于起值 | 通过；但目标CV阈值未冻结，未判绝对达标 |
| 闭环单调性 | 相邻两轮`policy_cv`不反弹 | 轮均CV 0.23034→0.22196，未检出反弹 | 未定；反弹阈值未冻结 |
| B前向保真 | `forward_fidelity`相对L1不高于目标 | 末轮相对L1 0.5495→0.5869；目标阈值缺失 | 未定；基线存档无相对L1 |
| 回灌数据有效 | B重拟合后留出集相对L1不升 | 第0轮0.6000→0.5495，第1轮0.5495→0.5869 | 第1轮失败 |
| 非真实闭环 | 不接触设备且不冒充实测 | `device_touched=false`，回放帧属源相位 | 通过 |

判读：本轮证明离线数据流可端到端执行、A权优化在冻结前向上稳定收敛；但连续两轮在同一留出集上重复重拟合出现第二轮留出L1反弹，属于设计§6所指的过拟合早期信号。另因回放帧与A权相位不匹配，B权留出指标只反映对存量源相位样本的拟合外推，不代表新相位上的实测增益。

## 5. 局限与下一步

1. **回放非实测**：A权产出的16个相位没有对应实测远场；S2使用的是存量`validation`样本的源相位帧。真实闭环验证需待SLM #1硬件放行与光瞳内门控完成后另立采集计划执行。
2. **阈值未冻结**：设计§4.2中A目标CV与B前向保真相对L1目标均未冻结，报告只给出数值与可执行判据，未替设计补写阈值。
3. **重复重拟合风险**：第二轮留出L1反弹表明同数据多轮重拟合需要早停、正则或更独立的留出集；当前12行留出样本同时充当回放来源与非训练评估集，独立性不足。
4. **下一步**：先补齐干净基线相对L1口径并冻结阈值；把回放源与评估留出拆成互斥集合并加入重复帧估计噪声；在硬件放行后按8–16相位/轮的最小闭环采集计划验证A权相位实测远场回灌，再依据真实远场判据决定是否采纳。

## 附：溯源登记建议（待主代理统一执行）

本轮未修改`scripts/_common/provenance.py`、`report/README.md`与报告索引。建议登记项：

```python
"report/shape_trials/dual_weight_offline_20261215/README.md": ReportProvenance(
    script=HANDWRITTEN,
    command=r".venv\Scripts\python.exe scripts/slm/dual_weight_offline_20261215.py --mode offline --rounds 2 --phases-per-round 8",
    environment="离线CPU；未打开或占用SLM/CCD/激光；回放帧取自data/debug/slm_transfer/20261026_094555/capture的validation分割存储帧",
    note="双权重交替闭环离线批量回灌；A判据通过，留出集不劣化判据第二轮失败，未冻结阈值标未定；不构成真实闭环采纳证据。",
    extra_scripts=(
        "scripts/slm/dual_weight_offline_20261215.py",
        "scripts/slm/dual_weight_loop_20261214.py",
        "tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py",
    ),
)
```
