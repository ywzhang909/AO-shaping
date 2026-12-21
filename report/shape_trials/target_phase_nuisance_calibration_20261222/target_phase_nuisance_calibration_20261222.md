# 相机在环 nuisance 校准离线审计、修复与下一轮准入判定（2026-12-22）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/target_phase_citl_next_round_20261222.py`](../../../scripts/slm/target_phase_citl_next_round_20261222.py)
> **复现命令**:
> `python -m pytest tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py -q`
> `python data/debug/citl_nuisance_calibration_20261222/replay_frozen_metrics.py`
> `python scripts/slm/target_phase_citl_next_round_20261222.py --mode dry-run`
> **数据/关联脚本**: [`scripts/slm/target_phase_inversion_20261210.py`](../../../scripts/slm/target_phase_inversion_20261210.py)、[`tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py`](../../../tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py)、[`data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z/capture_manifest.json`](../../../data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z/capture_manifest.json)
> **运行环境**: 离线（只读已落盘采集产物与冻结 checkpoint，未占用 SLM、CCD、激光，未申请采集锁）
<!-- provenance:end -->

## 摘要

本轮在设备停机条件下审计并修复了可微反演链路中的相机在环 nuisance 校准层，并以冻结三指标口径完成离线回放。审计复现三处确定性缺陷：历史相位盘使用 384×384 控制网格，与当前冻结模型 240×240 命令网格不一致；冻结模型含非零偏置计数值，调用预测时未传清单曝光会直接报错；强度侧 nuisance 的无约束最小二乘给出物理非法的负曝光增益。三处缺陷已在核心脚本中修复并补充非负求解与可辨识性诊断，定向单测 7 项全部通过，关联回归单测 7 项通过、2 项因数据不入库而跳过。

关键结论是：修复只消除调用错误与非法参数，并未使现有数据上的 nuisance 变得可辨识。非负求解把曝光增益压到 0，条件数为 58.580977；留出形状的种子相位、真实转移整形最终相位盘与零相位经同一前向得到完全相同的三项指标，证明当前强度侧退化为零级与台基。因此本轮给出**不准入**判定：下一轮上机入口仅完成离线与模拟验证，dry-run 在采集前自动停止（退出码 2），模拟模式按冻结联合判据自动停止（退出码 6）。本轮未产生任何新的机上结论，未放宽冻结阈值，扣台基与扣零级口径仅作诊断。

## 1. 背景与本轮范围

| 项 | 内容 |
|---|---|
| 报告类型 | 软件与算法离线审计、修复及准入判定 |
| 领域 | 光束整形 / 目标远场相位生成 |
| 实验日期 | 2026-12-22 |
| 代码版本 | `7c88c960` |
| 原始数据 | 冻结 checkpoint、`run_20261210T020143Z` 采集清单与相位盘；本轮只读，未修改 |
| 冻结判据 | 三指标联合：EE_ROI 升高且核心区 CV 降低且目标 Pearson 升高；对照必须是真实转移整形最终相位盘 |
| 证据类型 | 离线分析为主；引用既有实测采集的冻结数值作为分母来源 |
| 复现状态 | 已验证（离线单测与回放均可重跑） |
| 实验结论 | 未达标（校准不可辨识，不准入上机） |
| 文档状态 | 正式 |

本轮不打开、不枚举 SLM 与相机，不修改网卡配置，不申请采集锁；全部数值来自既有数据重算。所有派生脚本、配置、日志与结果均位于 `data/debug/citl_nuisance_calibration_20261222/`，未触碰原始数据目录。

## 2. 实测确认与离线推断的边界

- **实测确认（来自既有冻结采集，非本轮新采）**：shaping 曝光 0.12 ms；冻结模型控制网格 240×240；偏置计数 0.5936147036147432，增益 1350.7047097256707，背景 4.5977619004785755，相位符号 1.0；留出形状交叉形的实测三项指标为 EE_ROI 0.262483、核心区 CV 2.015499、目标 Pearson 0.291021。
- **离线推断（本轮重算，不能当作机上成功）**：强度侧拟合结果、可辨识性诊断、同一适配前向下的模型预测指标、物理强度与实测远场的原始相关性。
- 冻结分母与冻结核心掩膜沿用既有采集，不重新估计；诊断口径（扣台基、扣零级、能量比、相关比）只并列标注，不构成翻案。

## 3. 审计发现与修复

### 3.1 控制网格不一致

历史相位盘的控制相位为 384×384，而当前冻结模型的命令网格为 240×240；原调用直接把历史相位送入冻结前向，`pupil_gate.total_phase_grid` 报命令网格与模型网格不一致。修复方式为在复指数 `exp(1j·phase)` 上做线性插值再取角度，因相位按 2π 包裹，直接对相位插值会跨 ±π 跳变。重采样后范围为 −3.1415813 至 3.1413884 rad，处于合法包裹区间；不传网格参数时保留历史 384×384 口径以兼容既有调用方。

### 3.2 曝光参数缺失

冻结模型含非零偏置计数，其预测接口要求显式给出曝光；原强度侧与渲染侧调用未传曝光，直接抛参数错误。新增清单曝光读取函数，从冻结采集清单读取并校验 0.12 ms，在物理强度、梯度反演与原生渲染三处统一传入。修复后 240×240 相位可稳定得到 221×221 物理强度图，数值有限且非负。

### 3.3 nuisance 可辨识性

原强度侧使用无约束最小二乘，在实测锚点上给出曝光增益 −165.244101，物理上非法。修复后默认改用非负最小二乘，曝光增益被压到 0，台基 12.613959、零级 192.003543、模糊宽度 0；无约束解仅保留为诊断对照，其负增益不得进入冻结判定。诊断同时返回设计矩阵条件数、列间最大绝对相关、增益正号标记、台基与零级列共线标记和可辨识标记。合成正增益锚点可被正确恢复，真实锚点仍判为不可辨识。

### 3.4 模糊顺序一致性

原设计矩阵只模糊零级列，与渲染函数先合成各加性分量再统一模糊的顺序不一致，正增益合成锚点的恢复出现明显偏差。修复后物理强度列、台基列与零级列按同一模糊核处理，合成正增益锚点的三项参数恢复误差降至 1e-3 以内，逐像素最大绝对差小于 1e-3。

## 4. 离线验证结果

### 4.1 定向单测

新增 `tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py`，覆盖网格重采样、曝光传参、非负约束、正增益可恢复、模糊顺序一致、真实锚点不可辨识、下一轮入口的无设备停止行为。关联回归单测 `tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py` 用于确认修复没有破坏既有反演登记与评测口径。

| 检查 | 命令摘要 | 退出码 | 结果 |
|---|---|---:|---|
| 定向单测 | `pytest tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py -q` | 0 | 7通过 |
| 关联回归 | `pytest tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q` | 0 | 7通过、2跳过 |
| 合并复核 | 两份单测同时运行 | 0 | 14通过、2跳过 |
| 静态检查 | `ruff check` 覆盖本轮脚本与测试 | 0 | 全部通过 |
| 冻结指标回放 | `replay_frozen_metrics.py` | 0 | 结果落盘 |

跳过的两项均因数据目录不入库导致冻结参数与评测产物缺失，属预期；本轮工作树内数据齐备，定向数据用例实际执行。

### 4.2 冻结三指标回放（未扣减口径）

真实形状锚点上的强度侧拟合质量如下，数值为单形状远场与实测帧的相关系数，仅说明拟合层行为，不代表整形成功。

| 形状 | 非负求解 Pearson | 无约束对照 Pearson | 说明 |
|---|---:|---:|---|
| 方形 | 0.603781 | 0.609127 | 两口径接近，均非达标 |
| 三角形 | 0.610744 | 0.609862 | 两口径接近，均非达标 |
| 圆形 | 0.639505 | 0.645266 | 两口径接近，均非达标 |

留出形状交叉形的冻结三指标如下。模型预测中种子相位、真实转移整形最终相位盘与零相位三行完全相同，因为非负求解后的曝光增益为 0，预测只剩台基与零级，与输入相位无关；这直接证明当前 nuisance 层不可用于判定整形优劣。

| 来源 | EE_ROI | 核心区 CV | 目标 Pearson |
|---|---:|---:|---:|
| 既有冻结实测帧 | 0.262483 | 2.015499 | 0.291021 |
| 适配后种子相位预测（模型空间） | 0.256430 | 1.178464 | 0.347465 |
| 真实转移整形最终相位盘预测（模型空间） | 0.256430 | 1.178464 | 0.347465 |
| 零相位预测（模型空间） | 0.256430 | 1.178464 | 0.347465 |

对照使用真实转移整形最终相位盘，符合冻结口径；采集批次中带转移标记的几何对照帧未被冒充为整形基线。模型空间与实测空间不可直接混算胜出关系。

### 4.3 可辨识性与物理符号诊断

| 指标 | 非负求解 | 无约束对照 |
|---|---:|---:|
| 条件数 | 58.580977 | 58.580977 |
| 列间最大绝对相关 | 0.313756 | 0.313756 |
| 曝光增益 | 0.000000 | −165.244101 |
| 台基 | 12.613959 | 13.420177 |
| 零级强度 | 192.003543 | 195.346603 |
| 可辨识 | 否 | 否 |

物理强度与实测远场的原始相关性在 262 px 半径下为方形 0.1040、三角形 −0.0009、圆形 0.0422；取负相位后未系统性改善。扣除偏置计数与否对相关性没有改变。该结果说明模型物理强度列本身对实测远场几乎没有解释力，拟合阶段的相关系数主要来自零级与台基的空间分布。

### 4.4 下一轮上机入口的无设备验证

新增单模型入口支持三种模式。dry-run 只读取冻结数据并复算校准门禁；simulate 用确定性合成帧走完采集、拟合、冻结联合判定和落盘控制流，不导入任何硬件驱动；live 需显式在线确认开关，且本轮实现只登记采集计划后立即停止，不执行采集。配置中写明目标中心与边长均按 CCD 像素解释，不得把相机正 x 方向当作空间光调制器正 x 方向。

| 模式 | 退出码 | 停止原因 | 判定 |
|---|---:|---|---|
| dry-run | 2 | 曝光增益非正，nuisance 不可辨识，禁止进入采集 | 按预期前置停止，未生成采集计划 |
| simulate | 6 | 核心区 CV 1.072817 未低于对照 1.072266；目标 Pearson 0.350055 未高于对照 0.350139 | 联合判据确实生效并自动停止 |
| live | 未运行 | 本轮设备停机，入口仅登记 | 不执行 |

## 5. 准入 verdict

**不准入下一轮上机。** 理由是前置校准门禁失败：真实锚点上曝光增益被非负约束压到 0，可辨识标记为否，模型预测对相位完全不敏感；此时任何基于冻结三指标的胜出判断都不是有效证据。修复仅解决调用错误与非法参数，不能替代可辨识性成立。

判定严格使用冻结三指标的联合规则，对照为真实转移整形最终相位盘；扣台基、扣零级、能量比等诊断口径未用于翻案，冻结阈值未放宽。本轮没有新增实测整形结论。

## 6. 剩余缺口与任务项

1. 现有冻结采集锚点不足以分离曝光增益、台基与零级；需要在光瞳几何与曝光窗口均已通过前置门禁后，设计能改变总光量而保持几何不变的锚点，才可能恢复增益。
2. 模型物理强度与实测远场原始相关性接近零，需先解决光瞳内门控与相位盘空间范围问题，再讨论强度侧校准。
3. 下一轮入口的 live 采集驱动尚未接入；设备恢复在线后需先验证设备枚举、曝光不饱和、帧能量漂移不超过 20%，再启用采集。
4. 本轮新增报告、入口脚本、定向单测和调试产物尚未登记进共享索引与溯源登记，由 lead 统一同步。

## 7. 复现命令与实际退出码

```bash
# 1) 语法与静态检查
python -m py_compile scripts/slm/target_phase_inversion_20261210.py
python -m ruff check scripts/slm/target_phase_inversion_20261210.py \
  scripts/slm/target_phase_citl_next_round_20261222.py \
  tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py
# 退出码均为 0

# 2) 定向单测与关联回归
python -m pytest tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py \
  tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py -q
# 14 passed, 2 skipped；退出码 0

# 3) 冻结三指标离线回放
python data/debug/citl_nuisance_calibration_20261222/replay_frozen_metrics.py
# 退出码 0；结果写入 replay_frozen_metrics.json

# 4) 物理符号与可辨识性诊断
python data/debug/citl_nuisance_calibration_20261222/diag_phys_sign.py
# 退出码 0；结果写入 diag_phys_sign.txt

# 5) 下一轮入口无设备验证（本轮唯一允许的入口运行方式）
python scripts/slm/target_phase_citl_next_round_20261222.py --mode dry-run
# 退出码 2：校准不可辨识，采集前停止
python scripts/slm/target_phase_citl_next_round_20261222.py --mode simulate
# 退出码 6：冻结联合判据未通过，自动停止
```

## 待登记条目（由 lead 同步）

本轮新增报告与脚本尚未登记进共享索引与溯源登记，以下条目需由 lead 同步，本车道不擅自修改共享索引、`report/README.md` 与 provenance 登记：

- 报告：`report/shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md`
- 脚本：`scripts/slm/target_phase_citl_next_round_20261222.py`
- 修改脚本：`scripts/slm/target_phase_inversion_20261210.py`
- 单测：`tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py`
- 产物：`data/debug/citl_nuisance_calibration_20261222/replay_frozen_metrics.json`、`data/debug/citl_nuisance_calibration_20261222/next_round_config.json`、`data/debug/citl_nuisance_calibration_20261222/pytest_final.txt`、`data/debug/citl_nuisance_calibration_20261222/next_round_dryrun_final.txt`、`data/debug/citl_nuisance_calibration_20261222/next_round_simulate_final.txt`
