# JEPA 自监督表征与冻结相位/远场目标对齐审计

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/ml/jepa/audit_frozen_alignment.py`](../../../scripts/ml/jepa/audit_frozen_alignment.py)
> **数据/关联脚本**: [`scripts/ml/jepa/single_model_entry.py`](../../../scripts/ml/jepa/single_model_entry.py)
> **数据/关联脚本**: [`tests/ao_shaping/ml/jepa/test_frozen_metrics.py`](../../../tests/ao_shaping/ml/jepa/test_frozen_metrics.py)
> **运行环境**: 离线；无设备会话、无采集锁，未打开SLM/相机；只读已落盘相位盘与冻结指标，产物在data/debug/jepa_offline_audit_20261222/。
> **说明**: JEPA自监督表征与冻结相位/远场目标对齐审计。离线GO、上机NO-GO，冻结verdict=FAIL未翻案；无新实测，未用JEPA原生指标替代冻结门禁。
<!-- provenance:end -->

- 日期：2026-12-22
- 范围：纯离线。不打开 SLM / 相机 / 激光，不枚举设备，不申请采集锁，不采集。
- 判定口径：冻结三指标 EE_ROI、核心区 CV、Pearson 联合同向；阈值不放宽。
- 对照基线：真实 transfer shaping final 相位盘对应的存档实测帧；blaze 几何对照与零相位不得冒充基线。

## 摘要

JEPA 自监督表征车间的原生评价（尺度不变的 `correlation` / `efficiency` / `shape_sum_delta` / `ΔStrehl`）与现行冻结门禁不是同一口径。本次审计把真实 transfer 参考帧按冻结口径复算，确认两项实测事实：①联合门禁在全部存档帧上均不通过，唯一未过项是 EE_ROI（远低于 0.5），而 CV 与 Pearson 已过；②JEPA 原生相关系数与冻结 Pearson 数值相同、但原生效率用窗口分母而冻结 EE 用冻结全帧分母，两者不可互换。扣台基或扣零级后的数值仅作诊断并列，不构成翻案。

离线复算与单测、上机单模型入口均已补齐并以离线方式实跑通过；因此本报告的准入判定为：**GO（仅限离线代码/测试/入口准备准入），NO-GO（上机采集与冻结判据翻案不准入）**。

## 一、现行现状与最优路线

冻结门禁的权威原语是 `src/ao_shaping/algorithm/signal_processing/multishape_objective.py` 的 `ShapeObjective` / `image_metrics`。既有 JEPA 离线协议使用 `src/ml/zernike/metrics.py` 的 `roi_shape_terms` / `per_sample_beam_metrics`，任务 B 另用 Strehl / ΔStrehl，均为尺度不变或 ROI 可变口径。正确路线不是替换判据，而是把两套指标放在同一批存档实测帧上并列，冻结门禁始终以原语复算为准；JEPA 原生数值仅作诊断解释，不声明通过。

真实 transfer 参考相位盘为：

- 弧度盘：`data/debug/target_phase_offzero_20261211/phases/{cross,star}_transfer_phase_rad.npy`，SHA-256 与采集运行登记逐字匹配。
- 灰度盘：`data/debug/target_phase_tool_20261211/phases/{cross,star}_transfer_gray993.npy`，灰度 0–993 解码回弧度后与弧度盘的平均 wrapped 误差 <0.0016 rad，为同一相位的不同表示。

`plan_a_*_transfer_gray.npy` / `_3_transfer` 为 blaze 几何对照，不是真实 transfer shaping final，已在上机入口配置中列入 `excluded`。

## 二、离线实跑命令与结果

以下命令均在仓库根目录、PowerShell 下执行，Python 解释器为 `.venv\Scripts\python.exe`。

1. 冻结三项复算审计：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/ml/jepa/audit_frozen_alignment.py
   ```
   退出码 0；输出 `verdict=FAIL shapes=2 kinds=3 gate_uses_diagnostics=False`。

2. 新增冻结口径单测：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/ao_shaping/ml/jepa/test_frozen_metrics.py
   ```
   退出码 0；5 passed。

3. JEPA 离线测试全集：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest tests/ao_shaping/ml/jepa -q -p no:cacheprovider
   ```
   退出码 0；汇总行 `61 passed, 86 warnings in 166.06s`，`PYTEST_EXIT=0`。输出夹带的 `Windows fatal exception: code 0xc0000139` 转储为进程退出阶段偶发告警，不作为失败判据。

4. 上机单模型入口，默认 dry-run：

   ```powershell
   $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/ml/jepa/single_model_entry.py
   ```
   退出码 0；`preflight=True rejected=0 device_touched=False`。

5. 仅预览上机命令，未给人工放行：

   ```powershell
   .\.venv\Scripts\python.exe scripts/ml/jepa/single_model_entry.py --execute
   ```
   退出码 0；仍为 `mode=dry-run`，未构造 device-ready 产物。

6. 无设备模拟设备测试：

   ```powershell
   .\.venv\Scripts\python.exe scripts/ml/jepa/single_model_entry.py --simulate-device
   ```
   退出码 0；`device_touched=False`，生成 19 个已知真值线性相机探针文件，非实测光路、非采集。

7. 反向门禁核验（临时把 EE 阈值改为 0.3）：

   ```powershell
   .\.venv\Scripts\python.exe scripts/ml/jepa/single_model_entry.py --config data/debug/jepa_offline_audit_20261222/_config_threshold_drift.json
   ```
   退出码 1；`rejected=['frozen_thresholds_unchanged']`，证明阈值漂移在上机前被阻断。核验后已重跑默认配置恢复干净产物。

## 三、关键数值（冻结三项，双线性采样 + 冻结分母）

窗口坐标 `camera_xy` 为 CCD 浮点 xy，`map_coordinates` 以 `[row=y, col=x]`、`order=1` 双线性采样；整数截断会漂移（既有复核中 cross transfer Pearson 从 0.632082 漂到 0.583059），禁止采用。冻结分母来自 `capture_manifest.json:frozen_denominators`，`total_energy=76532272.0`，`flat_core_mean_by_shape.cross=15.098573409336012`、`.star=15.104507607940072`。坐标语义为 `CCD_xy_not_SLM_xy`，目标中心 `[1654.8, 1107.1]`、边长 600 CCD px。

| 形状 | 帧 | EE_ROI | CV | Pearson | 三项联合 |
| --- | --- | --- | --- | --- | --- |
| cross | transfer | 0.0024209 | 0.2687346 | 0.6320822 | 不通过 |
| cross | inversion | 0.0024754 | 0.3213497 | 0.6459390 | 不通过 |
| cross | zero | 0.0017554 | 0.0496140 | -0.0098104 | 不通过 |
| star | transfer | 0.0064737 | 0.1297665 | 0.6362266 | 不通过 |
| star | inversion | 0.0064792 | 0.1354055 | 0.6333619 | 不通过 |
| star | zero | 0.0054857 | 0.0509425 | -0.0108025 | 不通过 |

阈值：EE_ROI ≥ 0.5、CV ≤ 1.5、Pearson ≥ 0.5。全部帧唯一未过项为 EE_ROI；CV 与 Pearson 均过。与存档 `live/audit.json` 的最大漂移为 0.0e+00（容差 1e-6）。

### 诊断并列（不参与判定，不构成翻案）

四边 128 px 条带中位数估计台基约 15 ADU。扣台基后 cross transfer 的 EE 从 0.0024209 变为 0.0006999、CV 0.2687→0.2687、Pearson 0.6321→0.6473；零级圆盘能量占比约 0.6%–1.3%。这些数值只用于解释与定位，冻结判定始终采用上表未扣除口径；任何扣减口径都不得推翻上表 verdict。

JEPA 原生口径并列：cross transfer 的 `native_correlation=0.6321` 与冻结 Pearson 一致，但 `native_efficiency=0.0738` 使用窗口总能量分母，与冻结 EE_ROI=0.0024209 不同源，不可互换或替代。

## 四、实测确认与离线推断

**实测确认**：上表冻结三项来自 2026-12-11 存档实测帧，相位盘 SHA 与运行登记一致；灰度盘与弧度盘为同一相位表示；双线性复算与存档复核零漂移。

**离线推断**：①JEPA 冻结权重 A5（`ebb6f7f8…`）与 split SHA（`f38ea50b…`）经清单核对一致，但仅在离线孪生上训练，不存在真实「(帧, 目标)→相位」训练对；②光瞳门控半径 262 px 与刀口实测约 235 px 冲突，光瞳外相位不被调制，这是 EE_ROI 过低的既有根因解释，本次未上机复验；③pilot_multishape 的逐帧 config 与 model_phase 缺失，模型侧三路对比不可重算，仅列为剩余缺口。

上述推断不得写成实测结论，也不得据此声明模型或判据已经改进。

## 五、准入判定

- **GO**：离线冻结口径适配代码（`src/ml/jepa/bench/frozen_metrics.py`）、复算审计脚本、5 项新增离线单测、单模型上机入口与配置可进入代码审查；全部实跑通过且未碰设备。
- **NO-GO**：上机采集、冻结三指标翻案、用 JEPA 原生指标或扣减口径替代冻结门禁均不准入。单模型入口默认 dry-run，`--execute` 仍须 `--i-have-authorization`，本轮未传；真实上机须另行授权。

## 六、剩余缺口

1. 真实「(帧, 目标)→相位」训练对仍不存在；任何 target→phase 模型无法在机上证明优于 transfer 基线。
2. 光瞳内门控与光斑尺寸可行性尚未上机确认；冻结 EE 阈值 0.5 在存档帧上未通过。
3. pilot_multishape 的 config / model_phase / iterations.pkl 缺失，模型侧三路对比不可重算。
4. 上机单模型入口只构造命令，不执行设备采集；采集脚本与相位盘生成需下一轮在授权下完成。
5. 新增报告尚未同步共享索引与溯源登记，条目见下节，由主代理统一处理。

## 七、待主代理同步的登记条目

- 报告路径：`report/shape_trials/jepa_frozen_alignment_audit_20261222/README.md`（本文）。
- 主题：JEPA 离线审计与冻结三指标对齐。
- 结论标签：离线 GO / 上机 NO-GO；冻结 verdict=FAIL；未碰设备。
- 关联产物（本地派生，位于 gitignore 的 `data/debug/jepa_offline_audit_20261222/`）：`frozen_alignment_audit.json`、`audit_config.json`、`single_model_config.json`、入口与测试日志。
- 本车道提交文件：`src/ml/jepa/bench/frozen_metrics.py`、`tests/ao_shaping/ml/jepa/test_frozen_metrics.py`、`scripts/ml/jepa/audit_frozen_alignment.py`、`scripts/ml/jepa/single_model_entry.py`、本文。未纳入他人已暂存改动与 `src/ml/phase_retrieval/diff_forward.py`。
