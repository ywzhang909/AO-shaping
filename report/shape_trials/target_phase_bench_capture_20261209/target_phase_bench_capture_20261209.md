# target→phase 命令相位台架证据级采集（2026-12-10）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/target_phase_bench_capture_20261209.py`](../../../scripts/slm/target_phase_bench_capture_20261209.py)
> **复现命令**: `python scripts/slm/target_phase_bench_capture_20261209.py --phases-dir data/debug/target_phase_bench_capture_20261209/phases --out-dir data/debug/target_phase_bench_capture_20261209/run_<UTC>`
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_hardstop_rootcause_20261209.py`](../../../scripts/slm/target_phase_bench_hardstop_rootcause_20261209.py)
> **运行环境**: 硬件（SLM #1 Santec SLM-200 / CCD Daheng MER2-507 / 激光 1064 nm）；本报告为冻结判据修订 + 离线复核 + preflight 门禁记录，实际采集因设备不可达未执行
> **说明**: target→phase 命令相位台架证据级采集：EE_ROI 分母由窗内能量修订为采集开始时全帧总能量 E(0)（冻结），窗内分母仅作诊断；transfer 对照改用互异 blaze 相位并逐帧校验去退化。44 帧方案（4 参考 + 40 形状帧）。离线复核（run_20261209T032833Z 真实帧）显示冻结全帧判据在首个 plan-A 帧即触发 ee_roi_lt_0.5 与 core_cv_gt_1.5；preflight 门禁因 SLM 未枚举、相机不可达而未通过（停点 2）。诊断脚本 scripts/slm/target_phase_bench_hardstop_rootcause_20261209.py 仅读盘不碰设备。
<!-- provenance:end -->

## 摘要

本报告记录 target→phase 命令相位台架证据级采集本轮（2026-12-10）的完整状态。本轮完成了采集计划制定与 GitHub issue 绑定、判据分母修订（EE_ROI 由窗内能量分母改为采集开始时全帧总能量 E(0) 冻结分母）、脚本离线自检，以及 preflight 门禁执行。

两项停点条件均已触发：

1. **停点 2（设备不可达）**：preflight 门禁中，SLM（Santec SLM-200）在 Windows PnP 枚举中无任何对应设备，相机（Daheng MER2-507，192.168.0.11）ping 不可达。按硬件设备纪律，未反复重试、未自行断电复位。
2. **停点 3（冻结判据触发）**：对上一轮真实采集帧（run_20261209T032833Z）的离线复核显示，在修订后的冻结全帧分母下，全部已采集帧的 EE_ROI ≈ 0.0042–0.0045 ≪ 0.5，首个 plan-A 帧（square_seed_0_zero）同时触发核心 CV = 2.244 > 1.5。即使设备可达，本轮采集也将在首个 plan-A 帧触发冻结停点。

冻结判据判定保持触发；扣减口径诊断值（窗内分母、扣台基、扣零级）不构成翻案。

## 1. 采集计划与门禁冻结

采集计划已写入 `docs/dev/plans/issue265_target_phase_bench_evidence_20261209.md`，并绑定 GitHub issue #265（[采集] target→phase 命令相位台架证据级采集：冻结全帧 E(0) 分母 + 互异 blaze transfer（44 帧），OPEN，标签 needs-hardware）。`issue_manifest.json` 已回填绑定记录。

### 1.1 44 帧方案

| 类别 | 帧数 | 说明 |
|------|------|------|
| 参考帧 | 4 | 暗帧台基、平场、Z4 离焦探针、平场前参考 |
| 形状帧 | 40 | 5 族形状（square / triangle / circle / star / 未见 cross）× 2 变体（seed / final）× 4 角色（zero / self / other / transfer） |

每组 4 帧的角色定义：

- **zero**：全 0 相位基线，兼作该组漂移参考帧。
- **self**：本变体目标形状的优化相位。
- **other**：同形状另一变体的相位（跨变体一致性检验）。
- **transfer**：互异 blaze 相位（32 周期线性闪耀），非 0 相位，作为 transfer 几何对照基线。

### 1.2 冻结判据（6 项阈值）

| 阈值 | 值 | 判定方向 |
|------|----|----------|
| EE_ROI_MIN | 0.5 | EE_ROI < 0.5 → 触发 |
| CORE_CV_MAX | 1.5 | 核心 CV > 1.5 → 触发 |
| ZERO_ORDER_MAX | 0.8 | 零级光占比 > 0.8 → 触发 |
| PEARSON_MIN | 0.5 | 双相位 Pearson < 0.5 → 触发 |

EE_ROI 的分母为**采集开始时全帧总能量 E(0)**（冻结），核心 CV 的分母为各形状 objective.core 掩膜内平场均值（冻结）。判据在采集前冻结，不因报告落地或时间流逝而变更。

## 2. 判据修订：EE_ROI 分母改为冻结全帧 E(0)

### 2.1 修订内容

上一轮 hard_stop 的根因是 `_group_metrics` 中 `ee_roi` 使用**窗内能量**作为分母，而冻结分母应为**采集开始时全帧总能量 E(0)**。台基（暗帧中值 15 counts）占 221×221 采样窗能量的 65.5%，导致窗内分母被人为抬高，EE_ROI 被压低。

本轮修订：

- `ee_roi = target_box_energy_in_window / frozen["total_energy"]`，其中 `total_energy` 为平场帧全帧总能量，在 `_freeze_denominators` 中冻结。
- 窗内分母 EE（`ee_roi_window_denom`）保留为诊断字段，**不参与判定**。
- 核心 CV 分母不变（core_mean_per_shape），已与冻结口径一致。
- 零级光占比分子以平场质心为心、半径 `zero_order_radius_px` 的盘内能量，分母为全帧总能量。

### 2.2 transfer 对照去退化

上一轮的 transfer 对照帧退化为重复 0 相位。本轮修订：

- transfer 帧改用**互异 blaze 相位**（32 周期线性闪耀，非 0 相位）。
- 逐帧校验：transfer 帧相位 SHA-256 与同组 zero 帧相位 SHA-256 必须互异；若相同则触发 `CaptureHardStop`，拒绝退化重复。

## 3. Preflight 门禁结果（停点 2）

### 3.1 设备占用声明

- **占用设备**：SLM #1（Santec SLM-200，10-bit，2π=993 @1064 nm）/ CCD（Daheng MER2-507，sn FJB24112232，@192.168.0.11）/ 激光（1064 nm）。
- **实际动作**：preflight 门禁检查（Windows PnP 枚举 + 相机网络可达性）。**未成功打开任何设备，未采集任何帧。**
- **何时释放**：未占用，无释放操作。
- **是否正常关闭**：不适用（设备未打开）。

### 3.2 门禁检查结果

| 检查项 | 命令 | 结果 |
|--------|------|------|
| 仓库根 bench.lock 哨兵 | `Test-Path bench.lock` | `False`（台基空闲，无他车道占用） |
| SLM PnP 枚举 | `Get-PnpDevice -PresentOnly \| ? { $_.FriendlyName -match 'Santec\|SLM\|FTDI\|USB Serial' }` | **空**（无任何对应设备） |
| 串口枚举 | `Get-CimInstance Win32_SerialPort` | **空**（无任何串口） |
| 相机网络可达性 | `Test-Connection -ComputerName 192.168.0.11 -Count 2 -Quiet` | **False**（不可达） |
| USB 端口/通信类 | `Get-PnpDevice -PresentOnly \| ? { $_.Class -eq 'Ports' -or $_.Class -eq 'Communications and Ports' }` | **空** |

SLM 未枚举且串口为空，符合硬件设备纪律中「设备不可达（-10002 未找到 USB 设备）」的物理层判据。按纪律要求：**停手、报给用户、按恢复步骤人工复位**（断电重上电 → 换 USB 口 → 等系统枚举 → 先跑一次只读面板状态dump验证寻址指纹未变）。未反复重试 open()，未自行断电复位。

## 4. 离线复核：冻结判据在真实帧上的判定（停点 3）

### 4.1 复核对象

对上一轮真实采集帧（`run_20261209T032833Z`，4 帧 square 组）运行修订后的 `_group_metrics` 与 `_evaluate_stop`，使用该 run 冻结的全帧分母 E(0) = 77,164,466 counts。

### 4.2 冻结判据判定表

| 帧 | EE_ROI（全帧分母） | 核心 CV | 双相位 Pearson | 峰值 (counts) | 触发阈值 |
|----|-------------------|---------|----------------|-------------|----------|
| square_seed_0_zero | 0.00451 | 2.244 | 0.344 | 3932 | ee_roi_lt_0.5, core_cv_gt_1.5 |
| square_seed_1_self | 0.00439 | 1.274 | 0.551 | 2219 | ee_roi_lt_0.5 |
| square_seed_2_other | 0.00422 | 1.268 | 0.552 | 2118 | ee_roi_lt_0.5 |
| square_seed_3_transfer | 0.00452 | 2.227 | 0.347 | 3882 | ee_roi_lt_0.5, core_cv_gt_1.5 |

全部 4 帧的 EE_ROI（全帧分母）均在 0.0042–0.0045 之间，远低于阈值 0.5。zero 与 transfer 帧的核心 CV 均超过 1.5。首个 plan-A 帧（square_seed_0_zero）同时触发两项阈值。

### 4.3 判定

冻结判据在首个 plan-A 帧即触发 `ee_roi_lt_0.5` 与 `core_cv_gt_1.5`。这是停点 3：冻结判据真实触发停点条件，停止采集、记录触发阈值与帧，不切换诊断口径继续运行。

## 5. 诊断对照表

下表并列冻结判据判定与扣减口径诊断值。**冻结判据判定保持触发；扣减口径诊断值不构成翻案。**

| 帧 | 冻结 EE_ROI（全帧分母） | 窗内 EE（原始，诊断） | 窗内 EE（扣台基，诊断） | 窗内 EE（扣零级，诊断） | 冻结 CV（core-mean） | 扣台基 CV（诊断） | 扣零级 CV（诊断） |
|----|------------------------|---------------------|-----------------------|-----------------------|--------------------|------------------|------------------|
| square_seed_0_zero | 0.00451 | 0.311 | 0.826 | 0.178 | 2.244 | 2.388 | 3.059 |
| square_seed_1_self | 0.00439 | 0.296 | 0.756 | 0.654 | 1.274 | 1.362 | 0.737 |
| square_seed_2_other | 0.00422 | 0.288 | 0.747 | 0.639 | 1.268 | 1.360 | 0.707 |
| square_seed_3_transfer | 0.00452 | 0.311 | 0.821 | 0.171 | 2.227 | 2.370 | 2.889 |

**冻结判据判定**：EE_ROI（全帧分母）0.0042–0.0045 < 0.5，全部触发；核心 CV 2.227–2.244 > 1.5（zero / transfer 帧），触发。

**扣减口径诊断值**：窗内分母 EE（原始）0.288–0.311；扣台基后 0.747–0.826；扣零级后 0.171–0.654。这些诊断值仅用于归因分析，不构成翻案。

**根因**：全帧总能量 E(0) ≈ 77M counts，而目标框（221×221 采样窗内的 objective.box）能量仅占全帧的约 0.45%。这是全帧分母口径的结构性特征：目标框是全帧的极小子集，EE_ROI 天然趋近于 0，与阈值 0.5 存在数量级差距。

## 6. 结论与停点

### 6.1 停点汇总

| 停点 | 条件 | 证据 | 状态 |
|------|------|------|------|
| 停点 2 | 设备不可达（-10002 USB device not found） | SLM PnP 枚举空、串口空、相机 ping 不可达 | 触发，已停手 |
| 停点 3 | 冻结判据触发停点条件 | 全帧分母 EE_ROI 0.0042–0.0045 < 0.5；核心 CV 2.244 > 1.5 | 触发（离线复核证实） |

### 6.2 本轮产出

- 采集计划（`docs/dev/plans/issue265_target_phase_bench_evidence_20261209.md`）+ GitHub issue #265 绑定。
- 判据分母修订：EE_ROI 分母改为冻结全帧 E(0)，窗内分母仅作诊断；transfer 对照改用互异 blaze 相位 + 逐帧去退化校验。
- 离线复核：在上一轮真实帧上验证修订后判据的判定结果。
- Prefight 门禁记录：设备不可达证据。

### 6.3 待用户决策

1. **设备恢复**：SLM 与相机当前均不可达。需按硬件设备纪律的恢复步骤人工复位后，方可执行实际采集。
2. **判据口径**：冻结全帧 EE_ROI 分母下，EE_ROI ≈ 0.0045 ≪ 0.5 为结构性结果（目标框能量仅占全帧约 0.45%）。冻结判据在此分母下对任何形状帧均不可满足。需用户决策是否修订 EE_ROI 分母口径（如恢复窗内分母、或改用目标框占全帧的理论能量比归一化），再重新冻结。

## 7. 复现

### 7.1 离线复核自检

```
# 使用修订后的 _group_metrics + _evaluate_stop 对 run_20261209T032833Z 真实帧判定
.venv\Scripts\python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\tp_selfcheck.py
```

### 7.2 诊断脚本（仅读盘，不碰设备）

```
.venv\Scripts\python.exe scripts/slm/target_phase_bench_hardstop_rootcause_20261209.py --dry-run
```

### 7.3 采集脚本（设备可达时执行）

```
.venv\Scripts\python.exe scripts/slm/target_phase_bench_capture_20261209.py \
    --phases-dir data/debug/target_phase_bench_capture_20261209/phases \
    --out-dir data/debug/target_phase_bench_capture_20261209/run_<UTC>
```

### 7.4 溯源校验

```
.venv\Scripts\python.exe scripts/sync_report_provenance.py --check
```

### 7.5 代码检查

```
.venv\Scripts\python.exe -m ruff check scripts/slm/target_phase_bench_capture_20261209.py
```

### 7.6 提交范围

```
git show --name-only <commit>
```
