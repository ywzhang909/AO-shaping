# §6.1 方向门 + 强度门联合重拟合（issue #234 / #236）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/joint_refit_20261128.py`](../../../scripts/slm/joint_refit_20261128.py)
> **数据/关联脚本**: [`scripts/slm/capture_missing_data_unified_20261127.py`](../../../scripts/slm/capture_missing_data_unified_20261127.py)
> **数据/关联脚本**: [`scripts/slm/capture_xy_grating_scale_20261127.py`](../../../scripts/slm/capture_xy_grating_scale_20261127.py)
> **数据/关联脚本**: [`scripts/slm/issue247_geometry_capture_20261120.py`](../../../scripts/slm/issue247_geometry_capture_20261120.py)
> **运行环境**: 离线（AO_CPU_THREADS=4 PYTHONPATH=src；只读冻结帧，无硬件窗口）
> **说明**: issue #234/#236 §6.1 方向门 + 强度门联合重拟合：pitch_x 59.6577 vs C 58.834（Δ+0.8237 px PASS）、pitch_y 59.7182 vs C 59.096（Δ+0.6222 px PASS）、残差 RMS 0.8028 px；12-bit δ=0.20% FS = 8.19 counts = 8.30σ ⇒ 强度门可评估。均为测量可评估性结论，非算法收益；未改判 S1 冻结判据。正文人工撰写；数字由 scripts/slm/joint_refit_20261128.py 复算并落 joint_refit.json，复现命令 `python scripts/slm/joint_refit_20261128.py`。
<!-- provenance:end -->

## 1. 裁定

**方向门：通过（可评估）。强度门：通过（可评估）。** 两项结论都属于**测量可评估性**结论，**不是算法收益**；不重判 S1 判据 ①–⑥，不声称任何整形性能提升。

联合重拟合把 2026-11-21b 的 4 个 blaze2d 单斑点与 2026-11-27 20:30Z 的 6 个光栅 ±1 级观测放在一起，拟合 4 个自由度 `(dr, dc) = A @ (fy, fx)`；残差 RMS **0.8028 px**，Best-vs-second 符号组合残差 RMS 差距 **32.1794 px**。重拟合 pitch 与 stage C 冻结 pitch 的偏差均 **≤ 1 px**。12-bit 暗场修正后 `δ = 0.20 % FS` 对应 **8.19 counts**、**8.30σ**（单像素 σ = 0.986 counts），而 8-bit 半 LSB 为 **0.1961 % FS**（`δ` 仅 1.02 倍），即旧条件下不可分辨的原因被量化复现。

## 2. 量化证据

### 2.1 方向门（主结果 `joint_group_equal`）

| 判据 | 重拟合值 | stage C 冻结值 | 偏差 | 容差 | 结果 |
|---|---:|---:|---:|---:|:---:|
| `pitch_x`（面板 x 族，主导 CCD row） | 59.6577 px | 58.834 px | +0.8237 px | ≤ 1 px | PASS |
| `pitch_y`（面板 y 族，主导 CCD col） | 59.7182 px | 59.096 px | +0.6222 px | ≤ 1 px | PASS |
| 主导轴 x / y | row / col | row / col | 一致 | 一致 | PASS |
| 定向后夹锐角 x / y（辅助） | 2.245° / 0.5048° | — | — | < 5° | PASS |
| 重拟合残差 RMS | 0.8028 px（20 个标量残差，dof = 16） | — | — | — | 记录 |

拟合矩阵：`A = [[79.6288, -7635.8733], [7643.5106, 69.6948]]`，单位 `CCD px per (cycle / panel-pixel)`；1σ 分量不确定度约 103.9。此前冻结的 blaze2d-only 矩阵 `[[26.2532, -7673.4447], [7705.9084, -22.0052]]` 标记为 `frozen=false`、`verdict=mapping_still_ambiguous`，**本次没有把它当成真值**。

**符号项边界**：二进制 0/π 光栅的 ±1 级强度对称，光栅本身只给出方向直线；绝对符号由 2026-11-21b blaze2d 单斑点锚定（`σx = -1`, `σy = +1`，由 2×2 组合最小 RMS 选出）。因此"符号一致"只在冻结标注约定（`+1` = 主轴坐标更大的一侧）下成立，不构成独立证据。

### 2.2 拟合敏感性（同一数据、不同赋权 / 数据源）

| 变体 | `pitch_x` | `pitch_y` | 对冻结 C 的 Δx / Δy | 对同估计器 C 的 Δx / Δy | 残差 RMS |
|---|---:|---:|---:|---:|---:|
| `joint_group_equal`（主） | 59.6577 | 59.7182 | 0.8237 / 0.6222 | 0.4693 / 0.2786 | 0.8028 |
| `joint_point_equal` | 59.5876 | 59.5998 | 0.7536 / 0.5038 | 0.3992 / 0.1602 | 0.7915 |
| `blaze2d_only` | 59.9490 | 60.2028 | **1.1150 / 1.1068** | 0.7606 / 0.7632 | 0.6159 |
| `new_grating_only` | 59.2523 | 59.0235 | 0.5817 / −0.0725 | 0.0639 / −0.4161 | 0.2247 |

`blaze2d_only` 相对冻结 C 的两项偏差都超过 1 px，和 2026-11-21b 当时 `mapping_still_ambiguous` 的记录一致；把 2026-11-27 的 6 个观测加入后，两项偏差都落到容差内。这改变的是**测量是否可评估**，不是算法本身。

**估计器系统差**：冻结 C 分析（`analysis_20261127.json`）用质量阈值 + 连通域质心，本脚本用 20 px 局部极大 + 8 px 窗口质心。对同一批 C raw 帧，本脚本复算 pitch 为 59.1884（x）/ 59.4396（y）px，冻结值为 58.834 / 59.096 px，差 −0.3544 / −0.3436 px；同一帧窗口半径 5→16 px 的 pitch 从 59.7364 → 59.2577（x）、59.4424 → 59.3418（y）px。两种比较口径下方向门都通过，但 1 px 容差中相当一部分被估计器差异占用；若后续收紧容差，须先统一估计器。

### 2.3 强度门（12-bit，暗场 / 信号配对窗口）

| 项 | 数值 |
|---|---:|
| 帧格式 | `uint16`，1944×2592，`full_scale = 4095`，`exposure_ms_actual = 0.087` ms |
| 配对合同 | `status=ok`；`exposure_ms_actual_equal=true`；`flat_gray_sha256_equal=true` |
| 暗场中位数 / 均值 / σ | 15 / 14.9552 / 0.986442 counts |
| `σ` 占满量程 | 0.024089 % FS（8-bit 半 LSB = 0.196078 % FS） |
| `δ` 门 | 0.20 % FS = 8.19 counts = 8.19 LSB12（8-bit 下仅 0.51 LSB） |
| `δ/σ`（单像素） | 8.3026（> 3） |
| `3σ` 可检出门 | 0.072267 % FS |
| 13×13 核心区（169 px）均值 `σ` | 0.07588 counts，`δ` 对该均值为 107.93σ |
| 量化真实性 | 27 个 unique 值；可被 16 整除比例 0.241211（若是 8-bit 左移伪造应为 1.0） |
| 结论 | **PASS**：12-bit 下 `δ` 可分辨；旧 8-bit 半 LSB 与 `δ` 同量级是 `not_assessable` 的直接原因 |

辅助量（不属于方向门判据）：重拟合交叉耦合 x = −0.544 px、y = +0.622 px，与 C 探针的 −2.844 / +0.095 px 不同；交叉耦合量级未纳入本次判定。

## 3. 输入与复现

- 机器可读结果：`joint_refit.json`（`schema = joint-refit-direction-intensity-gate/v1`），含全部输入文件相对路径 + SHA-256 + 字节数、逐点重算与冻结值偏差、4 组符号搜索、4 种拟合、逐判据 PASS/FAIL 表、结论与限制。
- 分析脚本：`scripts/slm/joint_refit_20261128.py`（自包含，无 `src/` / 既有 `scripts/` 依赖，仅需 `numpy`、`scipy.ndimage`、`loguru`）。
- 重算一致性：4 个 blaze2d 点从 raw 重新定位得到的 `(dr, dc)` 与冻结值偏差 ≤ 0.0001 px；2026-11-27 20:30Z 光栅逐帧向量与冻结 `measurement.json` 的 `orders` 半差一致（见 `source_metadata.new_grating_20261127_2030Z.cross_check_vs_frozen_orders`）。
- 输入只来自已冻结目录：`data/debug/hw_window_20261121b/issue247_axis/`、`data/debug/unified_missing_20261127_1412Z/`、`data/debug/unified_missing_20261127_analysis/`、`data/debug/xy_grating_scale/20261127_2030Z/`、`data/debug/unified_missing_20261127_{dark,signal}_window/`。无新增采集，未改动 `src/` 与既有 `scripts/`；新增 `scripts/slm/joint_refit_20261128.py` 作为复算入口。

## 4. 限制与下一步

1. **不能独立举证符号**：二进制 0/π 光栅 ±1 级对称，绝对符号只由 blaze2d 单斑锚定。若要独立举证，需要新的非对称相位图样；这属于另一个硬件窗口，本轮不采。
2. **估计器未统一**：见 §2.2。若把容差收紧到 < 0.5 px，先统一 spot 提取器再重算。
3. **会话差异**：2026-11-21b 与 2026-11-27 是不同会话；残差 RMS 0.8028 px 是两会话一致性度量，不能替代任何冻结判据。2026-11-21b 自身的 1D 光栅族与该会话 blaze2d 冲突（`rank_guard=0.0005`），故联合拟合只取其 blaze2d 族。
4. **报告溯源**：`scripts/_common/provenance.py::REPORTS` 已登记本文件，正文人工撰写、数字由 `scripts/slm/joint_refit_20261128.py` 复算（生成脚本一律须位于 `scripts/` 或 `tests/` 下）；溯源块与 `report/README.md` 由 `python scripts/sync_report_provenance.py` 统一生成。
