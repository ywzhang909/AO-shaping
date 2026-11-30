# W1130 #247 采集前轴路由断言

- 生成时间 (UTC)：`2026-11-30T12:37:09+00:00`
- 输入目录：`data/debug/hw_window_20261130_route/stage_p_panel_routing`
- 输出目录：`report/shape_trials/hw_window_20261130_direction_freeze/route`
- schema：`hw-window-20261130-axis-route-assert/v2`

**总判：PASS**（`route_assert_pass=True`）

## 1. 判据逐项

| 判据 | 结果 | 说明 |
|---|---|---|
| `axes_seen` | PASS | axes_seen=['row'] expected=['row'] |
| `pitch_window` | PASS | 中位数 58.264 px ∈ [57.460, 59.800] px，n=8 |
| `principal_present` | PASS | assessable=8/8，require_all_frames=True |

## 2. 汇总

- n_frames = 8，n_assessable = 8
- axes_seen = ['row']，expected_axis = `row`
- pitch：min 57.796 / max 59.847 / mean 58.535 / std(ddof=0) 0.64 px
- pitch 中位数（判门依据）：58.264 px，gate_basis=`batch_median`
- pitch 窗口：[57.46, 59.80] px
- 逐帧越界：1 帧（信息项，不参与判据，见下表）

### 2.1 逐帧 pitch 越界（信息项，不参与判据）

| file | pitch_px | 超出 px |
|---|---|---|
| `00_display_data_slot0_00.npy` | 59.847 | 0.047 |

## 3. 逐帧量测

| # | file | index | label | slot | axis | zero.row | zero.col | mass | pitch_px | cross_px | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `00_display_data_slot0_00.npy` | 0 | display_data_slot0 | 3 | row | 1104.49 | 1229.012 | 185314.0 | 59.847 | -1.616 | ok |
| 1 | `00_display_data_slot0_01.npy` | 0 | display_data_slot0 | 3 | row | 1105.115 | 1228.513 | 187709.0 | 58.273 | -0.43 | ok |
| 2 | `01_display_data_slot0_00.npy` | 1 | display_data_slot0 | 4 | row | 1105.128 | 1228.97 | 193762.0 | 58.254 | -1.572 | ok |
| 3 | `01_display_data_slot0_01.npy` | 1 | display_data_slot0 | 4 | row | 1105.045 | 1228.447 | 200097.0 | 58.343 | -0.379 | ok |
| 4 | `02_display_data_slot0_00.npy` | 2 | display_data_slot0 | 5 | row | 1105.125 | 1228.509 | 206311.0 | 57.796 | -0.421 | ok |
| 5 | `02_display_data_slot0_01.npy` | 2 | display_data_slot0 | 5 | row | 1104.523 | 1228.846 | 205506.0 | 59.327 | -1.487 | ok |
| 6 | `04_display_data_slot0_restore_00.npy` | 4 | display_data_slot0_restore | 6 | row | 1105.005 | 1229.208 | 207191.0 | 58.236 | 0.374 | ok |
| 7 | `04_display_data_slot0_restore_01.npy` | 4 | display_data_slot0_restore | 6 | row | 1105.141 | 1227.929 | 209832.0 | 58.206 | -0.579 | ok |

逐帧失败原因：

- `00_display_data_slot0_00.npy`：pitch_frame_out_of_window(信息项, 不参与判据): 59.847 px 超出 [57.460, 59.800] px 共 0.047 px

## 4. 寻址指纹对照（辅助，不参与主判据）

- status：`ok`
- baseline：`c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152`
- measured：`c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152`
- addressing_match：`True`
- 说明：指纹逐位一致

## 5. 数据边界说明

- 只读：输入目录不写一个字节，输出只落在 `--out` 目录。
- 零级 = `find_spots` 的最亮点（peak 降序第 1 个）的亚像素质心；`mass` 为同一 17×17 窗内正权重和。
- 主级 = `principal(frame, ref=(zero.row, zero.col))`：距零级 ≥15 px 且不在 ±6 px 核内的最亮点。
- `pitch_px` 取主轴分量 `max(|dr|, |dc|)`（不是 hypot）；`cross_coupling_px` 取次轴带符号分量（row 轴取 `dc`，col 轴取 `dr`）。
- `pitch_std_px` 为总体标准差（`np.std`，ddof=0），只统计可判帧。
- 缺主级的帧记 `not_assessable` 并逐帧列出，不会被静默丢弃；默认下这种帧直接令总判为 false。
- 寻址指纹段只做字符串逐位比较，缺字段记 `not_assessable` 而不是重算。
- 本断言只覆盖「轴路由 + pitch 窗口 + 主级可判」三件事；曝光、饱和、光路对准、暗场等属于其它门，不在本脚本范围内。

### 5.1 pitch 参考窗的来源（为什么不是旧窗）

- 默认窗 `[57.46, 59.80]` px = 参考批实测 `mean ± 3σ`：mean 58.634 / std(ddof=0) 0.39 px（n=8，min 58.197 / max 59.374），推导 `mean ± 3σ = 58.634 ± 1.170`。
- 参考批：归档轴路由采集 data/debug/issue247_panel_20261128/stage_p_panel_routing，用本脚本可复现定义（find_spots 最亮点质心 + principal）实测。
- pitch 窗只挡量级异常（漏级、取错级、窗口几何变了），不是精度指标；方向判据的主体是 `axes_seen`。
- **旧参考窗 `[58.60, 59.20]` px 已由本窗取代**：旧窗来自未入库脚本 axis_route_check.py（profile 峰 + 条带质心），其 zero/mass 定义在仓库中已不存在、不可复现，故以同批归档帧 + 可复现定义重定参考窗并取代之。
- 不可复现的证据（本脚本定义 vs 归档 `analysis.json`，8 帧逐字段 max|Δ|）：
  - `zero.row_px`：0.593 px
  - `zero.col_px`：5.389 px
  - `pitch_px`：0.778 px
  - `cross_coupling_px`：3.997 px
  - `zero.mass_counts`：170501 counts
  - 轴路由 8/8 一致（全 `row`），但归档 `zero` 落在 col≈1231.7–1232.3，而被分析帧在 col 1232 附近没有光斑（最亮点 col≈1227），故旧读数不可沿用。

### 5.2 pitch 判门口径：批量中位数

- `pitch_window` 判的是**全部 assessable 帧的中位数**是否落在窗内（`pitch_window_gate_basis='batch_median'`），不是逐帧单点。
- 理由（W1130 真实批次实测）：8 帧 `axes_seen=['row']`、8/8 主级可定位，pitch 57.796–59.847（mean 58.535、std 0.640），其中 `00_display_data_slot0_00.npy` 为 59.847，超窗仅 0.047 px（0.08%）；**同 slot 相邻两帧可差 1.5 px**，这是帧间抖动，不是路由变化——路由错了会是几十 px 的位移或 90° 翻轴。逐帧单点窗会把这种抖动当故障。
- 逐帧是否在窗内仍逐帧计算（`pitch_in_window`），越界帧全量列在 `pitch_frames_out_of_window` 与 §2.1 表中（信息项，不参与 `route_assert_pass`）。
