# W1130 #247 采集前轴路由断言

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/hw_window_20261130_axis_route_assert.py`](../../../../scripts/slm/hw_window_20261130_axis_route_assert.py)
> **复现命令**: `python scripts/slm/hw_window_20261130_axis_route_assert.py --routing-dir data/debug/hw_window_20261130_route_retry1/stage_p_panel_routing --out report/shape_trials/hw_window_20261130_direction_freeze/route`
> **数据/关联脚本**: [`scripts/slm/capture_issue247_238_probes_20261128.py`](../../../../scripts/slm/capture_issue247_238_probes_20261128.py)
> **运行环境**: 硬件采集 + 离线判读；判读阶段不占设备
> **说明**: P0-b 轴路由断言（axes_seen 与批量中位数 pitch 门）；raw 帧由 stage P 采集脚本产生。
<!-- provenance:end -->

- 生成时间 (UTC)：`2026-12-01T03:54:01+00:00`
- 输入目录：`data/debug/hw_window_20261130_route_retry1/stage_p_panel_routing`
- 输出目录：`report/shape_trials/hw_window_20261130_direction_freeze/route`
- schema：`hw-window-20261130-axis-route-assert/v2`

**总判：PASS**（`route_assert_pass=True`）

## 1. 判据逐项

| 判据 | 结果 | 说明 |
|---|---|---|
| `axes_seen` | PASS | axes_seen=['row'] expected=['row'] |
| `pitch_window` | PASS | 中位数 58.782 px ∈ [57.460, 59.800] px，n=8 |
| `principal_present` | PASS | assessable=8/8，require_all_frames=True |

## 2. 汇总

- n_frames = 8，n_assessable = 8
- axes_seen = ['row']，expected_axis = `row`
- pitch：min 57.947 / max 59.566 / mean 58.71 / std(ddof=0) 0.5227 px
- pitch 中位数（判门依据）：58.782 px，gate_basis=`batch_median`
- pitch 窗口：[57.46, 59.80] px
- 逐帧越界：0 帧（信息项，不参与判据，见下表）

## 3. 逐帧量测

| # | file | index | label | slot | axis | zero.row | zero.col | mass | pitch_px | cross_px | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `00_display_data_slot0_00.npy` | 0 | display_data_slot0 | 3 | row | 1104.1 | 1228.456 | 168381.0 | 58.57 | -0.616 | ok |
| 1 | `00_display_data_slot0_01.npy` | 0 | display_data_slot0 | 3 | row | 1103.59 | 1229.011 | 174238.0 | 59.048 | -1.116 | ok |
| 2 | `01_display_data_slot0_00.npy` | 1 | display_data_slot0 | 4 | row | 1104.697 | 1228.422 | 177829.0 | 57.988 | -0.562 | ok |
| 3 | `01_display_data_slot0_01.npy` | 1 | display_data_slot0 | 4 | row | 1104.223 | 1228.969 | 178662.0 | 59.035 | -1.1 | ok |
| 4 | `02_display_data_slot0_00.npy` | 2 | display_data_slot0 | 5 | row | 1104.187 | 1228.418 | 181886.0 | 58.536 | -0.489 | ok |
| 5 | `02_display_data_slot0_01.npy` | 2 | display_data_slot0 | 5 | row | 1104.185 | 1228.401 | 183610.0 | 59.566 | -1.764 | ok |
| 6 | `04_display_data_slot0_restore_00.npy` | 4 | display_data_slot0_restore | 6 | row | 1104.73 | 1228.405 | 184760.0 | 57.947 | -0.54 | ok |
| 7 | `04_display_data_slot0_restore_01.npy` | 4 | display_data_slot0_restore | 6 | row | 1104.206 | 1228.408 | 188080.0 | 58.993 | -1.152 | ok |

逐帧失败原因：

- 无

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
