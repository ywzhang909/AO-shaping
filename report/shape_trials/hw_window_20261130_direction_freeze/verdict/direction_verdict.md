# W1130 #247 方向判据判读（自动生成）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/hw_window_20261130_direction_verdict.py`](../../../../scripts/slm/hw_window_20261130_direction_verdict.py)
> **复现命令**: `python scripts/slm/hw_window_20261130_direction_verdict.py --r1 data/debug/hw_window_20261130_dir_r1_flat --r2 data/debug/hw_window_20261130_dir_r2_flat --full data/debug/hw_window_20261130_dir_full --convention p0b_row --grating-axis --out report/shape_trials/hw_window_20261130_direction_freeze/verdict`
> **数据/关联脚本**: [`scripts/slm/issue247_geometry_capture_20261120.py`](../../../../scripts/slm/issue247_geometry_capture_20261120.py)
> **运行环境**: 硬件采集 + 离线判读；判读阶段不占设备
> **说明**: W1130 #247 方向判据 A/B/C；--convention p0b_row 与 --grating-axis 为 2026-12-01 用户裁定的缺陷 #2 更正（预注册 §11.5），去掉两参数即复现原冻结判据。
<!-- provenance:end -->

- schema：`hw-window-20261130-direction-verdict/v1`
- 生成时间：`2026-12-01T03:53:31+00:00`
- 总判 `direction_freeze_pass`：**PASS**

## 判据版本

| 项 | 值 |
|---|---|
| A 参考角口径 `reference_convention` | `p0b_row` |
| `grating_*` 轴判定 `grating_axis_mode` | True |
| 是否预注册原判据 | False |

口径说明：`prereg_col` = 预注册 §2「参考角」原样（panel-x → 0°）；`p0b_row` = 同一表 P0-b 行口径（panel-x → CCD row，`(dr,dc) ∝ (+k_col,+k_row)`）。两者相差 90°，属预注册缺陷 #2（`../../../../docs/dev/hw_window_20261130_direction_freeze_prereg.md` §11.3），阈值、容差、参考位移均未改动。`grating_axis_mode=true` 时 `grating_*` 只按轴（mod 180°）判定，因其 ±1 级等亮、带符号角无意义。

## 输入与阈值

| 项 | 值 |
|---|---|
| r1 | `data\debug\hw_window_20261130_dir_r1_flat` |
| r2 | `data\debug\hw_window_20261130_dir_r2_flat` |
| full | `data\debug\hw_window_20261130_dir_full` |

| 阈值 | 值 | 来源 |
|---|---|---|
| 单探针夹角容差 `DEG_TOL_DEG` | 15.0° | `../../../../docs/dev/hw_window_20261130_direction_freeze_prereg.md` §2 A 行 |
| 两列夹角容差 `ANGLE_TOL_DEG` | 2.0° | `issue247_axis_map_solve_20261121.py:62-68` `FREEZE_RULES`；预注册 §2 B |
| 两轴期望夹角 | 88.544° | 同上 |
| pitch 比窗口 | [0.98, 1.05] | 预注册 §2 A（照抄冻结规则） |
| 参考位移 `PITCH_REF_PX_128` | 58.878 px | `data/debug/issue247_panel_20261128/analysis.json`（pitch_mean_px，8 帧） |
| blaze2d 残差 RMS 上限 | 1.00 px | `FREEZE_RULES['residual_rms_max_px']` |

## 判据 A：六方向单门 2/2

- `six_direction_2of2` = **PASS**
- r1 = PASS，r2 = PASS

### r1（`data\debug\hw_window_20261130_dir_r1_flat`，28 帧）

- 0 级参考：row=1103.885, col=1228.39

| id | 参考角 | 实测角 | 夹角 | 轴夹角* | dist px | 期望 px | pitch 比 | 判定 |
|---|---|---|---|---|---|---|---|---|
| grating_x_p128 | 270° | 91.15° | 1.15° | 1.15° | 59.02 | 58.88 | 1.0020 | PASS |
| grating_y_p128 | 0° | 181.48° | 1.48° | 1.48° | 59.21 | 58.88 | 1.0060 | PASS |
| tilt_x_plus | 270° | 273.46° | 3.46° | 3.46° | 59.23 | 58.88 | 1.0060 | PASS |
| tilt_x_minus | 90° | 91.74° | 1.74° | 1.74° | 59.09 | 58.88 | 1.0040 | PASS |
| tilt_y_plus | 0° | 1.38° | 1.38° | 1.38° | 63.85 | 62.80 | 1.0170 | PASS |
| tilt_y_minus | 180° | 181.43° | 1.43° | 1.43° | 63.19 | 62.80 | 1.0060 | PASS |

\* 轴夹角 = min(夹角, 180°−夹角)，不进判据（0/π 二元光栅的 ±1 级等亮，落点在哪一侧由数据决定）。 本轮 `grating_axis_mode=true`，`grating_*` 的判定用的是轴夹角。

### r2（`data\debug\hw_window_20261130_dir_r2_flat`，28 帧）

- 0 级参考：row=1104.462, col=1228.356

| id | 参考角 | 实测角 | 夹角 | 轴夹角* | dist px | 期望 px | pitch 比 | 判定 |
|---|---|---|---|---|---|---|---|---|
| grating_x_p128 | 270° | 89.98° | 0.02° | 0.02° | 58.97 | 58.88 | 1.0020 | PASS |
| grating_y_p128 | 0° | 181.52° | 1.52° | 1.52° | 59.20 | 58.88 | 1.0050 | PASS |
| tilt_x_plus | 270° | 273.36° | 3.36° | 3.36° | 59.79 | 58.88 | 1.0150 | PASS |
| tilt_x_minus | 90° | 91.76° | 1.76° | 1.76° | 57.91 | 58.88 | 0.9840 | PASS |
| tilt_y_plus | 0° | 0.50° | 0.50° | 0.50° | 64.41 | 62.80 | 1.0260 | PASS |
| tilt_y_minus | 180° | 181.06° | 1.05° | 1.05° | 63.21 | 62.80 | 1.0060 | PASS |

\* 轴夹角 = min(夹角, 180°−夹角)，不进判据（0/π 二元光栅的 ±1 级等亮，落点在哪一侧由数据决定）。 本轮 `grating_axis_mode=true`，`grating_*` 的判定用的是轴夹角。

### 信息项：同 id 两遍主级位移差（G1，不进判据）

| id | Δdr | Δdc | 欧氏 px | ≤1.0 px |
|---|---|---|---|---|
| grating_x_p128 | -0.036 | +1.205 | 1.206 | 否 |
| grating_y_p128 | -0.039 | +0.012 | 0.041 | 是 |
| tilt_x_plus | -0.556 | -0.064 | 0.560 | 是 |
| tilt_x_minus | -1.178 | +0.018 | 1.178 | 否 |
| tilt_y_plus | -0.979 | +0.571 | 1.133 | 否 |
| tilt_y_minus | +0.415 | -0.032 | 0.416 | 是 |

## 判据 B：十方向 α/β

- `ten_direction_alpha_beta` = **PASS**
- 两列夹角 = 88.595°（与 88.544° 差 +0.051°，容差 ±2.0°）

| 列 | 来源探针 | 实测角 | 理想角 | 偏差 |
|---|---|---|---|---|
| fy | grating_y_p128 | 180.427° | 90.0° | +90.427° |
| fx | grating_x_p128 | 91.832° | 0.0° | +91.832° |

### 信息项：十条探针逐条方向（±15° 为信息项）

| id | 标称角 | 实测角 | 夹角 | 15° 内 |
|---|---|---|---|---|
| grating_x_p128 | 0° | 91.83° | 91.83° | 否 |
| grating_y_p128 | 90° | 180.43° | 90.43° | 否 |
| grating_x_p256 | 0° | 93.29° | 93.29° | 否 |
| grating_y_p256 | 90° | 180.24° | 90.24° | 否 |
| tilt_x_plus | 0° | 272.75° | 87.25° | 否 |
| tilt_x_minus | 180° | 91.75° | 88.25° | 否 |
| tilt_y_plus | 90° | 1.45° | 88.55° | 否 |
| tilt_y_minus | 270° | 180.95° | 89.05° | 否 |
| ladder_x | 0° | 271.26° | 88.74° | 否 |
| ladder_y | 90° | 356.65° | 93.34° | 否 |

## 判据 C：blaze2d 冻结门

- `blaze2d_frozen` = **PASS**

```
A = [[  +179.404,  -7470.120],   # dr per (fy, fx)
     [ +7674.783,   +164.434]]   # dc per (fy, fx)
```

| 条件 | 观测 | 限值 | 判定 |
|---|---|---|---|
| residual_rms_px | 0.5100 | <= 1.0000 | PASS |
| max_rel_err | 0.0100 | <= 0.0200 | PASS |
| axis_separation_deg | 90.0780 | \|delta\| <= 88.544 +- 2.000 | PASS |
| rank_guard | 0.9733 | >= 0.1000 | PASS |

### blaze2d 逐点残差

| id | 实测 (dr, dc) | 预测 (dr, dc) | 残差 px |
|---|---|---|---|
| blaze2d_px128_py192_sx+1_sy+1 | (-57.51, +41.62) | (-57.43, +41.26) | 0.375 |
| blaze2d_px128_py192_sx+1_sy-1 | (-58.99, -39.33) | (-59.30, -38.69) | 0.709 |
| blaze2d_px192_py128_sx+1_sy+1 | (-37.55, +60.69) | (-37.51, +60.82) | 0.137 |
| blaze2d_px192_py128_sx+1_sy-1 | (-40.61, -58.56) | (-40.31, -59.10) | 0.617 |

## 数据边界与 not_assessable

- 无（三个判据均已评估）

### 口径说明（判读前必读）

1. 参考位移按各探针自身的面板周期换算：`expected = 58.878 * 128 / period`；tilt_y 在 1200 行面板被 clamp 到 120 px（`issue247_geometry_capture_20261120.py:338-350`），故其期望位移为 62.803 px。表内同时记录按 128 px 参考的未换算比值`pitch_ratio_vs_128px_ref`，供审计。
2. `grating_x/y` 是 0/π 二元光栅，±1 级理论上等亮；`principal()` 取较亮的一级，故其落点在哪一侧由数据决定。预注册参考角（0°/90°）按原文执行，若实测落点相反，A 记 FAIL，这是判据本身的性质，不在此处放宽。
3. 本判读器不写任何采集目录，不做自动 accept，不改写 issue 状态。

---

Generated by `scripts/slm/hw_window_20261130_direction_verdict.py`.
