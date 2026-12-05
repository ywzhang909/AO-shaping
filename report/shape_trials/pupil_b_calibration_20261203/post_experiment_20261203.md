# 路线 (b) 几何标定离线诊断与口径收敛（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/diag_calibrate_narrow_coeffs.py`](../../../scripts/slm/diag_calibrate_narrow_coeffs.py)
> **数据/关联脚本**: [`scripts/slm/make_pupil_b_calibration_figures_20261203.py`](../../../scripts/slm/make_pupil_b_calibration_figures_20261203.py)
> **数据/关联脚本**: [`src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py`](../../../src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py)
> **运行环境**: 离线
> **说明**: 路线 (b) 实验后离线诊断：硬边孔径口径 262.0 门控通过（fit_rms 4.6%）、FOV scale 2% 吻合、tilt 0.13x 判损坏并推荐 7.2531、包裹相位窄系数恒等。报告页面: http://127.0.0.1:3425/a/t4yu7u53dcky5s5g5xbm5a4ezu/
<!-- provenance:end -->

## 阶段目标与待验假设

- 回答实验中记录留下的三个未决问题：旧门控为何未过、tilt 斜率是否可信、`beam_waist_panel_px=524` 怎么解释。
- 验证包裹相位与硬边孔径门控两项修复是否同时满足「窄系数行为不变」与「口径语义正确」。
- 全部工作离线完成，只读原始 sweep 产物；不新增设备动作。

## 当前可信事实（本次复算输入）

| 项 | 值 | 来源标记 |
|---|---|---|
| 唯一输入 | [`sweep_records.npz`](../../../data/model_in_loop_hw_pupil_20261202/sweep_records.npz)（55 点） | 本次实验原始产物，只读 |
| 窄系数复算 | `CMAX=1.0`，55 点 → 35 点（flat 1、ramp 10、tilt 16、defocus 2、coma 2+2、spherical 2） | 本次离线 |
| 运行方式 | `python scripts/slm/diag_calibrate_narrow_coeffs.py 1.0` | 本次离线；PowerShell 退出码 1 来自 stderr 重定向告警，Python 结论已完整输出 |
| 几何写入 | 仅复算输出；运行路径 `bench_geometry.json` 仍为旧默认回显，不作为确认 | 本次核实 |
| 设备 | SLM / CCD / 激光全部释放 | 本次全程未占设备 |

## 数据或过程

### 1. 旧门控未过的根因：门控量搞混了

| 口径 | 值 | 判据 | 结论 |
|---|---|---|---|
| `beam_waist_panel_px`（模型高斯腰斑 w） | 524.0 | 旧门控要求落在 `[240, 270]` | 失败——但 524 是网格边界给出的下界，不是精确反演值 |
| `aperture_radius_panel_px`（硬边受照孔径半径 `a × model_to_panel`） | 262.0 | 新门控 `[240, 270]` | **通过** |
| `fit_rms` | 4.6% | ≤10% | 通过 |
| `waist_determined` | True（`calibration_notes` 含 `waist fitted`） | 与拟合质量一致 | 通过 |

新字段 `aperture_radius_panel_px` 默认 `0.0`（未知），旧 JSON 可继续载入；它与 `panel_disc_radius`（同数值 262）语义不同：前者是模型硬边孔径半径，后者是面板上受照圆盘半径。

### 2. focal scale 三路交叉核对

| 路径 | 结果 | 判定 |
|---|---|---|
| ramp sweep | 0.9231 cam px per model px（`S=7739`，axis y） | 拟合采用 |
| FOV 比值 | 0.9013，与 ramp 相差 **2%** | 一致；旧公式误用整幅 CCD FOV，会虚高到 1.42（35% apart），已修复并加回归测试 |
| tilt 物理预测 | 实测斜率 1.168 cam px/rad = 预测 9.181 的 **0.13×**，超出可信带 0.4–1.6 | 判为损坏：反推有效孔径 16.5 mm > 面板短边 9.6 mm；不进入拟合 |

tilt 损坏时不再只给警告：warning 与 `calibration_notes` 同时给出 `RECOMMENDED corrected focal scale 7.2531 cam px per model px`（= 实测 scale × k_pred/k_tilt = 0.9231 × 7.86）。拟合仍使用 ramp 路径 0.9231。

### 3. 包裹相位：窄系数恒等，大系数才是实质修复

![大系数离焦的相位包裹](figures/fig2_wrapped_phase.png)

*图 3：defocus `c=+4` 的旧模型相位峰值 6.92 rad > 2π；硬件 `create_phase_from_array()` 是唯一 wrap 点，模型补 `np.mod(phase, 2π)` 后与之严格一致。*

- `|c|≤1.0` 时（例如 `c=0.75` 峰值约 1.30 rad）包裹是恒等变换，复算 `fit_rms=4.6%` 未受扰动。
- 大系数（实测 sweep 中 `defocus±4.00`）下，旧模型给出约 187.9 camera px 的宽响应而实测仅 16.4 camera px（约 11×）；窄系数仅差约 1.1×。包裹修复针对的是前者。

### 4. 其它拟合细节

- 最终几何：`correlation=0.9541`、flat FWHM 15.52 camera px / 16.66 model px、focal scale 0.9231234723925487。
- 纳入拟合的模态：`coma_x+coma_y+defocus`；`spherical` 因宽度极小值卡在扫描边界 `+1.600`（未被括号住）被记录为 dropped，不产生虚假偏移。

## 关键判断与证据（分层）

| 判断 | 层级 | 证据 |
|---|---|---|
| 硬边孔径半径门控通过、拟合 4.6% | 已实测 | `diag_calibrate_narrow_coeffs.py 1.0` 的 `GATE cmax=1.0` 行与几何字典 |
| ramp 与 FOV 相差 2% | 已实测（数值）/ 修复后复算 | `focal scale 0.9231 ... vs 0.9013 ... 2% apart`；回归测试 2 项 |
| tilt 斜率 0.13× 属损坏 | 推断（物理反证） | 反推 16.5 mm 超过面板短边 9.6 mm；可信带 0.4–1.6 |
| 包裹相位在 `\|c\|≤1` 不改变拟合 | 已实测 | 复算 `fit_rms=4.6%` 与修复前一致；`_zernike_phase(64,32,(2,0),4.0)` 峰值 6.92 rad > 2π |
| 新几何在闭环 CVD 上可用 | 未验证 | 本轮未实验、未做闭环整形 |

## 代码与测试状态

- 主改动：`model_in_loop_shaping.py` 的 `_fit_joint_waist` 相位包裹、`BenchGeometry.aperture_radius_panel_px`、`_tilt_physical_cross_check` 三元组与推荐 scale、FOV 比值修复；`diag_calibrate_narrow_coeffs.py` 门控切到新口径。
- 新增测试覆盖：`aperture_radius_panel_px` 序列化/旧文件兼容、硬边半径与腰斑分离、tilt 带内/带外推荐值、大系数包裹前提。
- 定向 pytest：新增测试 31/31 通过；含形状守卫的 443 项通过，2 项 `focus_probe.py` shape-guard 失败为分支既有（该文件 `git diff` 为空，分别为 211>176 与 58>57）。`ruff`、`git diff --check`、BOM 检查干净。

## 结论、未决问题与下一步实验计划

- **结论**：路线 (a) 的 R=262 / span 524 / 中心 `(1050, 712.5)` / `argmin_first_minimum` 获独立确认；路线 (b) 在硬边孔径门控口径下通过（4.6%、262.0 px），focal scale 以 ramp 0.9231 为准且 FOV 2% 内吻合；tilt 路径损坏，不得用于拟合。包裹相位对窄系数是恒等、对大系数是必要的模型/硬件一致性修复。
- **未决**：运行路径 `bench_geometry.json` 未更新；spherical 在本光路是否可达；新几何对闭环均匀度的改善尚未验证。
- **下一步（需新清单才实验）**：用修正后的几何做一次短闭环整形验证；若必须走 tilt 路径，先以更小系数重扫或采用推荐 scale 7.2531，并在拟合前加物理带守卫。实验前仍须先离线备齐脚本与自检。

## 设备释放状态

- 实验后阶段全程离线，未启动 SLM / CCD / 激光；无设备占用、无需释放。
- 实验步骤的释放记录见实验中记录：SLM #1 12:18:04 正常关闭，`.device.lock` 不存在。未停止或杀掉非本会话启动的设备进程。
