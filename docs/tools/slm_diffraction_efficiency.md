# SLM 闪耀光栅衍射效率 / 相位响应标定 (diffraction_efficiency)

> **运行环境**: `simulate` 纯数字孪生（无硬件）；`measure` 硬件实测（需 Santec SLM + 相机 + 光路标定 `.npz`）；`probe` 硬件快探（单个灰度深度，**不需要**标定 `.npz`，无焦面门禁）；`analyze` 离线（读已保存 CSV）

## 1. 这条工具做什么

在 **2f 实验系统**里用**一维闪耀光栅**测器件的**相位调制深度**与**衍射效率**。
一维闪耀光栅把相位指令按 `order = (2·index+1)·k` 分布到各衍射级，量出各级能量占比
后反解出器件在该命令灰度下的真实相位深度 Δφ_max 与 ±1 级效率。`gray` 模式测器件
本征（命令轴是灰度值本身），`phase` 模式测"命令弧度 → 器件实际相位"这条链路。

**硬件前置条件**：必须先有光路标定 `.npz`（由 `python -m ao_shaping.tools.slm.calibration`
几何标定产出）。零级中心与 Kx/Ky（面板像元→CCD 像素的放大系数）来自它；没有它就没有
"预期间距"，阶次分配与几何核对无从谈起，所以缺键**直接失败**，而不是退化成"先测了再说"。

## 2. 调用关系

```mermaid
graph TD
    MAIN["tools/slm/calibration/diffraction_efficiency/__main__.py · simulate/measure/probe/analyze"]
    SIM["simulate.py · 数字孪生后端"]
    MEA["measure.py · Santec SLM + Daheng 硬件后端"]
    PRB["probe.py · 单深度轻量探针 (无需标定 .npz)"]
    CORE["core.py · 纯算法 (图案/阶次识别/离散器件模型/拟合/诊断)"]
    ART["artifacts.py · CSV/JSON/PNG"]
    CAL["tools/slm/calibration/calibration.py · 光路标定 .npz (measure 前置)"]

    MAIN --> SIM
    MAIN --> MEA
    MAIN --> PRB
    SIM --> CORE
    MEA --> CORE
    CORE --> ART
    MEA --> CAL
```

CLI 入口：`python -m ao_shaping.tools.slm.calibration.diffraction_efficiency {simulate,measure,probe,analyze}`。
`simulate` 与 `measure` 共用 `core` 的同一套代码路径 —— 仿真验证的就是实验系统要走的那条路。

## 3. 两种测量模式

- **`gray`（默认）—— 器件本征表征**：灰度图**直接**写进 SLM 内存，绕开驱动的
  弧度→灰度管线（波前矫正图 / 相位 LUT / 平移 / 底相位）。命令轴是灰度值本身，
  拟合出的 Δφ_max 是器件在该灰度下的**真实**相位深度。代价：此路径无法叠加菲涅尔
  离焦补偿（补偿是弧度量，折回灰度必须由驱动完成），因此有限焦距会告警并忽略。
- **`phase` —— 命令弧度链路核对**：图案以**弧度**生成（raw 未包裹），再经
  `phase_to_slm_grayscale` 交给驱动管线（矫正 / LUT / 平移 / mod 2π）。
  测的是"命令弧度 → 器件实际相位"这条链路，不是器件本征。

## 4. 可信范围（必读）

- **相对效率曲线可信**；但**拟合出的相位深度**只在「**幂律器件** + **在焦** +
  **填充因子≈1**」三前提**同时**成立时可信：填充因子 0.8 会把标称器件报成过调制
  (+16%)，非幂律 LUT 偏 +42%，离焦偏 +11%。
- **光斑宽度门禁**（`--fwhm-gate-ratio`，默认 3×；`--reference-fwhm-px` 给一条**在焦**
  的绝对参照）把这类失真变成显式失败：门禁触发时越限点与"零级被熄灭"的点**一并**
  退出拟合，有效点不足即**拟合报错**，而不是给出一个偏了的深度。

## 5. 主要选项

| 子命令 | 关键选项（默认值） |
|---|---|
| `simulate` | `--period-px`(32) `--axis`(x/y) `--n-steps`(21) `--mode`(gray/phase) `--depth-max-rad`(2π) `--gamma`(1.0) `--defocus-coeff`(0.0) `--peak-adu`(18000) `--read-noise-adu`(25) `--seed`(0) `--reference-fwhm-px` `--fwhm-gate-ratio`(3.0) |
| `measure` | `--slm-number`(1) `--slm-wavelength`(1064) `--cam-type`(daheng/miicam/sim) `--cam-id`(0) `--exposure-ms`(0.4) `--period-px`(16) `--n-steps`(21) `--frames`(4) `--discard`(3) `--settle-s`(0.4) `--pupil-center` `--pupil-radius`(480) `--defocus-focal-mm`(inf) `--reference-fwhm-px` `--fwhm-gate-ratio`(3.0) |
| `probe` | `-o/--out-dir`(data/diffraction_efficiency/probe) `--slm-number`(1) `--slm-wavelength`(1064) `--cam-type`(daheng/miicam/sim) `--cam-id`(0) `--exposure-ms`(5.0) `--gray-depth`(0) `--period-px`(32) `--axis`(x/y) `--separation-px`(0=按周期估算) `--lobe-axis`(auto/x/y) `--frames`(3) `--settle-s`(0.25) `--save-frames/--no-save-frames`(off) `--auto-exposure/--no-auto-exposure`(开) `--peak-target`(0.45) `--subtract-dark/--no-subtract-dark`(开) |
| `analyze` | `--csv`(data/diffraction_efficiency/hw/measurements.csv) `--command-max`(1023) `--period-px`(16) `--reference-fwhm-px` `--fwhm-gate-ratio`(3.0) |

- `measure` 前需先跑 `python -m ao_shaping.tools.slm.calibration` 生成光路标定 `.npz`。
- `probe` 是**不需要**标定 `.npz`、也不走焦面/FWHM 门禁的轻量单点探针：给一个灰度深度，量该灰度下
  ±1 级是否被点亮、能量占比与散斑形状，用于上机前确认 SLM 真在调制、或快速比对 `gray`/`phase` 命令轴。
  缺省按 `--period-px` 估算 ±1 级间距（本台误差可达数倍），已知实测间距时应传 `--separation-px`；
  SLM 与相机 90° 交叉时须显式给 `--lobe-axis`。产物落 `--out-dir`（默认 `data/diffraction_efficiency/probe`）。
- `analyze` 对已保存的扫描 CSV 重新拟合（离线，不碰硬件），用于复算与门禁复核。
- 产物（CSV/JSON/PNG）由 `artifacts.py` 写盘；数字孪生非理想性分析见
  `report/slm/diffraction_efficiency/sim_nonideality_20261022.md`。

## 6. 效率口径声明（2026-11-28 生效）

> **⚠️ 旧口径已弃用，禁止跨口径换算**

本工具链输出的效率指标统一为 **η = E_blaze / F0**，定义如下：

- **F0**（`baseline_zero_window_counts`）：平相位帧的零级窗口暗减积分——即「可转移走的能量池」。
- **E_blaze**：闪耀帧闪耀级（`--gray-max` 那一侧）窗口的暗减积分。
- **η**：从平相位 0 级能转移走的能量份额。

**禁止行为**：

- 不得使用旧口径「三级能量之和」作为分母（`lobe.ratios[blaze_order]` 仅作诊断，不参与效率计算）。
- 不得把旧口径数值（如 0.3978）换算成新口径（0.1927），两者物理意义不同，不能相除或等效。
- 报告和脚本中必须同时输出 F0 与 E_blaze 原始值，以及饱和状态（`saturated` / `peak_fraction`），供交叉验证。

**实现位置**：

- `src/ao_shaping/gui/slm/closed_loop_shaping.py::load_slm_diffraction_efficiency()` — 强制 F0 分母。
- `src/ao_shaping/tools/slm/calibration/diffraction_efficiency/probe.py` — 产出 F0、E_blaze、饱和统计。
- `src/ao_shaping/tools/slm/calibration/diffraction_efficiency/efficiency_provenance.py::efficiency_report_from_summary()` — 把探针 summary 展开成含 `F0_counts`、`E_blaze_counts`、`qualified` 与饱和统计的统一报告字段；自报 η 与复算不一致时直接报错。
- `tests/ao_shaping/gui/slm/test_closed_loop_efficiency_report.py` — 18+ 测试锁定此口径。
- `tests/ao_shaping/tools/slm/test_efficiency_provenance.py` — 锁定原始计数、饱和状态与禁止跨口径。
