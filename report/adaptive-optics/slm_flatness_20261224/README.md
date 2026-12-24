---
类型: 实验报告
领域: adaptive-optics
证据类型: 实测
复现状态: 已验证
实验结论: 未达标
实验日期: 2026-12-24
代码版本: 本报告生成脚本随本轮提交；闭环数值源自 c37f7627（WFS 闭环整平 + 一键复原）
原始数据: data/debug/zernike_correction_20261224/（gitignored，仅采集机在位）
冻结判据: 整平判据 = WFS 内部参考 RMS < flat_rms_tol；纯平噪声底 0.058-0.102λ，默认容差 0.12λ
文档状态: 正式
---
# SLM 面型自动整平闭环可视化报告（2026-12-24）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/generate_slm_flatness_report_20261224.py`](../../../scripts/slm/generate_slm_flatness_report_20261224.py)
> **复现命令**: `uv run python scripts/slm/generate_slm_flatness_report_20261224.py`
> **运行环境**: 硬件；闭环数值与相位盘均为 2026-12-24 实机（Thorlabs WFS + Santec SLM #1, 1064nm）测得, 本报告离线渲染自 data/debug/ 已落盘产物, 不再占用设备。
> **说明**: SLM 面型闭环整平报告：最佳轮（g0.8_l1, shift=(35,95), R=300px, gain=0.8, leak=1.0）波前/加载相位/收敛/Zernike 系数可视化，实测 RMS 0.8508→0.2559λ（官方复测, −69.9%），相位盘保存并复原校验通过（RMS 0.3092λ / PV 3.2279λ）；另附同日第二轮功能验证轮（R=240px, shift=(35,100)，WFS 瞳径 ×1.15 写回、缺光子孔径自动掩码 57/529、矩阵半径取最大，有效列条件数 4.58，RMS 0.9076→0.4112λ，−54.7%，不替换最佳轮）；第 9 章双轮整平对比并排两轮校正前/后 WFS 波前与加载相位盘（含逐迭代 RMS 收敛曲线，dual_round_compare.png / dual_wavefront_phase.png）。含自包含 HTML、数值摘要与两份 SLM 官方格式灰度矫正 CSV（最佳轮 + R240 验证轮；2π=1023、不烘焙 shift、与官方软件 Wavefront_correction_Data 格式字节兼容）。诱导数据 gitignored: data/debug/zernike_correction_20261224/。
<!-- provenance:end -->

- 日期：2026-12-24
- 设备：Thorlabs WFS（内部参考）＋ Santec SLM #1（1064 nm，面板 1920×1200）
- 最佳轮：`g0.8_l1`，`shift=(35,95)`、响应矩阵半径 300 px、`gain=0.8`、`leak=1.0`
- 诱导数据：`data/debug/zernike_correction_20261224/`（gitignored 实测产物）
- 过程记录：[`../logs/daily/20261224_slm_flatness_loop.md`](../logs/daily/20261224_slm_flatness_loop.md)

## 摘要

本报告交付 2026-12-24 SLM 面型闭环整平最佳轮（`report_20261224_095634.json`）的波前、加载相位盘、
收敛曲线与 Zernike 系数可视化，并生成自包含 HTML 供离线查看。闭环实测 RMS 由 0.8508λ 降至复测
0.2559 λ（−69.9%）；最佳相位盘已保存（1200×1920 弧度）并完成复原校验
（复测 RMS 0.3092 λ / PV 3.2279 λ）。残差仍高于 0.12λ 纯平容差，
绝对平整未达成，但闭环有效与可复原链路结论成立。

## 实验目的

验证波前反馈下 SLM 面型自动整平闭环是否有效，并把最佳相位保存为可复原产物、交付可视化报告。

## 实验条件

- WFS：Thorlabs WFS20-5C；内部平场参考 RMS/PV 0.0911 / 0.8161 λ（`flat_tol=0.1λ` 通过）
- SLM：Santec #1（1064 nm，面板 1920×1200，`two_pi_gray=951`）
- 数据：`data/debug/zernike_correction_20261224/`（闭环逐迭代波前/指标、相位 CSV、sidecar、复原校验）

## 实验方法

闭环积分 `c ← c − gain·pinv(M_ctl)·w`（`leak=1.0`）；剔除响应矩阵 piston 行、系数 λ→弧度 ×2π、
模型自检按增量预测。闭环后在 gain∈{0.5,0.8,1.0} 上对比，取改善最大一轮保存最佳相位盘。

## 判定依据

- 闭环有效：三轮实测 RMS 提升 53%–70%，模型自检比值 0.87–1.17
- 整平目标：RMS < 0.12λ（含 4 ms 曝光 WFS 噪声底 0.058–0.102λ）
- 可复原：sidecar 元数据 + `--restore-from` 复原，WFS 内部参考校验通过

## 实验结果

| 项目 | 数值 |
|---|---|
| 校正前 RMS / PV | 0.8508 / 4.0117 λ |
| 校正后复测 RMS / PV | 0.2559 / 2.4205 λ（−69.9%） |
| iter4 实测 RMS | 0.2811 λ |
| Zernike 残差范数（piston 置零） | 0.9527 → 0.0727 λ |
| 复原校验 RMS / PV | 0.3092 / 3.2279 λ |
| 最佳相位盘 | 1200×1920 弧度 CSV，`shift=(35,95)` |

对比增益：`gain=0.5` → 0.2874 λ（−66.1%）；`gain=1.0` → 0.3040 λ（−64.8%）。

- 图：波前前后 [figures/wavefront_before_after.png](figures/wavefront_before_after.png)；相位盘
  [figures/phase_map.png](figures/phase_map.png)；收敛曲线 [figures/convergence.png](figures/convergence.png)；
  Zernike 系数 [figures/zernike_coeffs.png](figures/zernike_coeffs.png)；gain 对比 [figures/gain_grid.png](figures/gain_grid.png)；
  双轮逐迭代 [figures/dual_round_compare.png](figures/dual_round_compare.png)；双轮波前/相位
  [figures/dual_wavefront_phase.png](figures/dual_wavefront_phase.png)
- 产物：自包含 HTML [artifacts/slm_flatness_20261224.html](artifacts/slm_flatness_20261224.html)（内嵌全部 PNG）；
  数值摘要 [artifacts/slm_flatness_20261224_summary.json](artifacts/slm_flatness_20261224_summary.json)；
  官方格式灰度矫正 CSV [artifacts/slm_flatness_20261224_official_gray_correction.csv](artifacts/slm_flatness_20261224_official_gray_correction.csv)（首行 `Y/X,0..1919`、数据行行索引+uint16 0..1023 灰度偏移，2π=1023，不烘焙 shift，与官方 Wavefront_correction_Data 格式字节兼容，可用 `load_gray_from_csv` / `csv_to_phase` 回读验证）

## 第二轮验证（R=240px，功能验证轮）

同日第二轮闭环验证三项新功能（WFS 瞳径 ×1.15 写回、缺光子孔径自动掩码、响应矩阵半径取最大），
相位盘与 sidecar 落于 `data/slm_corrections/`，`report_20261224_193554.json`：

| 项目 | 数值 |
|---|---|
| SLM 位移标定 | `shift=(35,100)` |
| 响应矩阵半径 | 240 px |
| 有效子孔径 | 57/529（缺光掩码，阈值 0.3 + 边裁 1） |
| 有效列条件数 | 4.58 |
| 校正前 RMS / PV | 0.9076 / 4.194 λ |
| 校正后复测 RMS / PV | 0.4112 / 2.517 λ（−54.7%） |
| 最佳迭代 | iter2（模型比值 1.092） |

本轮改善（−54.7%）低于最佳轮（−69.9%），属功能验证轮，不替换最佳轮；对应官方格式灰度矫正 CSV：
[artifacts/slm_flatness_20261224_official_gray_correction_R240.csv](artifacts/slm_flatness_20261224_official_gray_correction_R240.csv)（2π=1023、不烘焙 shift，与官方 Wavefront_correction_Data 格式字节兼容）。

## 双轮整平对比（R300 最佳轮 vs R240 验证轮）

- 图：两轮逐迭代 RMS [figures/dual_round_compare.png](figures/dual_round_compare.png)；
  两轮校正前/后 WFS 波前与加载相位盘并排 [figures/dual_wavefront_phase.png](figures/dual_wavefront_phase.png)。
- 最佳轮（R300, shift=(35,95)）：校正前 0.8508 / 4.0117 → 复测 0.2559 / 2.4205 λ（−69.9%，best_iter=4）。
- 验证轮（R240, shift=(35,100), 半径 240 px）：校正前 0.9076 / 4.194 → 复测
  0.4112 / 2.517 λ（−54.7%，best_iter=iter2）；本轮为功能验证轮，改善低于最佳轮，不替换最佳轮。

## 讨论

- iter4 实测 0.2811λ 与官方复测 0.2559λ 的差异来自"回显最佳相位后复测"；复原校验另有 0.3092λ，
  三者为同一面型的不同测量时刻/流程。
- 逐轮 RMS 抖动与位移/半径自动标定漂移及 WFS 重复性一致，不做不同轮次 before/after 的精细横向比较。
- 远场光斑 RayCi 采集未验证，本报告无远场能量判据；RMS/PV 全为 WFS 内部参考口径。

## 结论

闭环整平与可复原链路达标（四轮回环 53%–70% 改善，最佳相位保存并成功复原），但整平残差
0.2559 λ 高于 0.12λ 纯平容差，绝对平整未实现。

## 复现

```bash
uv run python scripts/slm/generate_slm_flatness_report_20261224.py
```

依赖 `data/debug/zernike_correction_20261224/` 实测产物（gitignored）；复原最佳相位见 sidecar 内
复现步骤（先 `slm.set_shift(shift_x, shift_y)` 再 `slm.display_phase`）。
