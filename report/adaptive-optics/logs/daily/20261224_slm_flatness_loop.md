---
类型: 过程日志
领域: adaptive-optics
日期: 2026-12-24
状态: 已完成
---

# SLM 面型闭环整平

## 背景

使用 Thorlabs WFS（WFS20-5C）与 Santec SLM #1（1064 nm）运行 Zernike 模式法波前矫正三阶段流程，目标是把 SLM 相对于 WFS 内部参考的准平相位残差压到最小，并留下可复原的最佳相位。

流程入口：`uv run python -m ao_shaping.tools.wfs.zernike_correction`。

## 排查与控制律修正

1. **WFS 参考文件兜底**：`save_user_ref()` 的备份文件名按 `WFS*{serial}*.ref` 匹配，避免此前只找固定前缀失败。
2. **闭环积分器**：原 `leak=0` 使积分器每轮清零、系数无法累积，实测多组增益下振荡。改为 `leak=1.0` 增量积分 `c ← c − gain·pinv(M_ctl)·w`。
3. **剔除响应矩阵 piston 行**：第 0 行受 WFS 参考面偏置与平移污染，纳入最小二乘会把条件数从 11.4 抬到 21.0，并迫使解去拟合不可控的 piston。控制反解中置零第 0 行，矩阵原样保留并落盘。
4. **模型自检增量预测**：按每轮增量 `Δc = c_total − c_prev` 预测 `w_prev + M·Δc`，避免累计系数重复计数把预测比值抬到虚高 22.8；修正后正常闭环比值落在 0.87~1.17。
5. **纯平参考容差**：4 ms 曝光下 WFS 纯平 RMS 实测 0.058~0.102λ，固定 0.05λ 必然误报。默认容差改为 0.12λ（`--flat-rms-tol` 可调），并保留告警不阻断。

## 实测结果

最终一次完整流程（`report_20261224_100140.json`）用的是修正后的代码，但该轮 SLM 位移标定落在 `shift=(40,100)`、响应矩阵半径 240 px，闭环 RMS 0.8224→0.3847λ（53%）；

最好的一轮为 `report_20261224_095634.json`：

| 项目 | 数值 |
|---|---|
| SLM 位移标定 | `shift=(35,95)` |
| 响应矩阵半径 | 300 px |
| 纯平参考 RMS/PV | 0.0911λ / 0.8161λ |
| 最佳参数 | `gain=0.8`、`leak=1.0`、`best_iter=4` |
| RMS | 0.8508 → 0.2559λ（-69.9%） |
| PV | 4.0117 → 2.4205λ |
| Zernike 残差范数（piston 已置零） | 0.9527 → 0.0705λ |
| 模型自检比值 | 0.926 |

同轮其他增益：`gain=0.5` 为 0.2874λ（-66.1%），`gain=1.0` 为 0.3040λ（-64.8%）。三轮实测整体改善 53%~70%，说明闭环有效，但逐轮 RMS 差异较大，与位移/半径自动标定漂移及 WFS 重复性一致；单次最低值为 0.2559λ，不应把不同轮次的 before/after 直接做更精细的横向比较。

## 最佳结果保存与复现

- 最佳相位 CSV：`data/debug/zernike_correction_20261224/corrections/slm_corr_22030090_1064nm_shift35_95_R300_20261224_100016.csv`（1200×1920 弧度）。
- 配套元数据：同名 sidecar JSON（shift、半径、λ 系数、复现步骤、矩阵路径）。
- 原始矩阵与逐轮数据：`data/debug/zernike_correction_20261224/debug_20261224_095634/`。
- 平场参考备份：`debug_20261224_095634/refs/WFS_M01060907_MLA150M-5C_2_20261224_095726.ref`。

复原必须以 CSV 数据区为弧度，先按 sidecar 设置 `shift_x/shift_y` 再下发给 SLM（不能走只接受灰度的 `load_gray_from_csv`/`csv_to_phase`）：

```bash
uv run python -m ao_shaping.tools.wfs.zernike_correction \
  --restore-from data/debug/zernike_correction_20261224/corrections/slm_corr_22030090_1064nm_shift35_95_R300_20261224_100016.json \
  --restore-ref data/debug/zernike_correction_20261224/debug_20261224_095634/refs/WFS_M01060907_MLA150M-5C_2_20261224_095726.ref \
  --slm-number 1 --slm-wavelength 1064 --wfs-exposure-ms 4.0 --n-avg 3 \
  -o data/debug/zernike_correction_20261224
```

复原实测通过：SLM 已停在该最佳相位（配置 `shift=(35,95)`），参考备份加载成功；用 WFS 内部参考复核 RMS 0.3092λ、PV 3.2279λ，校验记录在 `data/debug/zernike_correction_20261224/restore_check_20261224_101310.json`。复核值略高于当轮闭环读数 0.2559λ，属于重新开机后的重复性差异。

## 回归测试

- `tests/ao_shaping/tools/wfs/test_zernike_correction_control.py`：系数键读取、积分器收敛（增益 0.5/0.8/1.0）、`leak=0` 不积分、CSV+sidecar 解析、复原顺序（设置 shift 后才下发相位）与内部参考校验。
- `tests/ao_shaping/drivers/wfs/test_save_user_ref_fallback.py`：参考文件兜底匹配。

## 移交与后续

- 当前 SLM 已保持在最佳整平相位上，可直接继续其他光路实验；若需重新优化，先跑 `--stage all` 再按需 `--restore-from` 回到最佳回合。
- 尚未把本结论写入正式报告；如需作为冻结结论，应以正式报告形式落盘并登记溯源。
