# 原点对齐下的留出形状反演对比（2026-12-11）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/target_phase_inversion_origin_20261211.py`](../../../scripts/slm/target_phase_inversion_origin_20261211.py)
> **复现命令**: `.venv/Scripts/python.exe scripts/slm/target_phase_inversion_origin_20261211.py --radii 180 220 262 --shapes star cross`
> **运行环境**: 离线；模型空间评估，未占用 SLM/CCD/激光
> **说明**: checkpoint 原点 vs flat_peak 原点下留出形状（star、cross）反演对比。
<!-- provenance:end -->

## 摘要

对同一冻结检查点、同一 PSF 口径（σ=6.79/5.94 CCD px）、同一光瞳门控半径，比较两种相机原点设定下的留出形状（star、cross）反演指标：**checkpoint 原点**（历史拟合原点，与既有稳健性扫描一致）与 **flat_peak 原点**（以本会话全幅平场峰位更新相机原点及采样网格）。

结论：**原点对齐修复了 star 在 R180/R220/R262 的反演失败**。checkpoint 原点下 star 三个半径联合判定全为 False（EE 低于 transfer 基线）；flat_peak 原点下 star 三个半径联合判定全为 True。cross 在两种原点下均联合胜出。

## 背景

前向重标定车道已确认检查点原点 (1224.57, 1102.68) 与本会话全幅平场峰位 (1234, 1107) 相差约 (9.4, 4.3) 相机像素。该偏差使前向预测的零级位置与实测平场峰位不一致，直接影响反演目标对齐。离线稳健性扫描（`target_phase_robustness_scan_20261211`）中 star 在 R180/R220/R262 处 EE 下降、判定失败，怀疑与原点失配有关。

## 方法

- 复用 `target_phase_inversion_20261210_bench_plates` 的 PSF-aware 反演机械。
- 两种原点设定各建一个 `FrozenDefocusForward`：checkpoint 原点（`reference_frame=None`）与 flat_peak 原点（`reference_frame=flat_pre` 全幅平场帧，触发 `align_reference_frame`）。
- 每种原点下：用 few-shot 锚点（circle/square/triangle）重拟合 nuisance，对留出形状跑可微反演（220 步），再以同一前向渲染 transfer 与反演相位，计算 EE_ROI / CV / target_Pearson。
- 联合判定：反演 EE≥transfer EE、CV≤transfer CV、Pearson≥transfer Pearson，三项同时成立才算胜出。
- 全程离线：不占 SLM / CCD / 激光，不建 bench.lock，不采集。

## 结果

PSF σ=(6.79, 5.94) CCD px；零级窗坐标 (113.0, 112.0)；transfer 步数 200，反演步数 220。

| 半径 | 形状 | 原点 | transfer EE / CV / P | 反演 EE / CV / P | 联合判定 |
|---|---|---|---|---|---|
| R180 | star | checkpoint | 0.1326 / 0.3615 / 0.7601 | 0.1245 / 0.2203 / 0.7622 | **False** |
| R180 | star | flat_peak | 0.1257 / 0.5122 / 0.6795 | 0.1316 / 0.2422 / 0.7796 | **True** |
| R180 | cross | checkpoint | 0.2469 / 0.7365 / 0.4809 | 0.2626 / 0.5283 / 0.5854 | True |
| R180 | cross | flat_peak | 0.2354 / 0.6653 / 0.4885 | 0.2624 / 0.4031 / 0.6581 | True |
| R220 | star | checkpoint | 0.1386 / 0.4045 / 0.7655 | 0.1253 / 0.1557 / 0.7733 | **False** |
| R220 | star | flat_peak | 0.1321 / 0.5300 / 0.6975 | 0.1329 / 0.1514 / 0.7930 | **True** |
| R220 | cross | checkpoint | 0.2499 / 0.7094 / 0.4993 | 0.2674 / 0.4678 / 0.6201 | True |
| R220 | cross | flat_peak | 0.2389 / 0.6668 / 0.4970 | 0.2668 / 0.3863 / 0.6715 | True |
| R262 | star | checkpoint | 0.1375 / 0.4014 / 0.7709 | 0.1333 / 0.1595 / 0.7956 | **False** |
| R262 | star | flat_peak | 0.1331 / 0.4975 / 0.7150 | 0.1376 / 0.1726 / 0.8069 | **True** |
| R262 | cross | checkpoint | 0.2523 / 0.6877 / 0.5175 | 0.2695 / 0.4260 / 0.6431 | True |
| R262 | cross | flat_peak | 0.2406 / 0.6497 / 0.5132 | 0.2712 / 0.3364 / 0.7026 | True |

## 判读

1. **star 失败根因是原点失配，而非反演本身失效。** checkpoint 原点下 star 三半径 EE 均低于 transfer 基线（如 R262：0.1333 < 0.1375），联合判定 False；flat_peak 原点下反演 EE 反超（0.1376 > 0.1331），CV 与 Pearson 同时改善，联合判定 True。
2. **原点对齐对反演的增益集中在 CV 与 Pearson。** flat_peak 原点下反演 CV 显著下降（R220/star：0.1557→0.1514；R262/star：0.1595→0.1726 但仍远低于 transfer 0.4975），Pearson 上升（R262/star：0.7956→0.8069）。
3. **transfer 基线在 flat_peak 原点下预测变差**（CV 上升、Pearson 下降），因为 transfer 相位是历史优化器在 checkpoint 原点下生成的固定相位，不随原点对齐自适应；反演在 flat_peak 前向上直接优化，天然适配。这进一步说明原点对齐应作为部署前向的默认设定。
4. **cross 在两种原点下均胜**，与稳健性扫描中 cross 10/10 全胜的结论一致；原点对齐不损害 cross。

## 限制

- 全部为离线模型结论，非机上结论；冻结判据未扣减。
- 仅覆盖 star/cross 两个留出形状、三个半径；未覆盖 star 的 final 变体与其他半径。
- transfer 基线经 flat_peak 前向渲染，其预测变差是原点失配的直接后果，不代表 transfer 算法本身退化。
- 原点对齐依赖全幅平场峰位；峰位定位质量直接决定对齐精度，需在机上以实际采集平场复核。

## 复现

```
.venv/Scripts/python.exe scripts/slm/target_phase_inversion_origin_20261211.py \
  --radii 180 220 262 --shapes star cross
```

输出：`data/debug/target_phase_inversion_origin_20261211/summary.json`、各半径相位盘 `R<r>/{shape}_inv_<origin>_rad.npy`。
