# Task A 基线复核与三处冻结前口径问题（2026-12-17）

范围：仅离线孪生 `ml.sim2f.Sim2f`（`grid=128, fft_n=512, ccd_px=256`，`errors=ideal`、`exposure_ms=0`）。
所有数值由 `ml.jepa.bench.eval.task_a_row` 计算，即 `ml.zernike.metrics.roi_shape_terms` +
`per_sample_beam_metrics`；脚本 `scripts/ml/jepa/baseline_task_a.py`，原始 JSON
`data/debug/jepa/task_a_baseline/baseline_metrics.json`。

**冻结决定（用户确认，2026-12-18，已回写协议 `docs/slm/jepa_offline_protocol_20261217.md`）**：

1. 主判据改为 `shape_sum_delta = shape_sum − target_shape_sum`，`pib_term` 与 `uniformity` 并列报告，不做等权合成排序。
2. teacher 标签生成约 45.6 min 计入数据生成阶段（不占单臂 10 分钟预算），训练集按 1800 标签规划；A3 标为「上界参考」。
3. 补 `ring` 族与 `medium` 尺寸档；实测 8 族 × 3 档 = 24 格，`split_of` 令 12 格进 train、12 格进 test，test 覆盖全部 8 族。

## 1. 复核的臂与数据规模

`TaskAConfig(seed=0, n_test=3, n_val=0)`，冻结划分规则 `split_of` 下 `test` 段共 36 个场景
（12 个（族 × 尺寸）格子，每格 3 个；`size_tiers = ("small","medium","large")`，
`FAMILIES = ("square","rect","disc","cross","two_spot","ring","triangle","ellipse")`）。
`teacher_iters=300`（与 `sim2f` 既有标签口径一致）。

| 臂 | pib_term | uniformity | shape_sum | shape_sum_delta | 用时（CPU） |
|---|---|---|---|---|---|
| A0 flat | 0.9893 | 0.3042 | 1.2934 | −0.3127 | 1.0 s |
| A1 GS 5 迭代 | 0.3430 | 0.6953 | 1.0383 | −0.5678 | 8.9 s |
| A1 GS 20 迭代 | 0.3542 | 0.7399 | 1.0941 | −0.5119 | 20.2 s |
| A1 GS 60 迭代 | 0.3512 | 0.7431 | 1.0943 | −0.5118 | 55.4 s |
| A2 SPGD 20 步（12 阶 Zernike，41 次评估） | 0.9755 | 0.3741 | 1.3496 | −0.2565 | 6.7 s |
| A3 teacher 300 迭代（上界参考） | 0.8822 | 0.5968 | 1.4789 | −0.1271 | 见 §3 |

同一批 36 个场景的 `target_shape_sum` 均值为 1.6061。`shape_sum_delta` 按
`shape_sum − target_shape_sum` 逐场景计算后取均值；上表是 36 场景的算术平均，
逐场景数值、族/尺寸分层均值与 `split_sha256` 见 JSON。

## 2. 问题一：`pib_term` 与 `shape_sum` 的方向不是「越大越好」的同向指标

`pib_term` 来自 `ao_shaping/utils/image/target/metrics.py:314 rms_pib_terms`，定义是
「窗口内总光量落入目标 ROI 的比例」；`uniformity` 是 `1 - u/(1+u)`（`u = std/mean`）。
`shape_sum = pib_term + uniformity`（`ml/zernike/metrics.py:364`）在二者间等权。

实测后果：

- flat：`pib_term` 均值 0.9893，`uniformity` 0.3042。未整形时几乎全部光都在 ROI 内，
  所以 flat 的 `pib_term` 天然接近 1。
- GS 60 迭代：`pib_term` 掉到 0.3512，`uniformity` 升到 0.7431。
- teacher 300 迭代：`pib_term 0.8822`、`uniformity 0.5968`，`shape_sum` 1.4789，
  贴近 `target_shape_sum` 1.6061。

即：**平场是「pib 满分、uniformity 极差」的极端解；GS 是「uniformity 满分、pib 极差」
的另一个极端；teacher 两者兼顾。** 用 `shape_sum` 单独排序时，GS（1.04–1.09）
反而低于 flat（1.29），这不是 GS 失败，而是两个极端在等权和下互有胜负：GS 换来
+0.39～+0.44 的 `uniformity`，付出 −0.64 的 `pib_term`。
SPGD 在同样「只许看远场帧」的信息条件下几乎不动（`shape_sum` 1.3496，`pib_term` 0.9755），
说明 41 次评估的预算不足以在 12 阶 Zernike 子空间里搬动光斑形状。

另有一处实现细节：`rms_pib_terms` 的 `pib_term` 先对整幅帧做 `p / p.sum()`，而
`Sim2f` 的 `fft_n=512` 焦点场在 `ccd_px=256` 窗口内截取时，窗口外仍有能量（GS 把光
推到窗口边缘与窗口外）。协议 §3.1 写的是「CCD 远场帧」，帧本身即窗口，二者一致；
分母口径为「CCD 窗口内总光量」，不另改。

## 3. 问题二：teacher 是「上界」还是「同预算对照」

本机 RTX 5080 Laptop 实测（`scripts/ml/jepa/probe_teacher_cost.py`，GPU 与其他车道共享）：
300 迭代 teacher 每标签 `1.52 s`，1800 个标签约 `45.6 min`。

影响：teacher 若按协议 §3.2 的 A3 出现在对照表里，它不可能满足 §7 的「单臂 10 分钟」
预算，只能标为「上界参考」，且其标签成本要单独计入「数据生成」而不是「单臂推理」。
另外 A4 监督 U-Net 的训练依赖同一批标签，若标签数量按 10 分钟/臂规划，训练集会被
压到约 30 个样本，不足以训练任何网络。冻结决定见文首第 2 条。

## 4. 问题三：目标族抽样不是分层的

`TaskAEnv._build_scenarios` 用 `split_of(family_index, size_index)` 决定划分，
**在 RNG 抽样之前**，所以每个（族 × 尺寸）格子整体落进 train 或 test，不会同时出现
在两侧。冻结前的代码是 7 族 × 2 档 = 14 格，test 7 格只覆盖 5 个族（`square` 与
`rect` 不出现），与协议 §3.1 的「6 族 × 3 档」对不上。冻结时按文首第 3 条补齐
`ring` 族与 `medium` 档，现为 8 族 × 3 档 = 24 格，test 12 格覆盖全部 8 族
（每族至少一档，且同族 train/test 的尺寸档不同）。

## 5. 不受上述问题影响的结论

- GS 传播约定与孪生一致：把 GS 相位在 `pupil_mask` 外清零与不清零，指标完全相同
  （`nominal_illumination` 在建模盘外为 0），说明解析传播（`norm="ortho"` +
  `fftshift/ifftshift` + 孪生自己的入射幅值）无需替换为 `sim.field()`。
- GS 实现无能量泄漏错误：四种幅值替换（`hard`/`hard_i` 窗口外置零、`blend`/`blend_i`
  窗口外保留当前幅值）实测两两逐位一致，差异只在「窗口外是否强制置零」；本文件
  §2 的 GS 数字用的是 `hard`。
- 掩膜族（`triangle`/`ellipse`）几何低于 24 px 下限时，原实现按「乘 (1-0.02·step)」
  收缩掩膜不能改变几何尺寸（二值阈值化后无效）；已改为按 5% 步进放大地形到
  `mask_target` 接受，并把 `size_px` 改写为被接受的实际尺寸、记录 `size_growth`。
