# zernike_r2_baseline 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 1 条。

## F-undated-01 8.1 这 0.03 差异已定位(不是缓存 bug,是两条不同的裁剪+归一化实现)

- **日期**：未标注　**状态**：未标注　**证据密度**：7
- **证据来源**：标题信号
- **来源报告**：[report.md](../../../zernike_r2_baseline/pod_ridge/report.md)
- **设备任务启动脚本**：`scripts/ml/diagnose_pod_ridge.py`
- **关联排障条目**：待归纳

**排查过程**(`scripts/ml/diagnose_peak_pipeline_gap.py`、`scripts/ml/diagnose_peak_cache_key.py`):

1. `direct(peak)` 与 `abs255` 后手动 `/max` 有 **48.6% 像素不同**(max|d| = 0.358);
   两者代数上应恒等 ⇒ 差异来自别处。
2. **缓存被排除**:`cached(peak) == direct(peak)`、`cached(abs255) == direct(abs255)`
   都是 **0% 像素不同** ⇒ `.hw_cache` **确实按 `image_mode` 正确分键**,没有串味。
3. 突破口:**101/101 帧的 max 都由 >1 个像素同时取得**(平台顶)。
4. 根因在 `src/ml/hwdataset/transforms.py:555-566`:`"peak"` **提前 return**,
   走的是 `ml.gsnet_debug.offline.farfield_to_grid`;而 `abs255`/`robust`/`raw`
   走 `_anchored_window`。两条路径**裁剪原点与归一化尺度都不同**:

   | mode | 0 级定位 | 尺度 |
   |---|---|---|
   | `peak` | `zero_order_center(refine=False)` = 裸 `np.argmax`(`offline.py:531-534`) | 除以**单个**最亮像素 |
   | `abs255` / `robust` | `_anchored_window` 去尖峰(`despike_k=3`,AGENTS 记录) | `abs255` 除 255;`robust` 除亮像素中位数 |

   `peak` 的裁剪原点会被**热像素**带走(平台顶 + argmax 取首个索引 ⇒ 原点可能偏心),
   尺度也被热像素设定 —— 这正是 `transforms.py:525-528` 已经写下的理由
   ("`peak` removes the gain but divides by a **single pixel** … so peak mode is
   set by detector defects rather than by the beam")。本次给出了它的**量化后果**:
   换到 `peak` 会同时改变裁剪窗口与尺度标度,在常数基线上值约 **0.03 R²**。

**结论**:两个 `r2_const` 各自都对,只是**测的不是同一个估计量**。
`image_mode="peak"` 与"把 64×64 网格除以自己的 max"**不是同一件事**,
跨脚本比较 `r2_const` 绝对值前必须先确认 mode 与裁剪路径一致。

**副产品**:这一条独立地支持了 `train_coeff` 默认值回滚到 `robust` 的决定 ——
`robust` 存在的理由(热像素不得决定裁剪与尺度)现在有了实测支撑。

