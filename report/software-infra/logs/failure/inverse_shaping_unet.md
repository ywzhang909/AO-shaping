# inverse_shaping_unet 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 1 条。

## F-undated-01 3. 一个必须记录的数据事实：平场退化

- **日期**：未标注　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[report.md](../../../inverse_shaping_unet/inverse_shaping_report/report.md)
- **设备任务启动脚本**：`scripts/ml/generate_inverse_shaping_report.py`
- **关联排障条目**：待归纳

抽样物化（每个家族约 10 条）发现：**相当一部分家族的目标相位是常数**（`phase_sin ≡ 0`，`phase_cos` 只有约 3 个不同取值），即 SLM 下发的是平场。

| 家族 | 抽样 | 退化 | 有结构 |
|---|---|---|---|
| `slm_pib` | 10 | 1 | 9 ✅ |
| `slm_pib_online` | 10 | 1 | 9 ✅ |
| `slm_gsnet_square` (freeform) | 10 | 0 | 10 ✅ |
| `sim_calib_abba` (freeform) | 10 | 0 | 10 ✅ |
| `slm_zernike_shaping` | 10 | 10 | 0 ❌ |

**这条结论是被一次错误推断纠正后才得到的**：最初只抽样了每个家族的**第一条**记录，看起来像「99% 的语料退化」；重新抽样后 `slm_pib`（占语料 88.8%）其实是正常的。按家族逐条抽样的结论才是可用的。

影响：`slm_zernike_shaping`（1,010 条）在平衡采样下占每个 epoch 约 12.4%，其目标是常数相位。这些样本不会教模型任何相位结构，但会抬高 `phasor_mae`。**是否剔除应当用实验决定，本报告不擅自过滤。**

