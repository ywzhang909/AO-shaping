# slm_pib_bench 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 1 条。

## F-undated-01 3.3 自由度稀释: SNR 层面成立, 但**不是**实验失效的原因

- **日期**：未标注　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[EXPERIMENT_REPORT.md](../../../slm_pib_bench/pib_bench_report/EXPERIMENT_REPORT.md)
- **设备任务启动脚本**：`scripts/slm/generate_pib_bench_report.py`
- **关联排障条目**：待归纳

`snr_sweep` 在同 delta 下测得单模式 SNR 2.25 vs 54 自由度 SNR 1.34, 稀释确实存在。
但实验把 n_max 从 9 降到 1 (54 → 3 自由度, 稀释应大幅减轻) 后
**表现反而更差** (accepted 3/200, late_gain −2.0%)。

因此: **稀释能解释 SNR 数值, 不能解释实验为什么不收敛**。
主导因素是慢漂移污染梯度估计 (§3.4), 而非信号被摊薄到各模式。

