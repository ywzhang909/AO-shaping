# models_analysis 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 2 条。

## T-undated-02 2. 修复RMS奖励函数

- **日期**：未标注　**状态**：未标注　**证据密度**：4
- **证据来源**：标题信号
- **来源报告**：[reward_analysis.md](../../../models_analysis/reward_analysis.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-modelsanalysis-01

```python
elif self.reward_type == 'rms':
    # 使用RMS作为奖励（越小越好），进行缩放
    # RMS通常在0-2弧度之间，我们将其映射到奖励
    reward = 1.0 / (1.0 + rms)  # 当rms=0时reward=1，当rms很大时reward接近0
```

## T-undated-01 1. 修复Strehl计算

- **日期**：未标注　**状态**：未标注　**证据密度**：3
- **证据来源**：标题信号
- **来源报告**：[reward_analysis.md](../../../models_analysis/reward_analysis.md)
- **设备任务启动脚本**：`未登记溯源`（未登记，见 report/_migration/MIGRATION_INDEX.md 的 FILL_PROVENANCE）
- **关联排障条目**：T-modelsanalysis-01

```python
def compute_strehl(self, E: np.ndarray) -> float:
    intensity = np.abs(E)**2
    peak_intensity = np.max(intensity)
    
    # 使用保存的理想峰值
    ideal_peak = getattr(self, 'ideal_peak', 1.0)
    
    strehl = peak_intensity / (ideal_peak + 1e-10)
    return np.clip(strehl, 0, 1)
```

