# 方向自适应 ABBA 离线判读（自动生成）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/direction_abba_analysis_20261201.py`](../../../scripts/slm/direction_abba_analysis_20261201.py)
> **复现命令**: `python scripts/slm/direction_abba_analysis_20261201.py --run data/debug/slm_transfer/direction_abba_20261201_r2 --design report/shape_trials/direction_abba_20261201/direction_design.json --out-json report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.json --out-md report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.md`
> **数据/关联脚本**: [`scripts/slm/direction_abba_design_20261201.py`](../../../scripts/slm/direction_abba_design_20261201.py)
> **数据/关联脚本**: [`scripts/slm/direction_abba_capture_20261201.py`](../../../scripts/slm/direction_abba_capture_20261201.py)
> **运行环境**: 纯离线判读已落盘采集；不占 SLM / CCD / 激光
> **说明**: 自适应 ABBA（r2）判读：逐方向差分/SNR/余弦/β、逐块 SNR、去相关矩阵与均匀方案对照。噪声口径=逐探针均值图逐像素 var(frames)/n（与设计 14.16 同尺度）。
<!-- provenance:end -->

- 采集目录：`data\debug\slm_transfer\direction_abba_20261201_r2`
- 设计：`report\shape_trials\direction_abba_20261201\direction_design.json`
- 窗口：crop=128，origin_xy=[1164, 1040]

## 逐方向

| 方向 | 块 | 探针 | frames | diff_rms | noise_rms | snr_pooled | cos | β | ci95 | stopped_by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 2 | 8 | 40 | 527.3 | 26.75 | 19.71 | 0.937 | 1.375 | [1.371, 1.38] | target_reached |
| E2 | 2 | 8 | 40 | 378.9 | 24.25 | 15.62 | 0.7242 | 0.8397 | [0.8297, 0.8498] | target_reached |
| E3 | 2 | 8 | 40 | 288.8 | 24.37 | 11.85 | 0.3926 | 0.3538 | [0.3433, 0.3643] | target_reached |
| M2 | 2 | 8 | 40 | 463.1 | 25.6 | 18.09 | 0.9726 | 1.158 | [1.153, 1.163] | target_reached |

## 逐块对差（复算 − 在线）

| 方向 | 块 | diff_rms | noise_rms | diff_snr | cos |
| --- | --- | --- | --- | --- | --- |
| E1 | b01 | 0 | 0 | 0 | 0 |
| E1 | b02 | 0 | 0 | 0 | 0 |
| E2 | b01 | 0 | 0 | 0 | 0 |
| E2 | b02 | 0 | 0 | 0 | 0 |
| E3 | b01 | 0 | 0 | 0 | 0 |
| E3 | b02 | 0 | 0 | 0 | 0 |
| M2 | b01 | 0 | 0 | 0 | 0 |
| M2 | b02 | 0 | 0 | 0 | 0 |

## 去相关核验

| 对 | 实测余弦 | 设计余弦 |
| --- | --- | --- |
| E1_E2 | 0.09929 | -1.502e-15 |
| E1_E3 | -0.08854 | 8.469e-16 |
| E2_E3 | -0.8437 | -1.995e-16 |
| M2_E1 | -0.9917 | -0.984 |
| M2_E2 | -0.1426 | 0.0417 |
| M2_E3 | 0.1075 | -0.0332 |

## 与均匀逐模式方案对比

| 指标 | 方向方案 | 均匀方案 | 说明 |
| --- | --- | --- | --- |
| 探针数 | 32 | 168 | 方向块 × 4 探针 |
| 帧数 | 160 | 840 | 探针数 × 每探针帧数 |
| 可测方向数（SNR≥6） | 4 | 1 | 新方案用 snr_pooled；原方案用 per_mode 的 diff_snr_median |
| 方向一致性（实测余弦） | 0.8306 | 0.01368 | 新方案是合并差分 vs 设计预测的余弦中位；原方案是 direction_corr_median |
| 每探针平均可测信息（SNR²/探针数，启发式） | 34.38 | 0.1098 | 启发式指标：不是严格统计量，只用于比较同等探针预算下的分辨力 |
