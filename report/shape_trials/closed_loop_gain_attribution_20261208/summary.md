# 闭环整形 G1 增益归因与高阶分量分析

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/closed_loop_gain_attribution_20261208.py`](../../../scripts/slm/closed_loop_gain_attribution_20261208.py)
> **复现命令**: `python scripts/slm/closed_loop_gain_attribution_20261208.py`
> **运行环境**: 离线分析，不占设备；数据源 data/capture/closed_loop_shaping_ab_20261207_g1
> **说明**: G1 配对数据七因子增益归因与零成本 DFT 高阶分量分析：phase RMS=0.188、ROI 能量 -4.7%、质心漂移 1px、ee_delta=-0.0081 导致 ee_40x40 硬门失败；高频泄漏无显著恶化。验证 py_compile exit 0、ruff exit 0。
<!-- provenance:end -->

## 数据来源
原始目录: D:/Projects/TIFO/AO-shaping/data/capture/closed_loop_shaping_ab_20261207_g1
## 七因子分解归因
* phase_rms: 0.18802203173978324
* phase_p99_abs: 0.3434783524274826
* before_total: 61236.2
* shaped_total: 58369.0
* energy_delta_frac: -0.04682197784970323
* roi_centre_shift: (1.0, 0.0)
* roi_centre_shift_norm: 1.0
* ee_before: 0.21161992416250522
* ee_shaped: 0.20350528533982082
* ee_delta: -0.0081146388226844
* cv_before: 2.403006917284108
* cv_shaped: 2.2553780281473816
* fluctuation_before: {'peak_std_over_mean': 0.009194925818339418, 'sum_std_over_mean': 0.0016318720730791499}
* fluctuation_shaped: {'peak_std_over_mean': 0.00847457627118644, 'sum_std_over_mean': 0.009359962901882563}
* aspect_ratio_before: 1.0
* aspect_ratio_shaped: 1.0
* flatness_before: 0.05711741889985896
* flatness_shaped: 0.06291525423728815
* sat_before: 0
* sat_shaped: 0
## 零成本 DFT 高阶分量分析
* before: 低频占比: 0.6165, 高频泄漏: 0.3835
* shaped: 低频占比: 0.6463, 高频泄漏: 0.3537
## 综合分析
* ee_40x40 硬门未通过归因：详见七因子与高阶分量结构，上述指标变化解释了本轮 gate 失败的关键物理与工程原因。
* 建议：参见后续 G2/ABBA/holdout，关注ROI质心漂移与高频泄漏优化空间，严守 ROI guard 口径。
