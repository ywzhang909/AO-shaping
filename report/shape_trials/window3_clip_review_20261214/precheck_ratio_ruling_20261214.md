# 调制预检门限裁定：S1b 0.808 记为旋转前基准、已失效（2026-12-14）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/hwverify_halfplane_20261214.py`](../../../scripts/slm/hwverify_halfplane_20261214.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_s1b_discriminators_20261209.py`](../../../scripts/slm/hwverify_s1b_discriminators_20261209.py)
> **运行环境**: 离线；人工撰写裁定，只读 data/capture/hwverify_s1b_20261209T043438Z、halfplane_boundary_20261214、hwverify_s1b_rerun_20261214，未占用 SLM/CCD/激光
> **说明**: S1b 0.808 记为旋转前基准、已失效；预检结论需决策，C 步重扫继续阻塞。重跑 hwverify_s1b_rerun_20261214 由另一条线发起。
<!-- provenance:end -->

## 1. 裁定

- `MOD_RATIO_S1B = 0.80832`（来源 `data/capture/hwverify_s1b_20261209T043438Z/s1b_run.json`，字段 `center_intensity_ratio_f2_over_f0`）记为**旋转前基准、已失效**，不再作为预检门限使用。
- 窗口④前的调制预检结论记为**需决策**（非 PASS，非 FAIL）。
- 窗口③ C 步细网格重扫**继续阻塞**，直到新几何下的预检基准经预注册并实测确认。
- 冻结标准不放宽；`MOD_RATIO_GATE_HI = 0.95` 不改动。

## 2. 证据

| 运行 | git_head | 几何（面板中心, 半径） | center_intensity_ratio F2/F0 | total_energy_ratio F2/F0 | verdict |
|---|---|---|---|---|---|
| S1b 原始 `hwverify_s1b_20261209T043438Z` | （旋转前） | (1050, 712), 262 | 0.80832 | 1.00764 | panel_responds |
| halfplane 预检 `halfplane_boundary_20261214` | `ae5b45f8` | (1320, 824.5), 360 | 0.95922 | —（energy_near_s1b=true） | modulation_precheck_failed |
| S1b 原口径重跑 `hwverify_s1b_rerun_20261214` | `8afafea8` | (1050, 712), 262 | 0.31931 | 0.99791 | panel_responds |

- 重跑沿用 S1b 原中心与半径，在当前 HEAD 下中心比值为 0.319，复现不了 0.808；halfplane 在新中心下为 0.959。两者方向相反。
- 重跑 D1 SNR 7.50、D2 拟合 r²=0.99998、F3/F0=0.964、36 帧饱和 0：面板与驱动链响应正常。
- 重跑 notch 偏离瞳心 40.05 cam px，与 90° 物理旋转后几何改变一致。
- 结论：0.808 依赖旋转前的光瞳/面板对应关系，旋转后不可迁移；比值差异主要来自几何，不能据此判定调制失效或通过。

## 3. 说明

- 重跑 `hwverify_s1b_rerun_20261214` 由另一条线发起（pid 34424），收尾 camera_closed/slm_closed/lock_released 均为 true；本线未重复上设备。
- 原始数据只读，未改动；历史报告与预注册阈值未改动。

## 4. 解除阻塞所需

1. 在新中心 (1320, 824.5) 下预注册新的调制预检观测量与门限（采集前冻结）。
2. 经用户放行后实测确认，再恢复 C 步重扫或 issue #267 半平面边界扫描。
