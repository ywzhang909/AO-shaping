# 路线 (b) 几何写入后的实机短闭环：CCD 实拍与可视化佐证（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/model_in_loop_hw_runbook.py`](../../../scripts/slm/model_in_loop_hw_runbook.py)
> **数据/关联脚本**: [`scripts/slm/analyze_shortloop_20261203.py`](../../../scripts/slm/analyze_shortloop_20261203.py)
> **数据/关联脚本**: [`scripts/slm/verify_bench_geometry_shortloop_20261203.py`](../../../scripts/slm/verify_bench_geometry_shortloop_20261203.py)
> **数据/关联脚本**: [`src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py`](../../../src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py)
> **运行环境**: 离线+硬件
> **说明**: 几何写入运行路径后的 shape-only 短闭环：CCD 实拍 + 可视化佐证。CV 1.1787→1.0166、flat 0.1852→0.2111（改善），EE 0.00814→0.00503（下降）；如实记为混合结果，未声称方形整形成功。报告页面: http://127.0.0.1:3425/a/47rug7nexkubrd7wdqy56pybum/
<!-- provenance:end -->

## 摘要

把路线 (b) sweep 重算几何写入运行路径 `data/model_in_loop_hw/bench_geometry.json` 后，执行一次 `--stage shape` 短闭环（SLM #1 + Daheng CCD，12-bit / 0.05 ms，150 步 Step B）。实拍与量化结果一致：**CV 从 1.1787 降到 1.0166（更平），flatness 从 0.1852 升到 0.2111，但 40×40 目标 ROI 的环围能量 EE 从 0.00814 降到 0.00503**。也就是说这一轮把中心尖峰的能量摊开、均匀度改善，但还没有把能量收进目标方形区。按实测如实记为「CV 更平、EE 下降」的混合结果，不包装成成功的方形整形。

设备占用与释放：SLM #1 + Daheng CCD，2026-12-03 20:13:06 +08:00 开始，20:17:28 +08:00 正常关闭 SLM #1（日志「成功关闭SLM #1」），`.device.lock` 无残留，全程未占用其他设备。

## 1. 实验设置与口径

| 项 | 值 | 来源 |
|---|---|---|
| 几何 | `panel_disc_radius=262`、`region=256`、`far_field_size=4096`、`camera_px_per_model_px=0.9231234723925487`、`correlation=0.9540733242384101`、`method="sweep"` | `data/model_in_loop_hw/bench_geometry.json` |
| 门控量 | `aperture_radius_panel_px=262.0`（硬边孔径）；`beam_waist_panel_px=524.0`（模型腰斑，两者不可互换） | 同上 |
| 目标 | 40 camera px → 43 model px，方形 mask | `--target-cam-px 40` |
| 优化 | Step B 150 步、lr=0.05，loss 10.5395 → 0.4207 | `shape_shortloop_20261203.log` |
| 相机 | Daheng，12 bit（满量程 4095），0.05 ms | runbook 参数 + 设备回读 |
| 指标口径 | `square_metrics_at_zero_order` / `compute_square_metrics`，40×40 半开盒 | `src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py`、`src/ao_shaping/utils/image/beam_metrics.py` |

执行入口（离线自检通过后，用户确认才上机）：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/slm/model_in_loop_hw_runbook.py --stage shape --out data/model_in_loop_hw --region 256 --far-field-size 4096 --collect-disc 262 --zernike-radius 262 --illumination-radius-px 262 --pupil-center 1050,712 --target-cam-px 40 --shape-iterations 150 --exposure-ms 0.05 --bit-depth 12 --frames 3 --discard 3 --settle-s 0.5 --stable-tol 0.02 --max-wait-s 6.0 --slm-number 1 --slm-wavelength 1064 --cam-type daheng --cam-id 0 --save-frames
```

## 2. CCD 原始实拍

原始采集帧保存在 `data/model_in_loop_hw/frames/shape/`，报告副本在 `assets/`。图为 matplotlib `inferno` 渲染（含 colorbar），不是数据制品。

| 图像 | 内容 | 峰值 (ADU) | 满量程占比 |
|---|---|---|---|
| [`before_ccd.png`](assets/before_ccd.png) | 平面相位（flat SLM）下的 0 级光斑 | 2091 | 51% |
| [`after_ccd.png`](assets/after_ccd.png) | 150 步 Step B 后的远场 | 1131 | 28% |
| [`shaped_phase.png`](assets/shaped_phase.png) | 写入 SLM 的整形相位面板 | — | — |

![CCD before](assets/before_ccd.png)

![CCD after](assets/after_ccd.png)

全幅 2592×1944 上 40 px 目标区很小，因此下面用派生图放大到零级附近再看细节。

## 3. 可视化分析

### 3.1 全幅对比（统一色标）

![fig1](figures/fig1_ccd_full_compare.png)

青色方框是 40×40 目标 ROI。两幅共用色标（0–2091 ADU），可以直接看出整形后峰值下降。

### 3.2 零级附近放大（±60 px，统一色标）

![fig2](figures/fig2_roi_zoom.png)

before 是偏三角的尖峰，shaped 后核心变小、峰值降低，但还没有出现方形平顶的直边。

### 3.3 过零级横纵剖面

![fig3](figures/fig3_profiles.png)

横、纵剖面都显示尖峰从约 2090 ADU 降到约 1100 ADU，两翼略抬升——这正是「能量被摊开、CV 下降」的直接图像证据。

### 3.4 SLM 相位（mod 2π 包裹）

![fig4](figures/fig4_slm_phase.png)

面板相位原始范围 −4.92…+4.61 rad，超过 2π；写入前按 `np.mod(phase, 2π)` 包裹，与 SLM `create_phase_from_array()` 一致。图中显示的是包裹后 0–2π 的分布。

### 3.5 方形指标对比

![fig5](figures/fig5_metrics.png)

CV 与 flat 朝好的方向变，EE 朝坏的方向变，三项不同步。

### 3.6 径向平均强度

![fig6](figures/fig6_radial.png)

r≈0–10 px 均值下降，r≈15–35 px 两者接近，说明核心能量向外扩散；目标半边长 20 px 以内没有形成能量堆积。

## 4. 量化结果

| 指标 | before | shaped | 变化 | 方向 |
|---|---|---|---|---|
| `uniformity_cv` | 1.1787 | 1.0166 | −0.1621 | 越低越平，**改善** |
| `flatness_factor` | 0.1852 | 0.2111 | +0.0259 | 越高越平，**改善** |
| `encircled_energy`（90%，40 px ROI） | 0.00814 | 0.00503 | −0.00311 | 越高越集中，**下降** |
| `aspect_ratio` | 1.071 | 1.133 | +0.062 | 离 1 更远，略变差 |
| 峰值 ADU | 2091 | 1131 | −960 | 尖峰被压低 |
| 零级中心 (px) | (1228, 1104) | (1227, 1103) | 移动 1 px | 量级内稳定 |

用 before 的中心重算 shaped（`shaped_at_before_center`）得 CV=1.0213、EE=0.00501，与自动定心的 1.0166 / 0.00503 接近，说明 1 px 中心漂移不是指标变化的主因。完整数值见 [`analysis.json`](analysis.json)。

## 5. 逐项核查：算法改进在实机上带来了什么

| 改进点 | 实机证据 | 结论 |
|---|---|---|
| `aperture_radius_panel_px` 作为唯一门控 | runbook 日志 `disc=262px`；运行几何 `aperture_radius_panel_px=262.0`，与写入 GATE 一致 | 口径统一，未出现 waist/孔径混用导致的 ROI 错位 |
| tilt 越界只推荐修正 scale、不自动改几何 | `calibration_notes` 保留 0.13x 告警与推荐 7.2531；本次 shape 仍用 ramp scale 0.9231 | 未被不可信 tilt 带偏；但推荐值尚未验证 |
| 相位 `np.mod(phase, 2π)` 包裹 | `shaped_phase.png` 与 fig4：面板相位 −4.92…+4.61 rad，写入包裹到 0–2π | 硬件侧无超界写入 |
| JSON 写盘/回读 round-trip | shape 阶段从 `bench_geometry.json` 直接读到 region=256 / 4096 / 262 / corr=0.954，与写入值逐项一致 | 复原能力在实机入口得到验证 |
| 离线短闭环与设备入口解耦 | 先跑 `verify_bench_geometry_shortloop_20261203.py`（`SHORTLOOP_EXIT=0`），再单条 `--stage shape` 完成，未触发 `--dry-run` 回写 | 避开了 dry-run 覆盖几何的陷阱 |
| 能量集中度（EE） | 0.00814 → 0.00503 | **未改善**；摊平不等于成形，仍需后续闭环把能量推入目标 |

## 6. 判读与后续

1. 本轮是几何写入后的第一次短闭环，目标是验证「写入的几何能被 shape 入口正确消费」。这一点达成：参数、图像、指标、日志四路自洽。
2. 均匀度（CV/flat）改善而 EE 下降，说明当前 150 步 Step B 仍停在「把尖峰摊开」阶段，没有收敛到方形平顶。不能据此声称整形成功。
3. 下一步若继续，应把 EE 纳入目标或延长迭代/调整权重，并复测零级中心与曝光，而不是直接放大本轮结论。
4. tilt 推荐 scale 7.2531 与 ramp scale 0.9231 的差异仍未解释；本轮只做到「不被误导」，没有做到「解释差异」。

## 7. 复现命令（离线，只读）

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/slm/analyze_shortloop_20261203.py
.\.venv\Scripts\python.exe scripts/report/render_report_artifact.py report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.md --max-image-mb 6 --max-total-image-mb 40
```
