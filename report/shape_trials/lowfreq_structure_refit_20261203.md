# 低频结构自由度重拟合与门禁验收报告（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/transfer/fit.py`](../../src/ao_shaping/tools/slm/transfer/fit.py)
> **数据/关联脚本**: [`src/ao_shaping/algorithm/signal_processing/defocus_forward_core.py`](../../src/ao_shaping/algorithm/signal_processing/defocus_forward_core.py)
> **运行环境**: 离线；未占用 SLM / CCD / 激光
> **说明**: 低频结构自由度（phase' = phase + (g-1)*(lowpass12(phase)-mean)）重拟合 calib1920 的三栏验收报告：warm-start 自 delivery1920，输出 delivery1920_lowfreq，auto 选中 full；门禁 corr 0.9384 / rel_l2 0.3283 通过，12 探针 CV 比 0.818–1.116，部署端 frozen 前向逐位复现 fitter（max\|Δcorr\| 4.29e-08 / max\|Δrel_l2\| 8.30e-08）。解除 delivery1920 门禁阻塞，不重复实验。
<!-- provenance:end -->

> 设备声明：本报告全部工作为**离线**（结构自由度实现、离线重拟合、交叉核验、报告撰写），**未占用 SLM / CCD / 激光**；实验仅 Step C（13:20:59–13:21:20 UTC，见 [Step C 验收报告](stepC_closed_loop_acceptance_20261203.md)），本次重拟合不重复实验。
> 证据目录：`data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/`；旧检查点 `delivery1920/` 未被覆盖。

## 0. 执行与裁定摘要

问题起点：`delivery1920` 在 12 探针 validation 上 corr 0.7665 / rel_l2 0.6447，双双不满足门禁（corr≥0.90、rel_l2≤0.50，`scripts/slm/continuous_shaping_run_20261128.py:1183-1184`），Step C 闭环首路径点即 `waypoint_blocked`。根因是模型缺少低频结构自由度：按族看 CV 比 spread≈0.5（zernike/smooth/bandlimited 系统性错判），单纯调 radiometry 的 `gain`/`background`/`bias_counts` 无法同时拉平三族。

处置：radiometry 形式保持 `gain`/`background`/`bias_counts` 不变，新增仅作用低频、与高频探针解耦的对比度结构项

```
phase' = phase + (g - 1) * (lowpass_sigma(phase) - mean(lowpass_sigma(phase)))
```

σ=12 panel px，warm-start 自 `delivery1920`，输出新目录 `delivery1920_lowfreq`。

```bash
$env:AO_SKIP_CUBLAS_PRELOAD=$null
.venv/Scripts/python.exe -m ao_shaping.tools.slm.transfer.fit `
  --dataset data\debug\grid1920_recalibration_20261203\calib1920 `
  --checkpoint data\debug\grid1920_recalibration_20261203\delivery1920 `
  --out data\debug\grid1920_recalibration_20261203\delivery1920_lowfreq `
  --iterations 100 --span 160 `
  --learn-lowfreq --lowfreq-sigma 12 --lowfreq-init 0.50
```

重拟合 exit 0；auto-adaptation 选中 **full** stage（`adaptation.json` `selected_stage="full"`、`escalated=true`）。

## 1. 验收裁定（三栏）

| 项 | 裁定 | 量化证据 | 能否改进 |
|---|---|---|---|
| **validation 门禁（选中 stage）** | **通过**：两项指标同时越线，解除 `delivery1920` 门禁阻塞 | `adaptation.json` full stage corr **0.9384** ≥ 0.90、rel_l2 **0.3283** ≤ 0.50（旧 `delivery1920` 选中 alignment：0.7665 / 0.6447，双失败）；alignment stage 亦过（0.9163 / 0.3837）。`_initial` 两行 0.6454 / 0.7431 是 warm-start 初值、非 finetune 结果，不入判 | 无需改进；门禁已通过且留有余量（corr +0.038、rel_l2 −0.172） |
| **12 探针 CV 比一致性** | **通过**：族间系统偏差被拉平，ratio 全部集中在 1 附近 | 全 12 探针 `cv_prediction / cv_measured` ∈ [0.818, 1.116]；族均值 zernike **0.9515** / smooth **0.8840** / bandlimited **0.9840**，族间 spread≈0.10（旧 ≈0.5）。smooth 族偏保守（均值 0.884）是唯一残余趋势，但未形成门禁级缺陷 | 可改进：smooth 族系统性 ≈0.88 偏低，若后续要压缩到 ±0.05 需引入族相关结构项；当前口径下无必要 |
| **部署端一致性（旧坑闭合）** | **通过**：frozen 前向逐位复现 fitter 指标，不存在「fitter 过门禁、部署端不一致」 | 以 `FrozenDefocusForward`（`load_frozen_parameters` + `predict(phase, exposure_ms=float(row["exposure_ms"]))`）对 12 探针重算，对比 `result.json`：max\|Δcorr\|=**4.291e-08**、max\|Δrel_l2\|=**8.304e-08**；per-family cv 比（frozen 口径）与 fitter 一致。frozen 内建与 fitter 同一 conv2d blaze kernel → radiometry（`pred*scale + background + bias_counts/exposure`）变换 | 无需改进；差异在浮点尾数级，部署端可直接采用 `frozen_parameters.json`（含 `lowfreq_gain`/`lowfreq_sigma_panel_px`） |
| **实验复测必要性** | **不需要**：部署端一致性已离线证实，避免无意义占用设备 | 门禁与一致性证据均来自 `result.json`/`adaptation.json` 与 frozen 交叉核验；不需要再跑一次 Step C 来「验证 fitter 指标是否真」。若后续要做闭环整形效果验证，属新实验目的，另立计划 | 无需改进；把设备留给以整形效果为目标的新实验 |

## 2. 12 探针逐条证据（`result.json`，权威）

`split` 按 manifest：train = 0/1/2/6/7/8，val = 3/4/5/9/10/11；族按探针编号 mod 3。

| 探针 | 族 | split | cv_pred | cv_meas | ratio | corr | rel_l2 |
|---|---|---|---|---|---|---|---|
| probe_000 | zernike | train | 4.3487 | 3.8974 | 1.116 | 0.9745 | 0.2977 |
| probe_001 | smooth | train | 4.0348 | 4.0979 | 0.985 | 0.9632 | 0.2686 |
| probe_002 | bandlimited | train | 2.3410 | 2.3029 | 1.017 | 0.9540 | 0.2772 |
| probe_003 | zernike | val | 4.1954 | 4.3534 | 0.964 | 0.9762 | 0.2142 |
| probe_004 | smooth | val | 3.7613 | 4.3208 | 0.871 | 0.9316 | 0.3598 |
| probe_005 | bandlimited | val | 2.7474 | 2.7197 | 1.010 | 0.9317 | 0.3433 |
| probe_006 | zernike | train | 4.2959 | 4.7980 | 0.895 | 0.9816 | 0.1981 |
| probe_007 | smooth | train | 3.9758 | 4.8613 | 0.818 | 0.9799 | 0.2328 |
| probe_008 | bandlimited | train | 2.7368 | 2.8466 | 0.961 | 0.9586 | 0.2765 |
| probe_009 | zernike | val | 3.7819 | 4.5504 | 0.831 | 0.9017 | 0.4237 |
| probe_010 | smooth | val | 3.3052 | 3.8290 | 0.863 | 0.9681 | 0.2594 |
| probe_011 | bandlimited | val | 2.5723 | 2.7139 | 0.948 | 0.9211 | 0.3693 |

逐探针 corr 最小 0.9017（probe_009）、rel_l2 最大 0.4237（同一探针），均仍在门禁内；training 与 validation 混合分布均匀，不是靠过拟合 train 抬指标。

## 3. learned 参数（`frozen_parameters.json`）

| 参数 | 值 | 说明 |
|---|---|---|
| `lowfreq_gain` | 0.497488 | 新自由度；g<1 表示低频对比度被压低（与初值 0.50 基本一致，说明拟合沿既有方向收敛而非漂移） |
| `lowfreq_sigma_panel_px` | 12.0 | 低频低通尺度（CLI `--lowfreq-sigma 12`） |
| `gain` | 547.793762 | radiometry，形式不变 |
| `bias_counts` | 0.525621 | radiometry，形式不变 |
| `defocus_diopter` | 0.010270 | 离焦量 |
| `fft_size` | 2048 | 从 JSON 读取（非 kwarg 默认） |

旧 payload 缺省时 `from_dict` 回落 `lowfreq_gain=1.0`、`lowfreq_sigma_panel_px=12.0`，保持对 `delivery1920` 及历史检查点的向后兼容（g=1 走 identity 快速路径，历史数值逐位不变）。

## 4. 实现与验证留痕

- 结构自由度新增于 `defocus_forward_core.py::lowfreq_phase_contrast`（共享）、`physical_forward_fit.py`（fitter 注入点 + `lowfreq_raw=2*sigmoid`、lr 0.02）、`differentiable_defocus_uniformity.py::FrozenDefocusForward`（部署端注入点）、`fit.py` + `parallel_fit.py`（线程化三参数与检查点写出）；默认关闭，不改历史数值。
- 新测试 `tests/ao_shaping/tools/slm/transfer/test_lowfreq_phase_dof.py`（7 用例）。验证：`pytest test_lowfreq_phase_dof.py test_defocus_forward_core.py test_fit_checkpoint_write.py --import-mode=importlib` → **12 passed, exit 0**。
- 仅 5 个源文件 + 1 个新测试被本次修改；工作树其它未提交改动（多会话）未触碰。

## 5. 结论

低频结构自由度以最小侵入方式闭合了「族间 CV 比错判」这一门禁根因：`delivery1920_lowfreq` 在 fitter validation 与部署端 frozen 前向两侧同时通过 corr/rel_l2 门禁，12 探针 CV 比统一，且部署端与 fitter 逐位一致。据此**解除 `delivery1920` 门禁阻塞**；不重复实验。后续闭环整形效果验证属新实验目的，另立计划。
