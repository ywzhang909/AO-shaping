# 旋转后光瞳中心刀口复测 v4：缺口补采、完整序列合并与冻结判定报告（2026-12-19）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/pupil_knife_v4_resume_gap_20261219.py`](../../../scripts/slm/pupil_knife_v4_resume_gap_20261219.py)
> **数据/关联脚本**: [`scripts/slm/pupil_knife_v4_resume_gap_postprocess_20261219.py`](../../../scripts/slm/pupil_knife_v4_resume_gap_postprocess_20261219.py)
> **数据/关联脚本**: [`scripts/slm/pupil_knife_v4_merge_analysis_20261219.py`](../../../scripts/slm/pupil_knife_v4_merge_analysis_20261219.py)
> **数据/关联脚本**: [`scripts/slm/pupil_knife_v4_capture_optimized_20261219.py`](../../../scripts/slm/pupil_knife_v4_capture_optimized_20261219.py)
> **数据/关联脚本**: [`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`](../../../scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py)
> **运行环境**: 硬件；2026-12-19 v4 缺口补采（优化采集，仅采缺失段）占用 SLM #1 与 Daheng CCD 与激光，finally 干净释放；记录、后处理重建、合并判定与诊断离线完成
> **说明**: v4 光瞳中心刀口复测缺口补采与完整序列合并判定：用已过机上等价性验证的优化采集补采 X 192–242（51 点）与 Y 0–242（243 点），0.025 ms、64 帧、仅均值帧；设备 16:36:08 干净释放，采集前六步光路探测 probe_status=ok；收尾 TypeError 为后处理字典取值缺陷（已修复并离线从保存帧重建 profiles，manifest.finished=null，帧完整无删）；旧段 X 0..191 与新段按各自会话参考帧/一级峰位/零级泄漏/归一尺度合并（不跨会话混用、不跨会话重采窗口、V1 保守组合）；完整 243+243 序列冻结判定 G1′=False、G2–G5=True、G6′=False，design_pass=False、criteria_judged=False、verdict=DESIGN_GATE_FAILED_V4、V1–V8 未判；冻结门控/阈值与 200 s 硬下限未改，诊断复算失败结论稳健；manifest.experiment.p1_probe 记录 P1_probe_v7 路径（12-18 通过），采集前紧邻实际预检为 P1_probe_v8（12-19 15:44–15:48 通过），两者均以 0.025 ms 通过、曝光决策一致，原始 manifest 未改写。
<!-- provenance:end -->

**日期**：2026-12-19
**性质**：v4低曝光重做（0.025 ms）续采；用已通过机上等价性验证的优化采集补采缺口段，与旧段按各自会话口径合并后在完整243+243序列上按冻结判据判定
**最终状态**：`DESIGN_GATE_FAILED_V4`（G1′与G6′未通过；V1–V8未判）

## 1. 摘要

2026-12-18晚的v4低曝光重做在X轴第192点写入相位时因SLM驱动USB写错误（`-10032`）中止，落盘X轴0..191共192点，Y轴为0点。本轮按冻结协议，用已通过机上等价性验证的优化采集循环`capture_axis_sweep_v4_optimized`只补采缺失段：X轴192..242（51点）与Y轴0..242（243点），每点64帧、曝光`0.025 ms`。

补采占用SLM #1、Daheng CCD与激光，经`DeviceLock`、`--wait-until-idle 900`与持锁空等`--post-acquire-delay-s 210`执行；X轴用时433.6 s，Y轴用时2190.6 s。采集帧全部完整落盘，设备于2026-12-19T16:36:08+0800干净释放。采集脚本在收尾构造剖面时因后处理字典取值缺陷抛出`TypeError`，`manifest.finished=null`；该缺陷为纯后处理问题，不影响任何采集帧。离线后处理从已保存的均值帧重建了新会话剖面、零级泄漏与归一尺度。

合并严格按两会话各自口径进行：旧段X轴0..191使用旧会话的参考帧、一级峰位、零级泄漏与归一尺度；新段X轴192..242与Y轴0..242使用新会话自身口径；两段各自已扣零级泄漏的归一剖面直接拼接，不跨会话重标定、不跨会话重采窗口、不使用方差帧。

在完整243+243序列上调用冻结`evaluate_v4`原实现，结果：`G1′=False、G2=True、G3=True、G4=True、G5=True、G6′=False`，`design_pass=False`、`criteria_judged=False`、`verdict=DESIGN_GATE_FAILED_V4`、`passed=False`；V1–V8未判。冻结门控与阈值未改动，200 s背靠背硬下限未降低，门控只在完整序列上判定，未删帧、未翻案。

## 2. 设备占用与释放

| 阶段 | 时间/记录 |
|---|---|
| 本次会话光路六步探测 | `data/debug/optical_path_probe/pupil_knife_v4_resume_20261219/20261219_072950Z/optical_path_record.json`；`probe_status=ok`，占用07:29:50Z至07:32:52Z，`closed_normally=true` |
| 缺口采集台架锁取得 | 2026-12-19T15:48:46+0800，`bench.lock` |
| 设备打开 | 2026-12-19 15:52:17打开Daheng CCD（2592×1944）与SLM #1 |
| 持锁空等 | 锁取得后持锁空等210 s（`--post-acquire-delay-s 210`），不缩短200 s硬下限 |
| 采集 | 15:52:23开始；X轴51点用时433.6 s，15:59:37完成；Y轴243点用时2190.6 s，16:36:07完成 |
| 设备释放 | `device_release.json`：16:36:08+0800完成，`slm_opened=true`、`slm_closed=true`、`camera_opened=true`、`camera_closed=true`、`lock_acquired=true`、`lock_released=true` |

使用的设备：Santec SLM-200（#1，波长1064 nm，内存模式）与Daheng MER2-507-23GM NIR（相机id 0），未使用WFS与DM。本轮补采与后续离线分析均未持有或占用设备；离线分析在设备释放后进行。

## 3. 冻结口径、采集参数与缺口补采

### 3.1 冻结口径

本实验不修改任何冻结判据或阈值：

- `G1′–G6′`与`V1–V8`的阈值、`§3.1`中止条件、预注册原文均未改动，权威实现为[`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`](../../../scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py)。
- 冻结常数：`V4_HALVES=[32,96,160]`、`FRAMES_PER_POINT=64`、`N_PER_AXIS=243`、`SWEEP_STEP=8.0`、`EXPOSURE_MS_frozen=0.031`、`FLAT_PEAK_RANGE=[2050.0,3450.0]`、`MIN_SHIFT_CAM=150.0`。
- 冻结阈值：`NEAR_COVER_W=2.0`、`FAR_COVER_W=3.0`、`PLATEAU_RMS_FRAC=0.05`、`COVER_PTP_FRAC=0.10`、`G6_SE_CX=5.0`、`G6_X50=5.0`、`G6_W_REL=0.05`、`SAMPLES_PER_W_MIN=25.0`。
- 沿用经用户裁定并已通过P1探针批准的`0.025 ms`实验曝光；曝光未在采集过程中重设或retake。

### 3.2 优化采集的机上等价性依据

缺口采集使用[`scripts/slm/pupil_knife_v4_resume_gap_20261219.py`](../../../scripts/slm/pupil_knife_v4_resume_gap_20261219.py)调用`capture_axis_sweep_v4_optimized`。该实现此前在`data/debug/pupil_knife_v4_equivcheck_20261219T060856Z/`完成机上等价性验证（PASS）：8点×64帧真实帧精确回放与冻结实现逐位等价（均值帧、方差帧、统计与三档剖面全等），相位传输由512次降为8次，无`-10002`，设备干净释放，实测约7.82 s/点。详见[`../../../../../../../../beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md`](../../beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md)。该验证不修改任何冻结门控常量与阈值。

### 3.3 缺口段范围与采集参数

冻结全序列每轴243点、步长8：

- X轴全局坐标`[288.0, 2224.0, 8.0]`，本轮只采全局索引192..242，共51点（坐标1824.0..2224.0）。
- Y轴全局坐标`[-49.5, 1886.5, 8.0]`，本轮采全局索引0..242，共243点。
- 三档半宽窗`{32,96,160}`，每点64帧，曝光`0.025 ms`（`exposure_us=25.0`），只使用均值帧，不使用方差帧。

新会话平场检查：峰值`2966`（位于`[2050,3450]`内）、饱和像素`0`、`flat_total=2570212`、`flat_bg=15`。两轴一级峰参考位与折叠位移：

| 轴 | 一级峰参考位（相机px） | 折叠位移（相机px） | 判定 |
|---|---|---|---|
| X | `(1507.601, 1163.930)` | `238.8515` | ≥150，通过 |
| Y | `(1261.817, 1389.812)` | `236.9206` | ≥150，通过 |

缺口运行自身不调用`evaluate_v4`、不判任何门控（`criteria_judged=false`）；门控只在本报告第5节的完整243+243合并序列上统一判定。

### 3.4 P1 预检路径说明

新会话`manifest.json`的`experiment.p1_probe`记录`data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json`（sha256 `1d70467dfe97…bfd47b74`，12-18 18:53:25–18:57:15，`flat_peak=2894`、`scan_x_first_peak=1960`、`pass=true`、推荐`0.025 ms`）；而采集前紧邻实际运行的预检是`data/debug/pupil_knife_v4_replan_20261218/P1_probe_v8/probe_exposure_plan.json`（sha256 `f5dd5f069148…eae45c`，12-19 15:44:15–15:48:18，`flat_peak=2967`、饱和`0`、`scan_x_first_peak=1782`、`pass=true`、推荐`0.025 ms`）。两者均以`0.025 ms`通过，曝光决策一致；此处如实注明路径不一致，原始`manifest.json`保持原样未改写。

## 4. 采集完成、后处理故障与修复

### 4.1 采集结果

新会话原始目录为`data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z/`。X轴基础均值帧`sweep_x_0192..0242`（51个）与Y轴基础均值帧`sweep_y_0000..0242`（243个）全部落盘，references与manifest齐全。优化采集按局部索引命名，采集后已把X轴局部索引`i`重映射为全局`i+192`；X轴帧重映射255个文件，重映射后帧名与`stats.index`和冻结全序列一致。帧目录保留原始文件未删除（含h窗硬链接副本与var帧），分析只读取基础均值帧。

新会话饱和统计：`saturated_px_total`为X轴`0`、Y轴`0`；存储均值帧最大uint16值X轴`44757`、Y轴`34445`（标度16，未饱和）。

### 4.2 后处理故障与修复

Y轴采集完成后，采集脚本在收尾构造`pupil_knife_v4_profiles.json`时把归一化零级泄漏字典当作标量传入`subtract_zero_leak`，抛出`TypeError: float() argument must be a string or a real number, not 'dict'`。因此：

- `manifest.finished=null`、`manifest.error`记录上述`TypeError`；
- 该错误发生于所有采集帧落盘、设备已通过`finally`干净释放之后，属纯后处理缺陷，不影响任何采集帧内容；
- 已将采集脚本修复为取`leak_norm['axes'][axis][half]['leak_norm']`；本轮未重采、未改动采集帧。

离线后处理脚本[`scripts/slm/pupil_knife_v4_resume_gap_postprocess_20261219.py`](../../../scripts/slm/pupil_knife_v4_resume_gap_postprocess_20261219.py)从已保存均值帧重建新会话剖面、零级泄漏、`mean_total`与统计，写出`pupil_knife_v4_profiles.json`（sha256 `35427a965a52653e4221ecabe02b500d227d48a6c4ad4b553323aca744d0d8eb`）及`postprocess_record.json`。重建结果：`profiles_scope=gap_only`、`capture_impl=capture_axis_sweep_v4_optimized`、`profiles_origin=offline_reconstruction_from_saved_mean_frames`；新会话归一尺度`mean_total={"x": 76140018.91, "y": 76048211.35}`。

## 5. 两会话合并口径与冻结判定

### 5.1 合并口径

合并分析脚本为[`scripts/slm/pupil_knife_v4_merge_analysis_20261219.py`](../../../scripts/slm/pupil_knife_v4_merge_analysis_20261219.py)，输入与合并结果如下：

- 旧段：`data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z/`，X轴0..191（192点），Y轴0点；manifest sha256 `26fdd905d02421b3bd0719c8a91987149eb86f7d5c73842d377bc73cab337d6e`。旧会话一级峰参考位X `(1512.022, 1168.753)`、Y `(1266.176, 1394.685)`，平场峰值`2996`，折叠位移X `239.2210`、Y `235.7842`，`mean_total_x=75983275.14`。旧段均值帧已压缩留存（192个`sweep_x_*`基础帧与1个`var_x_0000`），本轮核实无须再压缩。
- 新段：`data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z/`，X轴192..242（51点），Y轴0..242（243点）；manifest sha256 `5b7ec9d06ff2a91a0f18fa31ff6acc728c03582a098157e6789aae900cb8c6cf`。
- 合并：X轴=旧0..191+新192..242；Y轴=新0..242；每档半宽窗剖面由两段各自已扣零级泄漏的`E_norm`直接拼接，不跨会话重标定、不跨会话重采窗口、不使用方差帧。
- V1参考信息按保守组合：X轴位移取两会话较小值`238.8515`、平场零级峰取较大值`2996`；Y轴仅新会话（位移`236.9206`、零级峰`2966`）；两轴位移均满足`≥150 px`冻结下限。
- 输出：`merged_full_sequence_profiles.json`（完整243+243剖面）与`merged_full_sequence_analysis.json`（冻结判定结果与窗口/拟合诊断），生成于2026-12-19T16:45:17+0800。

### 5.2 合并边界X 191→192诊断

| 半宽窗h | 旧末点idx191 | 新首点idx192 | 首点比（新/旧） | 均值比（新段51点/旧段末50点） |
|---|---|---|---|---|
| 32 | -20464.37 | -3856.32 | 0.1884 | 0.1718 |
| 96 | -209790.85 | -58599.61 | 0.2793 | 0.2695 |
| 160 | -527627.07 | -196152.06 | 0.3718 | 0.3646 |

两会话X轴总能量均值比为1.0021（新/旧），总光量尺度一致；拼接处水平差异主要来自两会话各自零级泄漏扣除尺度不同（旧`leak_norm_x={32:21224.41, 96:216333.48, 160:544980.66}`，新`leak_norm_x={32:4295.48, 96:63306.54, 160:209797.33}`），而非采集帧错位。按冻结协议不得跨会话混用参考信息或重标定，故该拼接按两会话各自口径原样进入完整序列判定。

### 5.3 冻结判定结果

在完整243+243序列上调用冻结`evaluate_v4`，`criteria_source=frozen_evaluate_v4_unchanged`、`criteria_version=pupil-centre-knife-recheck-v4-prereg-20261217`，判定结果：

| 门控 | 结果 |
|---|---|
| G1′（模型化平台残差） | **False** |
| G2（每W采样数） | True |
| G3（多半宽） | True |
| G4（零级泄漏已扣） | True |
| G5（同窗同曝光同帧数） | True |
| G6′（中心可辨识） | **False** |
| `design_pass` | **False** |
| `criteria_judged` | False |
| `verdict` | **`DESIGN_GATE_FAILED_V4`** |
| `passed` | False |

按冻结实现，设计门未通过时不调用`evaluate_v2`，因此V1–V8**未判**，不存在对V1–V8的任何通过或失败结论。

## 6. 窗口与拟合诊断

以下诊断只用于解释失败原因，不改写冻结判定。

### 6.1 各窗几何覆盖、平台残差与中心辨识

| 轴/h | `W_raw` | `samples_per_W` | 近侧余量/远侧余量(px) | 几何覆盖 | `plateau_rms_frac` | `cover_ptp_frac` | `W_model` | `W_rel` | `se_cx` | `platform_res_ok` | `g6_ok` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| X/32 | 503.9 | 63.0 | 794.0 / 1042.0 | False/False | 0.0769 | 0.4700 | 372.4 | -0.261 | 5.381 | False | False |
| X/96 | 521.8 | 65.2 | 794.0 / 1042.0 | False/False | 0.0757 | 0.5488 | 319.4 | -0.388 | 5.381 | False | False |
| X/160 | 533.3 | 66.7 | 794.0 / 1042.0 | False/False | 0.1451 | 0.6550 | 282.3 | -0.471 | 5.381 | False | False |
| Y/32 | 219.3 | 27.4 | 653.8 / 1182.1 | True/True | 0.0253 | 0.6992 | 349.0 | 0.591 | 4.468 | False | False |
| Y/96 | 228.8 | 28.6 | 653.8 / 1182.1 | True/True | 0.0225 | 0.6513 | 352.5 | 0.541 | 4.468 | False | False |
| Y/160 | 230.6 | 28.8 | 653.8 / 1182.1 | True/True | 0.0272 | 0.6175 | 356.0 | 0.544 | 4.468 | False | False |

要点：X轴三窗几何覆盖（近侧2W、远侧3W）均不满足，且平台残差与覆盖段起伏全部超限，`se_ok`与`w_ok`均为False；Y轴几何覆盖满足，但平台残差判据与G6′的`w_ok`仍全部为False，三窗`x50_ok`为True/False/False（h32未受检、h96与h160检查失败）。六窗`g6_ok`全部为False，对应冻结结果`G1′=False、G6′=False`。

### 6.2 联合拟合诊断

| 模型 | `R` | `s` | `cx_x` | `cx_y` | `corr_Rs` | `se_R` | `se_s` | `se_cx_x`/`se_cy` | `rms_frac` |
|---|---|---|---|---|---|---|---|---|---|
| base（无平台增益，G6′用） | 377.19 | 250.00 | 905.45 | 737.90 | -0.9889 | 132.68 | 71.17 | 5.381 / 4.468 | 0.0730 |
| gain2（G1′平台残差用） | 50.02 | 237.76 | 1132.00 | 654.37 | -0.999982 | 18497.9 | 978.79 | 10.913 / 11.709 | 0.0590 |

两种模型均呈强参数简并：base的`corr_Rs=-0.989`、`se_R=132.68`；gain2的`corr_Rs≈-1`、`se_R≈1.85e4`。`R`与`s`高度相关使中心/宽度模型估计不稳定（`W_rel`在X轴约`-0.26`至`-0.47`、Y轴约`+0.54`至`+0.59`），与G1′平台残差超限共同导致设计门失败。

### 6.3 修正零级泄漏口径的稳健性复算（仅诊断）

为确认失败结论不是零级泄漏计算口径造成的伪影，另用修正后的零级泄漏估计离线复算一次（**仅诊断，不替换冻结口径、不改判据**）：

- 修正零级泄漏：旧X `{32:289.37, 96:2949.47, 160:7430.22}`；新X `{32:63.95, 96:942.52, 160:3123.50}`；新Y `{32:176.78, 96:917.41, 160:2535.89}`。
- 复算结果仍为：`G1′=False`、`G6′=False`、`design_pass=False`、`verdict=DESIGN_GATE_FAILED_V4`；base拟合`R=50.17`、`s=188.25`、`se_R=6017.9`、`corr_Rs=-0.999988`、`rms_frac=0.0264`，参数简并仍存。

因此失败结论对零级泄漏口径稳健，不构成翻案依据。

### 6.4 失败归因定稿（仅诊断，不改写冻结判定）

本节把§5.2的边界台阶与§6.1–§6.3的拟合诊断合成为失败归因。先重述冻结口径：完整序列上`G1′=False`、`G6′=False`、`design_pass=False`、`criteria_judged=False`、`verdict=DESIGN_GATE_FAILED_V4`，V1–V8按冻结实现未判。以下量化证据全部为诊断，不构成翻案。

**证据一：旧段X轴早期点自身异常，主导宽度虚高。**

| 剖面 | h=32 | h=96 | h=160 |
|---|---|---|---|
| 旧X未扣泄漏0..191 | 502.55 | 520.78 | 532.66 |
| 旧X未扣泄漏40..191 | 220.00 | 230.39 | 234.15 |
| 新Y未扣泄漏0..242 | 219.35 | 228.81 | 230.64 |
| 合并X已扣泄漏全序列 | 503.93 | 521.84 | 533.26 |

表中数值为`W_25_75`（px）。旧X的h96一级窗未扣泄漏能量在`i=0/8/16/24/32`依次为`525383.2/502664.1/473050.8/506329.5/454291.3`，到`i=36/39/40/48/64`降为`345374.1/320755.1/320141.0/323082.2/338995.6`；前40点比其后稳定段高约1.6倍且起伏不规则。剔除索引0..39后，旧X宽度与新Y接近，说明X轴宽度超限主要由早期段异常造成，而非两会话拼接本身。

**证据二：跨会话零级泄漏扣除尺度不同，放大边界台阶。** 旧→新X轴`leak_norm`为h32 `21224.4→4295.5`、h96 `216333.5→63306.5`、h160 `544980.7→209797.3`。X轴`191→192`已扣泄漏台阶为h32 `-20464.4`、h96 `-209790.8`、h160 `-527627.1`；对应未扣泄漏台阶为h32 `-320.9`、h96 `-1835.7`、h160 `-3708.3`。两者方向一致且量级随半宽增大，说明台阶主要来自两会话各自的零级泄漏归一尺度，原始帧并无整段错位；按冻结协议不跨会话重标定，该台阶原样进入判定。

**证据三：联合拟合强简并，中心与宽度不可辨识。** 冻结base联合拟合`R=377.19`、`s=250.0`（上界）、`corr_Rs=-0.989`、`se_R=132.68`、`rms_frac=0.073`；gain2联合拟合`R=50.02`、`s=237.76`、`corr_Rs≈-1`、`se_R=18497.9`、`rms_frac=0.059`。未扣泄漏的raw联合拟合同样退化（`R=60.70`、`s=226.27`、`corr_Rs=-1.0`、`rms_frac=0.0442`），说明简并不是扣泄漏操作的产物。

**证据四：单轴与单会话诊断拟合可恢复合理参数，但依赖诊断性分段。** 以h96剖面分别复算：新Y未扣泄漏单轴`R=233.09`、`s=114.97`、`c=726.12`、`rms_frac=0.0070`；旧X已扣泄漏40..191单轴`R=236.00`、`s≈0`、`c=1026.50`、`rms_frac=0.0281`；旧X未扣泄漏72..191单轴`R=169.06`、`s=250.0`（上界）、`c=864.00`、`rms_frac=0.0112`；合并X已扣泄漏全序列单轴`R=700.0`（上界）、`s=83.98`、`c=860.67`、`rms_frac=0.0656`；旧X已扣泄漏0..191单轴`R=575.04`、`s≈0`、`c=856.19`、`rms_frac=0.0532`；旧X未扣泄漏40..191与新Y未扣泄漏联合`R=239.62`、`s=89.50`、`c_x=1028.67`、`c_y=725.17`、`rms_frac=0.0205`。剔除早期段后中心与宽度可恢复，但该剔除未获冻结协议授权，仅作归因。

**证据五：V1–V8诊断复算也未通过。** 将合并剖面的base联合拟合注入冻结`evaluate_v2`做一次诊断复算（冻结实现在设计门失败时本就不调用V1–V8）：V1 False（X轴`snr=3.91`低于20，`E_max=2252.4`、噪声底`576.2`）、V2 False（`rms_frac=0.073`，大于`0.05`）、V3 False（X轴单调反转`0.2096`、末端水平`0.6379`）、V4 True、V5 False（`corr_Rs=-0.989`，绝对值大于`0.95`）、V6 False（X轴中心与半降点差`20.78px`，大于`15px`）、V7 False（距冻结中心先验`146.77px`，大于`80px`）、V8 False（`W_rel=0.5675`，大于`0.10`），`verdict=UNCONVERGED_V2`。该项仅作稳健性佐证，不是冻结判定。

**定稿结论**：失败不是单一跨会话拼接伪影：旧段X早期0..39的异常能量抬高了X轴实测宽度，跨会话零级泄漏扣除尺度差异在X轴`191→192`处形成台阶并放大这一偏离，两者叠加使平台残差与中心可辨识性同时超限；联合拟合的`R`–`s`简并使G6′无法恢复可信中心。诊断性剔除早期段后参数可恢复，但不构成对`DESIGN_GATE_FAILED_V4`的翻案，按冻结协议以该结果结案。

## 7. 结论

1. 缺口补采按冻结协议完成：X轴192..242共51点、Y轴0..242共243点，每点64帧、0.025 ms，只使用均值帧；优化采集循环与冻结实现逐位等价性已在此前机上验证通过。
2. 设备占用与释放在同一采集窗口内闭环：台架锁2026-12-19T15:48:46+0800取得，2026-12-19T16:36:08+0800释放，`slm_closed`、`camera_closed`、`lock_released`均为true。
3. 采集收尾`TypeError`为纯后处理缺陷，已修复并离线从保存均值帧重建新会话剖面；全部采集帧完整，无删帧、无重采。
4. 旧段与新段严格按各自会话参考帧、一级峰位、零级泄漏与归一尺度合并为完整243+243序列，未跨会话混用、未跨会话重采窗口、未改冻结门控与阈值、未降低200 s硬下限。
5. 完整序列冻结判定为`DESIGN_GATE_FAILED_V4`（`G1′=False`、`G6′=False`，`G2–G5=True`；`design_pass=False`、`criteria_judged=False`、`passed=False`；V1–V8未判）；§6.4的归因定稿表明失败由旧段X早期异常主导并被跨会话零级泄漏台阶放大，诊断复算不构成翻案，按冻结协议以本结论结案。

## 8. 证据与复现

- 缺口采集脚本：[`scripts/slm/pupil_knife_v4_resume_gap_20261219.py`](../../../scripts/slm/pupil_knife_v4_resume_gap_20261219.py)
- 离线后处理脚本：[`scripts/slm/pupil_knife_v4_resume_gap_postprocess_20261219.py`](../../../scripts/slm/pupil_knife_v4_resume_gap_postprocess_20261219.py)
- 合并与冻结判定脚本：[`scripts/slm/pupil_knife_v4_merge_analysis_20261219.py`](../../../scripts/slm/pupil_knife_v4_merge_analysis_20261219.py)
- 冻结实现：[`scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py`](../../../scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py)
- 冻结预注册：[`../../../../../../../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md`](../../beam-shaping/logs/plans/pupil_centre_knife_recheck_prereg_v4_20261217.md)
- 优化采集等价性文档：[`../../../../../../../../beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md`](../../beam-shaping/logs/plans/pupil_knife_v4_capture_optimization_20261219.md)
- 上一阶段中止记录：[`report/shape_trials/pupil_knife_v4_replan_abort_20261218/README.md`](../pupil_knife_v4_replan_abort_20261218/README.md)
- 合并判定结果：`data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_analysis.json`
- 合并完整剖面：`data/debug/pupil_knife_v4_resume_gap_20261219/merged_full_sequence_profiles.json`
- §6.4诊断中间结果：`data/debug/pupil_knife_v4_resume_gap_20261219/attribution_diagnostic.json`与`data/debug/pupil_knife_v4_resume_gap_20261219/merged_diagnostic_v2_replay.json`；两者按数据目录约定不入库，可由上述合并剖面、合并判定结果与冻结`joint_fit`/`evaluate_v2`复算。
- 新会话采集数据与记录：`data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z/`（含`manifest.json`、`references/`、`device_release.json`、`postprocess_record.json`、`pupil_knife_v4_profiles.json`）
- 旧段数据：`data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z/`
- 本次光路探测记录：`data/debug/optical_path_probe/pupil_knife_v4_resume_20261219/20261219_072950Z/optical_path_record.json`
- 机上等价性验证：`data/debug/pupil_knife_v4_equivcheck_20261219T060856Z/`

复现命令（离线分析，不占设备）：

```bash
.venv\Scripts\python.exe scripts\slm\pupil_knife_v4_resume_gap_postprocess_20261219.py
.venv\Scripts\python.exe scripts\slm\pupil_knife_v4_merge_analysis_20261219.py
```
