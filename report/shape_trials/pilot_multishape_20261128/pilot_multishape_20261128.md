# pilot 多形状 run 图文复盘（4 形状 × 2 块 × 5 步，2026-11-28）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/make_pilot_multishape_figures_20261128.py`](../../../scripts/slm/make_pilot_multishape_figures_20261128.py)
> **复现命令**: `python scripts/slm/make_pilot_multishape_figures_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes --out report/shape_trials/pilot_multishape_20261128/figures`
> **数据/关联脚本**: [`scripts/slm/analyze_pilot_run_20261128.py`](../../../scripts/slm/analyze_pilot_run_20261128.py)
> **数据/关联脚本**: [`scripts/slm/pilot_multishape_acceptance_live_20261128.py`](../../../scripts/slm/pilot_multishape_acceptance_live_20261128.py)
> **数据/关联脚本**: [`scripts/slm/offline_diffopt_from_plane_20261128.py`](../../../scripts/slm/offline_diffopt_from_plane_20261128.py)
> **数据/关联脚本**: [`scripts/slm/make_pilot_multishape_gifs_20261128.py`](../../../scripts/slm/make_pilot_multishape_gifs_20261128.py)
> **运行环境**: 实测（SLM #1 + Daheng MER2-507-23GM NIR 12-bit，2026-11-28T10:19Z，曝光固定 0.2 ms，零饱和）；复盘与配图离线只读 run 目录，不占用设备
> **说明**: pilot 多形状 run 图文复盘（4 形状 × 2 块 × 5 步）：8 条接受记录全为 model_only、四形状 cv_gain 全负（−0.19%/−3.12%/−1.80%/−3.60%）⇒模型侧指标不能当验收判据，参考线（pearson≥0.85/ee_roi≥0.70/cv≤0.30）继续保持草案、不冻结；离线可微优化 --accept-every 1 自平面相位 46–99 步追平闭环参照 cv（4/4）。未改算法、权重与 cap。
<!-- provenance:end -->

> 一句话：冻结物理预测模型说「cv 0.10–0.15、pearson 0.92–0.96」，实测是「cv 0.58–1.24、pearson 0.56–0.75」；
> 8 条接受记录全部走 `model_only`，四形状 `cv_gain` 全为负 ⇒ **模型侧指标不能当验收判据，阈值继续冻结不了**。
> 离线可微优化（`--accept-every 1`）从平面相位 46–99 步即可追平闭环参照，是这条线上目前唯一有量级收益的路线。

## 1. 裁定

| 问题 | 裁定 | 依据 |
|---|---|---|
| 4 形状 pilot 的整形质量提升了吗 | **没有** | 实测 `cv_gain` 全部为负：−0.19 % / −3.12 % / −1.80 % / −3.60 % |
| 模型侧指标能否当接受判据 | **不能** | 模型 cv 比实测低一个数量级（0.10–0.15 vs 0.58–1.24），pearson 高 0.18–0.36 |
| 阈值（pearson ≥ 0.85 / ee_roi ≥ 0.70 / cv ≤ 0.30）能冻结吗 | **仍不能** | 12 条判据项全 false：8 条实测最高 `ee_roi` 0.328、最低 `cv` 0.576，离参考线还差一档 |
| 从平面相位起跑的可微优化能追平闭环参照吗 | **能，且 4/4 反超** | `--accept-every 1`、200 步：cv 0.083/0.078/0.063/0.081（参照 0.139/0.088/0.124/0.153），首次达标 99/75/66/46 步 |
| 相机与曝光这一层干净吗 | **干净** | 12-bit、0.2 ms、峰值 2311–2762 / 4095（56.4–67.4 % FS）、`clipped_px=0` 全 8 条 |

本轮判读只回答「阈值能否达到」，不是验收结论；参考线本身仍未冻结（见
`docs/dev/transfer_multishape_acceptance_prereg_20261128.md`）。

## 2. 量化证据

### 2.1 实测 seed → final（`pilot_report.json`，三帧中位 [min, max]）

| 形状 | 阶段 | target_pearson | ee_roi | cv | clipped_px |
|---|---|---:|---:|---:|---:|
| 方框 | seed | 0.565 [0.556, 0.566] | 0.316 [0.315, 0.317] | 1.236 [1.235, 1.267] | 0 |
| 方框 | final | 0.563 [0.561, 0.569] | 0.322 [0.317, 0.324] | 1.238 [1.218, 1.245] | 0 |
| 三角 | seed | 0.757 [0.751, 0.761] | 0.278 [0.278, 0.278] | 0.652 [0.645, 0.668] | 0 |
| 三角 | final | 0.746 [0.746, 0.753] | 0.281 [0.280, 0.282] | 0.673 [0.654, 0.676] | 0 |
| 圆 | seed | 0.652 [0.647, 0.661] | 0.328 [0.315, 0.332] | 0.996 [0.971, 1.009] | 0 |
| 圆 | final | 0.646 [0.642, 0.655] | 0.312 [0.306, 0.315] | 1.013 [0.986, 1.022] | 0 |
| 星 | seed | 0.760 [0.758, 0.768] | 0.263 [0.260, 0.266] | 0.576 [0.560, 0.583] | 0 |
| 星 | final | 0.749 [0.748, 0.749] | 0.265 [0.264, 0.265] | 0.597 [0.595, 0.602] | 0 |

`cv_gain`（seed − final）：方框 −0.0024（−0.19 %）、三角 −0.0203（−3.12 %）、圆 −0.0180（−1.80 %）、星 −0.0208（−3.60 %）；
四形状 `champion_best_cv` 全为 `null`（这次 run 没有产生 champion 文件），`pearson_ok` / `ee_ok` / `cv_ok` 全 `false`，
`no_clipping` 全 `true`。

**`final` 实测的是哪份相位（重要口径）**：`validate` 收尾拍 `final` 用的是 `best`，不是最后一轮候选。
这个 run 四形状的块2 五步全 `accepted=false`，`best` 停在块1 第 5 步；已逐形状核对，
`{shape}_best.npy` 与 `capture_*_final.npz::model_phase` 逐元素相同（maxdiff `0.000000`），
与块2 末步候选相差 1.39–1.50 rad。所以 §2.1 的 seed→final 对照，实质是
「GS 初相 → 块1 五步后的相位」：块2 的 20 次候选（4 形状 × 5 步）从未上过相机。
图 7 的 `final` 帧按此标注。

### 2.2 冻结物理预测模型 vs 实测（`offline_analysis.json::consistency`，final 帧）

| 形状 | cv 模型 / 实测 | target_pearson 模型 / 实测 | ee_roi 模型 / 实测 | 图像域相关 | 峰值偏移 / px |
|---|---:|---:|---:|---:|---|
| 方框 | 0.139 / 1.240 | 0.952 / 0.563 | 0.124 / 0.320 | 0.595 | (−26, +4) |
| 三角 | 0.098 / 0.674 | 0.943 / 0.748 | 0.103 / 0.281 | 0.822 | (+12, −12) |
| 圆 | 0.124 / 1.007 | 0.960 / 0.648 | 0.116 / 0.310 | 0.678 | (+18, −2) |
| 星 | 0.153 / 0.624 | 0.916 / 0.735 | 0.099 / 0.261 | 0.798 | (−10, −10) |

图像域相关 0.595–0.822 说明模型抓住了大致位置与尺度，但两项差异是结构性的：

- **cv 系统性乐观约一个数量级**（模型 0.10–0.15 vs 实测 0.58–1.24）⇒ 优化器追的 cv 在真实光路里不存在。
- **`ee_roi` 系统性低估**（模型 0.099–0.124 vs 实测 0.261–0.320）⇒ 实测能量本来就比模型集中，
  模型却把「更集中」判成更差，`weights.energy=2.0` 的梯度方向因此偏离真实目标。

两者叠加就是 8/8 条 `"acceptance": "model_only"` 却零实测收益的直接原因。

### 2.3 逐迭代模型侧指标（10 步，块1 1–5 / 块2 6–10）

| 形状 | cv 首→末 | 块内最好 | target_pearson 首→末 | ee_roi 首→末 |
|---|---:|---:|---:|---:|
| 方框 | 0.176 → 0.145 | 0.139（块1 第5步） | 0.949 → 0.951 | 0.122 → 0.124 |
| 三角 | 0.152 → 0.129 | 0.088（块1 第3步） | 0.936 → 0.938 | 0.102 → 0.104 |
| 圆 | 0.184 → 0.126 | 0.124（块1 第5步） | 0.953 → 0.959 | 0.115 → 0.116 |
| 星 | 0.197 → 0.171 | 0.153（块1 第5步） | 0.916 → 0.910 | 0.097 → 0.099 |

块边界不是相位重置，而是**接受基线（`anchor`）重置**：块2 第1步与 seed 相位的最大差已到 1.173 rad
（相位延续），但 `phase_rms` 从 0.1395 重新累积，`increment_rms_before_projection` 0.297 被 `phase_rms_cap=0.2`
截到 0.200，且该步 `candidate_model_loss_change=+0.0209`（变差）仍照常写盘、`accepted=false`。
这正是图 2 中两段不连续、图 3 中 cv 在第 6 点回弹的来源。

逐轮动画见**图 6**：每个形状一个 GIF，一帧一轮（首帧 seed），相位与模型预测窗口同步推进。

**块2 的候选一个都没被接受**：`summary.json` 里四形状的块2 五步全部 `accepted=false`，
所以优化器保留的 `best` 就是块1 第 5 步的相位（模型 cv 最好点未必在末步，三角是块1 第3步 0.088）。
实测 `final` 拍的正是这份 `best`，见 §2.1 口径说明。

### 2.4 可微优化三个变体（200 步，模型侧；离线，无设备）

| 变体 | 方框 | 三角 | 圆 | 星 |
|---|---:|---:|---:|---:|
| 不加 accept：起跑 cv → 200 步 cv | 3.660 → 3.699 | 1.973 → 1.987 | 3.322 → 3.354 | 1.764 → 1.775 |
| 同上，末步 `phase_rms` / cap | 0.190 / 0.2 | 0.232 / 0.2 | 0.212 / 0.2 | 0.237 / 0.2 |
| `--accept-every 1`：首次追平参照（步） | 99 | 75 | 66 | 46 |
| 同上，200 步 cv / pearson | 0.083 / 0.955 | 0.078 / 0.931 | 0.063 / 0.969 | 0.081 / 0.907 |
| `--start gs --accept-every 1`：首次追平（步） | 7 | 20 | 11 | 8 |
| 同上，200 步 cv | 0.105 | 0.086 | 0.104 | 0.080 |
| `--accept-every 10`：首次追平（步） | 198 | 未达标 | 未达标 | 122 |
| 闭环参照 cv（模型侧 final） | 0.139 | 0.088 | 0.124 | 0.153 |

两点必须一起读：

1. **`_project_increment` 的 cap 只约束「自上次 `accept()` 起」的增量**。不 accept，200 步相位就卡在
   0.19–0.24 rad（= cap）原地打转，cv 反而略升 —— 这是 cap 语义，不是优化失败。
2. `ee_roi` 在所有变体里都停在 0.098–0.126，与 2.2 的模型低估同源；所以「追平 cv 参照」**不等于**实测能达标，
   它是下一轮实验的候选路线，不能当性能结论。

## 3. 图

![图 1 实测 CCD 窗口图：目标掩膜 / seed / final，逐形状一行](figures/fig01_ccd_actual.png)

**图 1**：12-bit、0.2 ms、3 帧平均，窗口 220 px（x 1007.51–1447.51 / y 883.38–1323.38，step 2 px）。
蓝框是目标 box（`target > 0.5` + `binary_erosion(iterations=2)` 的核心掩膜边界）。
显示用 log1p(去背景)：不这样处理，0 级亮斑会把整形区域压成纯黑。四形状 seed→final 目视差异极小，
与 2.1 的负 `cv_gain` 一致。

![图 2 逐迭代模型预测帧条带](figures/fig02_iteration_evolution.png)

**图 2**：把 `iterations.pkl` 里 40 份相位（4 形状 × 2 块 × 5 步）喂回冻结物理预测模型重放。
**这是模型预测，不是实测** —— 这次 run 只在 seed/final 各采 3 帧，中间迭代没有实拍，所以「逐迭代演化」
只能由模型给出，任何中间步的实测结论都要等下一轮加采。
横轴标「块 b-步 k」：块2 起模型 cv 回弹（2.3），图上能看出块边界处的跳变。

![图 3 整形质量逐迭代曲线](figures/fig03_quality_curves.png)

**图 3**：实线 = 模型侧（10 步），空心方块 / 菱形 = 实测 seed / final（3 帧中位与极值）。
虚线在 5.5 处标块边界。三个面板讲的是同一件事：模型侧 cv 0.12–0.20、pearson 0.91–0.96、ee 0.10–0.12，
实测点分别落在 0.58–1.24、0.56–0.76、0.26–0.33 —— 两条曲线**不在同一坐标尺度级别**上，
所以「模型侧一直在变好、实测没动」并不矛盾，是模型偏了。

![图 4 平面 / GS 起跑的可微优化 cv 曲线](figures/fig04_diffopt_curves.png)

**图 4**：`--accept-every 1`、200 步，纵轴 log。点划线是闭环参照（模型侧 final cv）。平面起跑（蓝）
46–99 步穿过参照线，GS 起跑（红）7–20 步就穿线但 200 步后不是四形状全优（方框 0.105 vs 平面 0.083）。
两者都不碰设备，全程离线。

![图 5 final 帧模型预测 vs 实测](figures/fig05_pred_vs_measured.png)

**图 5**：同口径 `ShapeObjective` 指标（`offline_analysis.json::consistency`）。模型 cv 一根柱子低到 0.10–0.15，
旁边的实测柱在 0.62–1.24；`ee_roi` 反过来。这张图就是「`model_only` 接受不可用」的可视化证据。

**口径说明**：本报告出现三份指标，差异已核对到 ≤0.03。
`manifest.json::metrics`（3 帧平均帧，图 1 图注）、`pilot_report.json`（逐帧指标的中位，§2.1）、
`offline_analysis.json::consistency`（对账用均值帧，§2.2 / 图 5）。三者最大差：cv 0.027、pearson 0.014、ee_roi 0.004。

![图 6a 方框逐轮演化（GIF，一帧一轮，模型预测）](images/iter_evolution_square_20261128.gif)

![图 6b 三角逐轮演化（GIF，一帧一轮，模型预测）](images/iter_evolution_triangle_20261128.gif)

![图 6c 圆逐轮演化（GIF，一帧一轮，模型预测）](images/iter_evolution_circle_20261128.gif)

![图 6d 星逐轮演化（GIF，一帧一轮，模型预测）](images/iter_evolution_star_20261128.gif)

**图 6**：`iterations.pkl` 逐轮重放动画，4 个形状各一个 GIF，**一帧一轮**：首帧是 seed（GS 初相，未优化），
随后块1 第 1–5 轮、块2 第 6–10 轮，共 11 帧。左图是送进前向的相位（2π 折叠；显示 SLM 面板
384×240 的矩形，面板外的填充行裁掉，**不做瞳掩膜** —— 光阑在物理预测模型内部起作用），
右图是该相位在当前冻结前向下的预测窗口（log1p 去背景）＋黄色目标外框；帧底标该轮的
cv / `target_pearson` / `ee_roi` 与该步模型 loss 变化（`candidate_model_loss_change`）。
**与图 2 一样是模型预测，不是实测**：中间迭代没有实拍。第 6 帧（块2 第 1 步）的相位断崖与 cv 回弹
就是 2.3 说的 `anchor` 重置，不是优化器变差。复现（离线，不占设备）：

`python scripts/slm/make_pilot_multishape_gifs_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes --out report/shape_trials/pilot_multishape_20261128/images`

![图 7a 方框：相位 | CCD 实测 | 模型预测（GIF，seed / final 两帧）](images/measured_seed_final_square_20261128.gif)

![图 7b 三角：相位 | CCD 实测 | 模型预测（GIF，seed / final 两帧）](images/measured_seed_final_triangle_20261128.gif)

![图 7c 圆：相位 | CCD 实测 | 模型预测（GIF，seed / final 两帧）](images/measured_seed_final_circle_20261128.gif)

![图 7d 星：相位 | CCD 实测 | 模型预测（GIF，seed / final 两帧）](images/measured_seed_final_star_20261128.gif)

**图 7**：把**实测**放进同一帧的三栏对比。左「送进 SLM 的相位（2π 折叠）· 面板」，
中「CCD 实测窗口（log1p 去背景）」，右「同相位的模型预测」；两帧 = seed / final
（各 3 帧平均），共用同一 log1p 标尺，闪烁即见差异。中栏蓝框 `#39d0ff` 是目标外框（与图 1 同口径），
右栏黄框 + 3 px 白描边（与图 6 同口径），两栏外框应目视重合。帧底一行给两栏各自的
cv / `target_pearson` / `ee_roi`。`final` 帧拍的是块2 全拒后保留的 `best`（= 第 5 轮相位，见 §2.1 口径说明）。

**读法**：同形状 seed→final，实测三项变化最多 0.032（星 cv 0.592→0.624；Δpearson ≤0.016、Δee_roi ≤0.014），
右栏模型 cv 却动了 0.063–0.101（方框 0.202→0.139、三角 0.199→0.098、圆 0.195→0.124、星 0.225→0.153）。
中栏两帧几乎不动、右栏明显不同 —— 这是 §2.2「模型 cv 乐观一个数量级、`ee_roi` 反向低估」的直观版本：
**本轮闭环改的只是模型看到的相位，光路里没有对应的改善**。

**为什么只有 2 帧**：这次 run 只在 seed / final 各采 3 帧，中间 9 轮没有实拍。逐轮实测要等下一轮
pilot 驱动接上逐轮采集（`scripts/slm/hw_lr_farfield_sweep_20261127.py` 的 `--capture-every` 是现成先例，
pilot 侧尚未接），所以图 7 不编造中间轮：帧数就是实测次数。参数：1160×390、2 帧 × 1200 ms、177.4–202.9 KB。
复现（离线，不占设备；`--mode measured` 只重出图 7，不动图 6）：

`python scripts/slm/make_pilot_multishape_gifs_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes --out report/shape_trials/pilot_multishape_20261128/images --mode measured`

## 4. 时间账

| 项 | 数值 | 来源 |
|---|---:|---|
| 设备锁 held 时长（端到端） | 174.1 s | 实验记录（`held=false` / `released=true` / `validator_exit_code=0`） |
| 运行目录内可复算窗口（`config.monotonic_ns` → 最后一帧结束） | 79.19 s | `config.json` + `manifest.json` |
| 首帧前（GS 初相 + 曝光探测 + 面板写入 + settle） | 12.93 s | 同上 |
| 每形状首阶段前的间隔 | 12.6–14.5 s | 同上 |
| 同形状 seed→final 间隔（10 步优化 + 面板写入） | 4.8–8.7 s | 同上 |
| 24 帧的采集跨度合计 | 1.29 s | `offline_analysis.json::timeline` |
| 逐迭代优化器合计（4 形状 × 10 步） | 1.53 s（中位 0.020–0.036 s/步） | 同上 |
| 单帧平均墙钟 | 7.25 s（174.1 s / 24 帧） | 计算值 |

**优化器占端到端不到 1 %**，降时只能从帧数、曝光、settle 与面板写入下手；
174.1 s 与 79.19 s 的差额（约 95 s）目前在锁窗口内没有分段打点，属待补的时间戳缺口，不敢按推测归因。

## 5. 设备占用与释放

- SLM：Santec SLM-200 #1（1200×1920，1064 nm，2π = 993 灰度）；运行结束 18:20:51「成功关闭SLM #1」。
- 相机：MER2-507-23GM NIR，12-bit（`full_scale=4095`、`counts_scale=16`），固定曝光 0.2 ms，窗口 220 px / step 2 px。
- 零饱和：8 条 capture 峰值 2311–2762 / 4095，`saturation_pixels=0`；`pilot_report.json` 逐行 `clipped_px=0`。
- 锁状态：`bench.lock` 空、无占用；本次 run 结束后 `released=true`。

## 6. 本轮改动

**① 对算法的改进：无。** 本轮不动 `multishape_objective.image_metrics` / `DifferentiableUniformityOptimizer`，
不调权重、不改 cap；§2.4 的平面起跑结论只作下一轮候选路线。

**② 对实验流程的改进：3 项。**

1. **饱和满量程改从 manifest 取**（`scripts/slm/pilot_multishape_acceptance_live_20261128.py::_row_full_scale`）：
   原实现不传 `--full-scale` 时用 `resolve_full_scale(..., camera=None)` 猜，12-bit 帧装在 uint16 容器里会被猜成
   65535，`clipped_px` 于是恒为 0 —— 这个门禁形同虚设。现在优先用采集端写进 manifest 的 `full_scale`（本 run 4095），
   CLI 显式给定时仍以 CLI 为准；配 1 条测试（`test_judge_run_uses_recorded_full_scale`，断言 65535 会漏判饱和）。
2. **新增配图脚本** `scripts/slm/make_pilot_multishape_figures_20261128.py`：一次产出图 1–5，只读 run 目录，离线可复跑。
3. **本报告**：把「模型 vs 实测」的口径差、块边界的 anchor 重置、cap 语义、`final` 拍的是 `best` 写进正文，
   避免下一轮再把模型指标当验收。
4. **配图脚本加实测模式**：`scripts/slm/make_pilot_multishape_gifs_20261128.py` 新增 `--mode {rounds,measured,both}`，
   复用 `analyze_pilot_run_20261128.measured_frame`（3 帧平均）与 `predict_frame`，在同一帧里并排放
   「相位 / CCD 实测 / 模型预测」（图 7）；实测两帧共用同一 log1p 标尺，闪烁对比才成立。默认 `both`。

## 7. 下一步（按影响执行路径排序）

1. **重拟合冻结物理预测模型**（与 B 线 y 映射 +37～+60 px 同源）：现有模型 cv 乐观一个数量级、ee 反向低估，
   只要它还在当 `accept_metric=model` 的裁判，加迭代次数都只是白烧时间。
2. **重拟合前不实验、也不冻结阈值**：`pilot_reference`（pearson ≥ 0.85 / ee_roi ≥ 0.70 / cv ≤ 0.30）保持草案状态。
3. **锁窗口分段打点**：把 174.1 s 与 79.19 s 之间约 95 s 拆成「预检 / 曝光探测 / GS 初相 / 面板写入 / 收尾」，
   否则「3 帧改 2 帧」的收益无法验证（默认值暂不改）。
4. **平面起跑实验试点**：以 `--accept-every 1` + 自平面 200 步为候选，先把 `ee_roi` 停滞（模型 0.10–0.13）与
   实测 0.26–0.33 的落差对齐，再谈阈值。
5. 多形状掩膜统一入口（`masks.build_box_core_masks()` 不能当统一入口）降为性能项，等物理预测模型稳定后再做。
6. **逐轮实测采集**（图 7 目前只到 seed/final 两帧）：pilot 驱动接 `--capture-every N`
   （`scripts/slm/hw_lr_farfield_sweep_20261127.py` 有现成实现），才能把「逐轮模型预测」换成「逐轮实测」；
   帧数会从 8 涨到 40+，须按 §4 的单帧墙钟重估锁窗口与 settle。

## 附：复现

```bash
# 1) 离线复盘（前向对账 + 逐迭代指标 + 时间线）
python scripts/slm/analyze_pilot_run_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes

# 2) pilot 判读（seed/final 中位、cv_gain、可达性）
python scripts/slm/pilot_multishape_acceptance_live_20261128.py --from-run data/debug/slm_transfer/pilot_multishape_20261128_4shapes

# 3) 本报告的全部 PNG 图（图 1–5）
python scripts/slm/make_pilot_multishape_figures_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes --out report/shape_trials/pilot_multishape_20261128/figures

# 3b) 本报告的两类 GIF（图 6 逐轮模型预测 + 图 7 实测对比；--mode 可分开只出一类）
python scripts/slm/make_pilot_multishape_gifs_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes --out report/shape_trials/pilot_multishape_20261128/images --mode both

# 4) 平面 / GS 起跑的可微优化探针（离线）
python scripts/slm/offline_diffopt_from_plane_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes --start plane --accept-every 1
```
