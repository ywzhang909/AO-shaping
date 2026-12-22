# 光束质量与闭环整形算法结构解析报告（算法优化点映射）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

**日期**：2026-12-08
**范围**：`src/ao_shaping/gui/ccd/beam_quality/`（只读解析）+ 闭环整形实际控制链所在的 `src/ao_shaping/gui/slm/`（为完成优化点映射而跨层核对）
**性质**：只读分析，未修改任何代码，未占用设备，未提交。

---

## 摘要

`beam_quality/` 目录本身是桌面外壳（页 0）的**光束质量测量/分析层**：负责逐帧分析、曝光闭环、帧源管理、趋势记录，**不包含闭环整形的相位计算与反馈控制**。闭环整形的完整控制链（相位计算 → SLM 下发 → CCD 采集 → 效果测量 → 反馈控制 → 在线适配）实际分布在 `gui/slm/` 下，核心在 `closed_loop_shaping.py`，硬件对接在 `closed_loop_bench.py`，页面入口在 `closed_loop_shaping_page.py`。本报告将两层拆开标注，并给出优化点映射与修改建议（不改码）。

关键结论：

1. **测量层（beam_quality）** 提供的是"光斑是什么"：峰值/均值/标准差/饱和占比、四法定心、包围椭圆、高斯拟合 σ/FWHM/R²，供趋势图与 CSV 导出；它**不产出**闭环接受判据所用的形状指标（correlation、relative_l2、cv_* 等）。
2. **控制层（gui/slm）** 的测量口径自成体系：`compare_to_target()` 复用 transfer 拟合链的 `fit.metrics`，在固定分析网格上比较"归一化后的形状"，与 beam_quality 的剖面口径**互不通用**。
3. **优化点集中在四处**：形状生成（`target_field`/`pattern_specs`）、相位优化（`refine_phase`）、测量与反馈口径（`compare_to_target`/`window_fraction`/门禁）、在线适配（`OnlineTransferAdapter`）。beam_quality 侧的优化空间主要是分析口径与曝光/采集参数的对齐。

---

## 一、算法结构：闭环整形完整链路

闭环整形一轮的固定事务顺序（`closed_loop_shaping.py:1-24` 模块头明示）：

> 写相位 → 稳定 → 取新帧 → 门禁 → 实测指标 → (可选) 在线适配 → 生成候选 → 人工/自动接受或回滚

### 1.1 链路分层总览

| 环节 | 函数/类 | 文件 | 行号 |
|---|---|---|---|
| ① 相位计算（候选生成） | `refine_phase()` | `gui/slm/closed_loop_shaping.py` | 829 |
| ① 目标强度场生成 | `target_field()` | `gui/slm/closed_loop_shaping.py` | 713 |
| ① 分析网格 | `analysis_grid()` | `gui/slm/closed_loop_shaping.py` | 244 |
| ② SLM 下发 | `Bench.apply_phase()`（协议） | `gui/slm/closed_loop_shaping.py` | 1553-1555 |
| ② 硬件实现 | `HardwareBench.apply_phase()` | `gui/slm/closed_loop_bench.py` | 163 |
| ③ CCD 采集 | `Bench.capture()`（协议） | `gui/slm/closed_loop_shaping.py` | 1557 |
| ③ 硬件实现 | `HardwareBench.capture()` | `gui/slm/closed_loop_bench.py` | 197 |
| ③ 光束质量页帧源 | `CameraFrameSource` | `gui/ccd/beam_quality/frame_source.py` | 149 |
| ④ 效果测量·帧门禁 | `check_frame()` | `gui/slm/closed_loop_shaping.py` | 163 |
| ④ 效果测量·形状比对 | `compare_to_target()` | `gui/slm/closed_loop_shaping.py` | 323 |
| ④ 效果测量·能量口径 | `window_fraction()` | `gui/slm/closed_loop_shaping.py` | 420 |
| ④ 效果测量·0 级搬走能量 | `zero_order_removal_measurement()` | `gui/slm/closed_loop_shaping.py` | 454 |
| ④ 效果测量·效率汇总 | `shaping_efficiency_report()` | `gui/slm/closed_loop_shaping.py` | 571 |
| ⑤ 反馈控制·主循环 | `ClosedLoopRunner.run()` | `gui/slm/closed_loop_shaping.py` | 1775 |
| ⑤ 反馈控制·单轮测量 | `ClosedLoopRunner._measure()` | `gui/slm/closed_loop_shaping.py` | 2148 |
| ⑤ 反馈控制·回滚 | `ClosedLoopRunner._rollback()` | `gui/slm/closed_loop_shaping.py` | 2128 |
| ⑤ 反馈控制·接受/拒绝 | `run()` 内 accept/reject/auto 分支 | `gui/slm/closed_loop_shaping.py` | 2000-2065 |
| ⑥ 在线适配 | `OnlineTransferAdapter` / `promotion_decision()` | `gui/slm/closed_loop_shaping.py` | 1037 / 1014 |
| ⑦ 页面配置入口 | `ClosedLoopShapingPage.on_start()` | `gui/slm/closed_loop_shaping_page.py` | 720 |

### 1.2 链路细节

**① 相位计算。** `refine_phase()`（`closed_loop_shaping.py:829`）在**冻结的 transfer 物理预测模型**（`FrozenDefocusForward` 等，模型参数是已晋级检查点、本轮不更新）上做有界相位更新：步长通过 `max_step_rad` 的 `tanh` 重参数化做逐像素信赖域，`phase_rms_cap` 限制整体相位 RMS。输入是 SLM 控制网格上的 `initial_phase`，目标 `target` 是相机采样网格上的强度场——两个网格不可混用（注释明确写了弄反会静默跑在错网格上）。候选相位封装为 `PhaseProposal`（`closed_loop_shaping.py:758`），携带预测分数与步长 RMS。

**② SLM 下发。** `Bench` 是协议（`closed_loop_shaping.py:1539-1559`），`apply_phase(phase, purpose="candidate"|"rollback")` 写相位。硬件实现 `HardwareBench.apply_phase()`（`closed_loop_bench.py:163`）驱动多 SLM 控制器。每轮写相位与配帧严格 1:1 配对（硬约束）。

**③ CCD 采集。** `Bench.capture()` 语义是"取一帧**新帧**"：帧必须晚于本次相位写入并带自己的帧号，旧帧、门禁失败的帧不得进入指标比较与适配数据（`closed_loop_shaping.py:12-15`）。`HardwareBench.capture()`（`closed_loop_bench.py:197`）实现真实采集；`CapturedFrame`（`closed_loop_shaping.py:1529`）携带帧数据、满量程、曝光时间。

**④ 效果测量。** 顺序为**门禁先于一切判断**：`check_frame()`（`closed_loop_shaping.py:163`）用 `GateThresholds`（`closed_loop_shaping.py:109`）判峰值/饱和/质心跳动/曝光偏差，未通过的帧没有资格被接受、比较或喂给适配。通过后 `compare_to_target()` 计算形状指标（见第三节）。能量口径（`window_fraction`）与形状判据严格分离，绝不混进接受判据。

**⑤ 反馈控制。** `ClosedLoopRunner.run()`（`closed_loop_shaping.py:1775`）是阻塞式编排，只在轮次边界响应暂停/停止/接受/拒绝。接受判据：候选实测分数必须优于已确认相位分数（`candidate_policy="confirm"` 人工确认 / `"auto"` 自动接受，auto 带 `auto_accept_margin`）。门禁失败 → `_rollback()`（`closed_loop_shaping.py:2128`）回滚到已确认相位并配帧落盘。连续门禁失败超过 `max_consecutive_gate_failures` 判 FAULT 停止。

**⑥ 在线适配。** `OnlineTransferAdapter`（`closed_loop_shaping.py:1037`）做**批量递增**适配：累计合规样本 → 从已晋级检查点 warm-start 重拟合 → 用独立验证相位比较后晋级。`promotion_decision()`（`closed_loop_shaping.py:1014`）是晋级判据：候选分数必须比在位检查点至少好 `promotion_margin`，且两者都有限。样本不足保持旧检查点并如实报告 `insufficient`，不得降低验证门槛。

**⑦ 页面配置入口。** `ClosedLoopShapingPage.on_start()`（`closed_loop_shaping_page.py:720`）构建 `ClosedLoopConfig`：`analysis_grid`（用户填的中心 + span）→ `target_field`（中心 + 半宽/半高，默认矩形）→ 全零起点相位 → 最大轮数、候选策略、适配开关、曝光。适配配置在**占用设备之前**校验。

### 1.3 beam_quality（页 0）的定位

`beam_quality/` 是测量/分析层，链路为：

| 环节 | 函数/类 | 文件 | 行号 |
|---|---|---|---|
| 帧源（相机） | `CameraFrameSource` | `frame_source.py` | 149 |
| 帧源（仿真） | `SimBeamSource` | `frame_source.py` | 后续段（约 460+） |
| 最新帧信箱 | `_LatestFrameQueue` | `frame_source.py` | 82 |
| CCD 互斥租约 | `ccd_lease` 的 try_acquire/release/current | `ccd_lease.py` | 全文 113 行 |
| 逐帧分析 | `analyze_frame()` | `analyzer.py` | 446 |
| 包围椭圆 | `ellipse_from_mask()` | `analyzer.py` | 341 |
| 高斯拟合 | `fit_profile()` / `gaussian_1d()` | `analyzer.py` | 245 / 222 |
| 2×2 binning | `bin_2x2()` | `analyzer.py` | 380 |
| 自动曝光闭环 | `next_exposure()` / `is_converged()` | `exposure_control.py` | 67 / 60 |
| 多帧平均 | `FrameAverage` | `exposure_control.py` | 98 |
| 主循环 | `_on_poll()` / `_analyze()` / `_update_stats()` | `app.py` | 911 / 950 / 1016 |
| 自动曝光节拍 | `_on_auto_exposure_tick()` | `app.py` | 834 |
| 趋势记录 | `TrendBuffer` / `TrendSample` | `trend_buffer.py` | 全文 192 行 |
| 趋势绘图 | `TrendWidget` | `trend_widget.py` | 全文约 520 行 |
| 剖面显示 | `ProfileWidget` | `profile_widget.py` | 全文 261 行 |
| 多页外壳 | `DesktopShellApp`（页 0-4 惰性创建） | `shell.py` | 全文 584 行 |

`shell.py`（`beam_quality/shell.py:1-58`）明确：页 1-4（迁移学习闭环整形、SLM 静态整形、实测闭环动态整形、持续整形）惰性创建，页 0 直接嵌入 `BeamQualityApp`。**闭环整形的相位/下发/反馈代码不在 beam_quality 目录内**，优化点映射必须跨层。

---

## 二、关键参数清单

### 2.1 闭环整形参数（gui/slm）

**`GateThresholds`**（`closed_loop_shaping.py:109-116`）——单帧门禁阈值，历史安全档位不是永久上限，每次运行按当前光路重定：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `saturation_fraction` | 250/255 ≈ 0.980 | 饱和像素占比上限 |
| `min_peak_fraction` | 0.02 | 峰值占满量程下限 |
| `min_peak_counts` | 32.0 | 峰值计数下限 |
| `max_centroid_jump_px` | 40.0 | 质心两轮最大跳动（px） |
| `exposure_tolerance_ms` | 0.5 | 曝光偏差容差（ms） |

**`ClosedLoopConfig`**（`closed_loop_shaping.py:1610-1638+`）——一次闭环运行的固定契约，开跑后不可变。主要字段与默认值：

| 字段 | 默认值 | 含义 |
|---|---|---|
| `max_rounds` | 8 | 最大轮数 |
| `candidate_policy` | "confirm" | confirm（人工确认）/ auto（自动接受） |
| `auto_accept_margin` | 0.0 | auto 策略下的接受余量 |
| `max_consecutive_gate_failures` | 3 | 连续门禁失败上限 → FAULT |
| `max_rounds_without_improvement` | 5 | 无改善轮数上限 |
| `step_iterations` | 60 | `refine_phase` 迭代次数 |
| `step_lr` | 0.02 | 相位步长学习率 |
| `max_step_rad` | 0.35 | 逐像素最大步长（tanh 重参数化） |
| `phase_rms_cap` | 1.2 | 整体相位 RMS 上限（rad） |
| `adapt` | True | 是否启用在线适配 |
| `exposure_ms` | None | 固定曝光（None=用当前） |
| `auto_expose` | False | 开场自动曝光（默认关闭保持旧行为逐位不变） |
| `auto_expose_target_fraction` | 0.6 | 开场自动曝光目标峰值占比 |
| `auto_expose_max_steps` | 6 | 开场自动曝光最大步数 |
| `auto_expose_band` | 0.2 | 开场自动曝光容差带 |
| `validation_every` | 3 | 适配验证间隔（每 N 轮一次 holdout） |
| `register_rejected_samples` | （默认关闭） | 门禁通过但被拒的候选轮是否登记为适配样本 |

**`AdaptationConfig`**（`closed_loop_shaping.py:986-993`）：`min_train_rows=4`、`min_validation_rows=2`、`refit_every=2`、`promotion_margin=0.01`、`iterations=40`、`lr=0.01`、`adaptation="alignment"`。

**页面控件参数**（`closed_loop_shaping_page.py:235-334` `_build_params`）：中心 X/Y、分析 span、目标半宽/半高、SLM 网格尺寸、最大轮数、曝光 ms、自动接受开关、适配开关。

### 2.2 光束质量分析参数（beam_quality）

**analyzer.py 常量**（行号以文件为准）：

- `FWHM_TO_SIGMA`、`MEDIAN_STRIDE=4`、`MIN_SIGMA=1e-3`、`FIT_MAX_NFEV=4000`（拟合最大函数评估数）
- `CENTER_METHODS`：四法定心（默认 `ellipse`），中心方法键集合
- `CENTER_SPREAD_TOLERANCE_PX = 3.0`：四法定心两两最大欧氏距离的容差（来源：2026-11-23 四法对账）
- `ProfileWidget` 显示参数：`MAX_POINTS=1200`（剖面散点上限）、`FIT_SAMPLES=400`（拟合曲线采样数）

**exposure_control.py**（`exposure_control.py:23-39`）：

| 常量 | 值 | 含义 |
|---|---|---|
| `AUTO_STATISTICS` | max / median / mean | 自动曝光反馈统计量选项 |
| `DEFAULT_TARGETS` | max=200, median=128, mean=100 | 各统计量默认目标灰度（MONO8 量纲） |
| `TOLERANCE` | 0.03 | 目标 ±3% 视为收敛 |
| `MAX_STEP_RATIO` | 4.0 | 单次曝光调整最大倍率（防过冲） |
| `MIN_REL_STEP` | 0.01 | 相对改动 <1% 不再调相机 |
| `FrameAverage` | size 1~10 | 多帧平均窗口（1 帧原样透传） |

**app.py 时序常量**（`app.py:176-181`）：

| 常量 | 值 | 含义 |
|---|---|---|
| `POLL_INTERVAL_MS` | 33 | ~30 Hz 取帧 |
| `HIDDEN_POLL_INTERVAL_MS` | 1000 | 隐藏页 1 Hz 保底采样（维持趋势连续性） |
| `TREND_INTERVAL_MS` | 200 | ~5 Hz 重绘趋势 |
| `TREND_MAXLEN` | 7200 | 趋势环形缓冲长度 |
| `AUTO_EXPOSURE_INTERVAL_MS` | 1200 | 自动曝光闭环周期（改一次曝光 ~1s） |

其他：`DEFAULT_EXPOSURE_MS=20.0`（`app.py:112`）、`ANALYSIS_MAX_WIDTH/HEIGHT=1920×1080`（`app.py:143-144`，分析前 >1080p 先 2×2 binning）、ROI 默认 640×480。

**pattern_specs.py 相位生成参数**（`pattern_specs.py:240-344`，`PATTERN_TYPES`/`PARAM_SPECS` 规格注册表，供 Streamlit 与桌面端共用，避免各自漂移）：

- `checkerboard`：period 默认 50 px（1-1000）
- `binary_grating`：a=2 / b=3 px，方向 horizontal|vertical
- `microlens_array`：lens_size=16 px，focal_length=300 mm，wavelength=1064 nm，pixel_size=8 um
- `turbulence`：r0=0.05 m，L0=10 m，pixel_scale=8 um，random_seed
- `zernike`：n=2 / m=0，amplitude=1.0 rad，radius（可选留空=自适应）
- `dammann`：order=3，fill_factor=0.5
- `vortex` 等（后续段）

生成器统一返回 **raw 未包裹弧度** float64 面板，包裹与灰度化只在驱动层（`pattern_specs.py:24-25`）。

---

## 三、测量口径

### 3.1 beam_quality 侧（光斑形态口径）

测量入口 `analyze_frame()`（`analyzer.py:446`），产出 `FrameMetrics`（`analyzer.py:114-134`）。标量字段经 `as_scalars()`（`analyzer.py:136`）进入趋势缓冲，键集合由 `trend_buffer.SCALAR_KEYS`（`trend_buffer.py:19-31`）锁定：

| 口径 | 含义 | 测量位置 |
|---|---|---|
| `max` / `mean` / `std` | 峰值 / 均值 / 标准差（**fluctuation 的逐帧口径**） | `analyze_frame`（analyzer.py:446） |
| `cx` / `cy` | 光斑中心（四法定心，默认 ellipse） | `_select_center`（analyzer.py:425）等 |
| `sat_ratio` | 饱和占比（按帧生效满量程，MONO12 为 4095；无位深注记回退 dtype） | `analyze_frame` |
| `semi_major` / `semi_minor` | 包围椭圆长短半轴（半高阈值，二阶矩） | `ellipse_from_mask`（analyzer.py:341） |
| `sigma_x` / `sigma_y` | 过中心剖面一维高斯拟合 σ（px） | `fit_profile`（analyzer.py:245） |

派生口径：半径 = 等效半径 / 半轴均值 / 高斯 FWHM / 高斯 1-e²（`trend_widget.py:1-14` 模块头，绘图时换算）；`EllipseParams.fwhm_major/fwhm_minor`（analyzer.py:87-92）、`GaussianFit.fwhm`（analyzer.py:108）。

**与冻结判据的对应**：`CENTER_SPREAD_TOLERANCE_PX=3.0`（四法定心两两最大差，2026-11-23 对账结论，见 `app.py:129-132` tooltip 与 `_update_center_spread`，`app.py:997`）；`ANALYSIS_MAX_WIDTH/HEIGHT=1920×1080` 与 >1080p 先 `bin_2x2`（analyzer.py:380）的降采样口径。

**注意**：beam_quality 侧**没有** ee（衍射效率）、形状相关 CV、0 级能量搬走等闭环判据口径——这些在 gui/slm 侧。

### 3.2 gui/slm 侧（闭环判据口径）

**帧门禁 `check_frame()`**（`closed_loop_shaping.py:163`）：输出 `FrameGate`（`closed_loop_shaping.py:120-129`），`ok=False` 的帧不得进入指标比较与适配。判定用 `GateThresholds`（见 2.1）。质心由 `_centroid()`（`closed_loop_shaping.py:150`）计算。

**形状比对 `compare_to_target()`**（`closed_loop_shaping.py:323-351`）——**闭环接受判据的核心**。流程：先 `field = clip(measured - bias, 0, None)` 减掉与形状无关的加性偏置，再各自除以自身均值归一化后在固定网格比较。返回键：

| 键 | 含义 |
|---|---|
| `correlation` | 归一化场与目标的相关系数 |
| `relative_l2` | 相对 L2 误差（分数越低越好，与 `score_from_metrics`（674）组合） |
| `cv_abs_error` | CV 绝对误差 |
| `cv_field` | 归一化实测场的变异系数（旧别名 `cv_measured` 语义已修正为此） |
| `cv_target` | 目标掩膜 CV（二值掩膜几何常数，旧别名 `cv_prediction`） |
| `clipped_fraction` | `measured < bias` 像素占比（偏置估计偏高的诊断量） |

偏置来源：`forward_bias()`（`closed_loop_shaping.py:260`，冻结 forward 的加性偏置 `background + bias_counts/exposure_ms`）；实测偏置 `measured_frame_bias()`（`closed_loop_shaping.py:302`，分位数法）。

**能量口径 `window_fraction()`**（`closed_loop_shaping.py:420`）：目标窗口内能量占比，**单独报告，绝不混进接受判据**。

**0 级搬走能量 `zero_order_removal_measurement()`**（`closed_loop_shaping.py:454`）：需要同曝光暗帧 + 0 级圆窗参数（center_xy、radius_px）+ 同场平相位帧与最优轮实测帧，缺任一项给明确错误说明（`closed_loop_shaping.py:630-652`），不静默跳过。

**效率汇总 `shaping_efficiency_report()`**（`closed_loop_shaping.py:571`）：汇总平相位/最优轮实测帧、零级移除结果等，是 **ee（衍射效率）类口径的落点**；`load_slm_diffraction_efficiency()`（`closed_loop_shaping.py:520`）加载 SLM 衍射效率参考数据。

**分数合成 `score_from_metrics()`**（`closed_loop_shaping.py:674`）：由指标映射为标量分数（分数越低越好）。

**接受判据对应**：预测分数与实测分数在记录里分开保存（`RoundRecord.measured_score` / `predicted_score`，`closed_loop_shaping.py:1563-1577`），页面上也必须分开显示（模块头"实测优先"硬规矩）。

### 3.3 漂移与 ABBA 口径

闭环主链（`closed_loop_shaping.py`）**不实现 ABBA 交错测量**；ABBA/漂移口径在迁移学习侧：

- `transfer_progress.py`：验收口径"CCD 配对 ABBA 交错测量 验收 / 模型损失验收 / 混合口径（逐块）"（约 426-433），漂移读数展示（约 592-593、646-647），CV/核心峰值随采集序号的交错视图（约 1263）
- `transfer_desktop/verdict_lines.py`：0 级光斑零点漂移 Δx/Δy 展示（约 244）
- `transfer_desktop/params.py`：阶段参数（约 148-222）

闭环中对应"漂移"的是**质心跳动门禁**（`max_centroid_jump_px=40`）与分析网格以光斑为原点（`analysis_grid`，`closed_loop_shaping.py:244-257`，与 `transfer.fit.load_dataset` 同式，保证闭环分数与离线验证逐点对齐）。

---

## 四、优化点映射

### 4.1 整形形状生成

| 位置 | 当前实现 | 优化点 |
|---|---|---|
| `target_field()`（closed_loop_shaping.py:713） | 仅 rect（矩形）与 ring（环形）两种形状，1/0 掩膜，中心用相机像素坐标 | 扩展形状族（与 `pattern_specs` 的形状族对齐）；中心/半宽半高的自动估计（当前由人工在页面填） |
| `analysis_grid()`（closed_loop_shaping.py:244） | 以光斑为原点、步长 2 px 的固定网格，窗口开跑锁定 | 网格 span 自适应（当前人工填 span）；与 WFS/质心估计联动 |
| `pattern_specs.py` | 纯规格注册表（checkerboard/grating/microlens/turbulence/zernike/dammann/vortex…），桌面与 Streamlit 共用 | 新形状先在此登记规格，再由 `pattern_controls` 渲染控件，避免两处漂移 |
| `pattern_controls.py` | PatternHelper 相位生成器的控件树 | 相位生成器的统一入口/参数转发层 |

### 4.2 相位优化与参数调节

| 位置 | 当前实现 | 优化点 |
|---|---|---|
| `refine_phase()`（closed_loop_shaping.py:829） | 冻结 forward 上的有界相位更新（tanh 信赖域 + RMS 上限），迭代 60、lr 0.02 | 步长调度、多起点、候选策略（当前单候选 confirm/auto）；`step_iterations/step_lr/max_step_rad/phase_rms_cap` 均在 `ClosedLoopConfig` 可调 |
| `ClosedLoopConfig`（closed_loop_shaping.py:1610） | 开跑后不可变的契约 | 参数暴露面：页面当前只暴露轮数/策略/曝光/适配开关，其余（步长、RMS 上限等）默认值固化在配置类，优化时需扩展页面控件并显式传入 |
| `ClosedLoopShapingPage.on_start()`（closed_loop_shaping_page.py:720） | 构建配置、占用设备前校验适配输入 | 参数传递链路单一，改动集中在页面控件与配置构造 |

### 4.3 漂移 / ABBA 补偿

| 位置 | 当前实现 | 优化点 |
|---|---|---|
| `check_frame()` 质心跳动门禁（closed_loop_shaping.py:163） | 单点质心、40 px 硬门 | 漂移补偿：把 ABBA 式配对引入闭环轮次（当前闭环无 ABBA，只有 transfer 侧有）；质心漂移的软补偿（记录漂移趋势而非硬门） |
| `_centroid()`（closed_loop_shaping.py:150） | 单帧质心 | 与 beam_quality 四法定心口径对齐的可选项（当前两套质心口径未统一） |
| `transfer_progress.py` / `verdict_lines.py` | ABBA 交错测量与漂移展示在迁移学习侧 | 闭环若要引入 ABBA，参考此处的配对与验收口径实现，保持两处口径一致 |

### 4.4 测量与反馈口径

| 位置 | 当前实现 | 优化点 |
|---|---|---|
| `compare_to_target()`（closed_loop_shaping.py:323） | 减偏置 → 各自归一化 → 固定网格形状比对；键 correlation/relative_l2/cv_* | 接受判据的合成权重（`score_from_metrics`，674）；偏置估计的鲁棒性（clipped_fraction 诊断） |
| `window_fraction()`（closed_loop_shaping.py:420） | 能量单独报告 | 是否引入能量-形状联合约束（当前明确不混进接受判据，改动需谨慎） |
| `zero_order_removal_measurement()`（closed_loop_shaping.py:454） | 0 级搬走能量，缺输入给明确错误 | 默认开启策略、暗帧自动采集流程 |
| `shaping_efficiency_report()`（closed_loop_shaping.py:571） | ee 类效率汇总 | 与 ao-diffraction-efficiency skill 的分母口径对齐（三种分母不可互换，见该 skill） |
| beam_quality 分析口径（analyzer.py:446） | 光斑形态（峰值/std/椭圆/高斯） | 与闭环判据的交叉验证：用 beam_quality 的 std（fluctuation）监控闭环稳定性，用闭环指标验证 beam_quality 口径 |

---

## 五、修改建议（不改码，仅方向）

| # | 函数/位置 | 文件 | 行号 | 当前实现摘要 | 建议改动方向 |
|---|---|---|---|---|---|
| 1 | `target_field()` | `gui/slm/closed_loop_shaping.py` | 713 | 仅 rect/ring 两种目标掩膜，中心人工填 | 扩展形状族（与 `pattern_specs` 对齐）；中心/半宽半高从质心估计自动派生，减少人工标定 |
| 2 | `refine_phase()` | `gui/slm/closed_loop_shaping.py` | 829 | 冻结模型上单起点有界相位更新，固定迭代 60 / lr 0.02 | 步长调度与多候选生成；将 `step_iterations/step_lr/max_step_rad/phase_rms_cap` 暴露到页面参数，支持按形状类型预设 |
| 3 | `ClosedLoopConfig` | `gui/slm/closed_loop_shaping.py` | 1610 | 开跑即冻结的契约，多数参数未暴露 | 补齐页面控件 → 配置字段的显式传递链；为不同形状族提供配置预设 |
| 4 | `check_frame()` | `gui/slm/closed_loop_shaping.py` | 163 | 质心跳动 40 px 硬门 + 饱和/峰值门禁 | 引入 ABBA 配对补偿漂移（参考 `transfer_progress.py` 口径）；质心漂移趋势记录，软补偿替代硬门 |
| 5 | `compare_to_target()` | `gui/slm/closed_loop_shaping.py` | 323 | 减偏置+归一化形状比对，cv 键命名已修正 | 优化偏置估计鲁棒性（利用 `clipped_fraction` 反馈）；`score_from_metrics` 的权重按形状类型自适应 |
| 6 | `window_fraction()` / `zero_order_removal_measurement()` | `gui/slm/closed_loop_shaping.py` | 420 / 454 | 能量与 0 级搬走能量单独报告 | 明确能量约束在验收中的角色（是否联合判据）；0 级暗帧采集自动化 |
| 7 | `shaping_efficiency_report()` | `gui/slm/closed_loop_shaping.py` | 571 | ee 类效率汇总 | 与 ao-diffraction-efficiency skill 的三种分母口径逐项对齐后再引用 |
| 8 | `OnlineTransferAdapter` / `promotion_decision()` | `gui/slm/closed_loop_shaping.py` | 1037 / 1014 | 批量递增适配，候选须优于在位 `promotion_margin` | 适配样本策略（`register_rejected_samples` 默认关闭，评估开启收益）；验证集划分的防泄漏审查 |
| 9 | `analyze_frame()` / `_select_center()` | `gui/ccd/beam_quality/analyzer.py` | 446 / 425 | 四法定心+包围椭圆+高斯拟合的逐帧形态分析 | 与闭环质心口径（`_centroid`）做一致性对账，输出统一中心估计供两处复用 |
| 10 | `next_exposure()` / `FrameAverage` | `gui/ccd/beam_quality/exposure_control.py` | 67 / 98 | 自动曝光倍率闭环 + 1~10 帧平均 | 曝光策略与闭环 `auto_expose`（closed_loop_shaping.py:1630-1633）参数对齐，避免两套曝光口径 |
| 11 | `_on_auto_exposure_tick()` | `gui/ccd/beam_quality/app.py` | 834 | 1200 ms 节拍的自动曝光闭环 | 与闭环页的开场自动曝光共用策略实现（当前两处独立） |
| 12 | `_LatestFrameQueue` / `CameraFrameSource` | `gui/ccd/beam_quality/frame_source.py` | 82 / 149 | 容量 1 最新帧信箱 + 相机帧源 | 帧号/时序标注（闭环要求帧带帧号且晚于写入，beam_quality 侧可补充对应标注以支持交叉审计） |

---

## 附：口径对应速查

- **闭环接受判据**：`compare_to_target` 的 correlation/relative_l2（形状）+ 门禁（`check_frame`）→ `ClosedLoopRunner.run` 决策。
- **能量口径**：`window_fraction`、`zero_order_removal_measurement`——单独报告，不进接受判据。
- **ee 口径**：`shaping_efficiency_report` + `load_slm_diffraction_efficiency`；与 ao-diffraction-efficiency skill 的分母约定对齐后方可引用。
- **CV 口径**：`compare_to_target` 的 `cv_field` / `cv_target`（闭环）；beam_quality 侧的 `std` 是逐帧 fluctuation 口径，两者不可混用。
- **漂移口径**：闭环内为质心跳动门禁；ABBA 交错测量与漂移验收在迁移学习侧（`transfer_progress.py` / `transfer_desktop/verdict_lines.py`）。

**说明**：本报告行号基于 2026-12-08 工作树状态（`master` 分支）。改动代码前须遵守 `../../docs/dev/coding_conventions.md`，并先查 `../../docs/dev/module_inventory.md` 确认包/函数放置位置。
