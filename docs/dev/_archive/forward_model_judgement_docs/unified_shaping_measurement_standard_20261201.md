# 整形测量与验收统一口径（2026-12-01）

**状态**：口径正文，唯一。本文件只统一「怎么说、怎么算、拿哪一个数」，**不改生产代码**
（与复核 §4 F01–F10 的「生产代码本轮不作改动」一致）。任何并列的旧表述以本文件为准；
今后改动相关脚本或报告时，连带删除本文件已取代的旧说法。

**来源**：复核文本
[`report/shape_trials/forward_model_review_20261201/forward_model_review_20261201.md`](../../report/shape_trials/forward_model_review_20261201/forward_model_review_20261201.md)
（下称「复核」）§3–§4；其 §4 末行原文「生产代码本轮不作改动」。归属行号按 2026-12-01
HEAD `6532ad03` 核对；复核给出的建议（低维校正、物理预测模型 + 小型残差 MLP）仍属**未采纳建议**，
不是既定方案。

**使用规则**

1. 同一量在结论、报告、判读脚本三处必须是同一名字、同一分母、同一单位。名字取自
   `docs/terminology_glossary.md` §1.7 / §3。
2. 「不可判定」是一等结果（`available=false` / `verdict=undecidable` + 中文 `reason`），
   不得用插值、裁剪或换分母凑出一个数。
3. 本文件不改任何阈值。复核只更正参考角口径与 grating 轴判；阈值一格未动。

---

## 0. 不一致清单（逐条）与归属

| ID | 复核指出的不一致 | 现状出处 | 统一后的唯一标准 |
|---|---|---|---|
| I1 | 「有效秩 2.66」「秩亏」与「前两项占 95.91%」被当成同一个量 | `scripts/slm/direction_abba_design_20261201.py` docstring（7 模式响应矩阵有效秩 2.66）；`report/shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md`（E1/E2/E3 余弦 0.937/0.724/0.393 → 写成「秩亏」） | 两者是**不同矩阵的不同统计量**：2.66 取自 7×7 响应矩阵的归一化奇异值谱；95.91% 取自六个余弦向量的 Gram 谱。二者都不得写成「秩」。见 §1 |
| I2 | 把「前两项 95.91%」当硬秩（矩阵秩 = 2） | 复核 F06「不把前两项 95.91% 当硬秩」 | 只报「有效方向数 `n_eff`」= 累计能量占比首次 ≥ 0.90 的维数（此处 2，占 95.91%），并同时报第三、第四维占比。禁止「秩 2 / 秩亏 / rank deficiency」 |
| I3 | 传播输入布局 ≠ 实际下发布局 | `src/ao_shaping/tools/slm/transfer/capture.py:104` `to_panel` 做 3×3 铺满；真实下发是 `WavefrontCorrection.resize_to_panel` 的 **1:1 居中补零** | 传播输入必须由**与实际下发相同的离散映射**构造；新会话 `command_panel_layout="center_padded"`，并把该字段与原子数组哈希写进采集记录与检查点。`to_panel` 只允许用于 `control_grid` 历史复现 |
| I4 | 640 网格落到 1920×1200 面板有 5 套实现，无单一事实源；`capture.to_panel` 无单测 | 驱动 `WavefrontCorrection.resize_to_panel`（居中补零）、`capture.to_panel`（铺满）、`panel_geometry.phase_to_panel`（zoom）、`_upsample_phase`、`phase_model_to_panel`（块状） | 交付映射只认一套：**以实际写入面板的字节为准**（§2.1）。其余实现必须在调用处标注 `layout=`，报告中不得省略 |
| I5 | 入射/光学中心有两个值；零级中心 argmax 被契约禁止却在别处使用 | 几何设计中心 `(960,600)` vs 实测入射中心 `(960,690)`；`continuous_shaping_contract_20261128.md:43-45` 要求椭圆拟合、禁止全窗 argmax；`utils/image/beam_metrics.py:683` `zero_order_center` 用 argmax 锚定 + 局部质心；`drivers/AGENTS.md` 写「0 级 = 帧全局最大」 | 几何设计中心与实测入射中心是**两个字段**，不得互相替换；零级中心只用**会话内冻结**的 `center_method` + 数值，逐帧不得重算；argmax 只能作锚点，不得单独作为中心上报（§2.2） |
| I6 | 编码满量程 1023 与物理 2π 灰度 993 混用 | `drivers/slm/santec/driver.py:76-104`：1023 = 面板灰度满量程/硬件常量；993 = 本机 1064 nm 由 `SLM_Ctrl_ReadWL` 回报的物理 2π 灰度（phase=206 ⇒ 1023×2/2.06） | 1023 是**编码标度**（配置 `[slm] two_pi_grayscale`，缺省 1023）；993 只作诊断/上报，**不参与** rad→gray 编码。按 1023 编码在该面板上有意产生 ≈+3% 过调制。两者不得互换（§3.3） |
| I7 | counts 与 counts/ms 直接比较 | `fit.py` 模型侧 counts/ms、相机侧 counts；复核 §3.1「19 倍背景」 | 唯一换算入口 `transfer/radiometry.py::count_rate`；减偏置必须同单位（模型侧 `forward_bias(forward, exposure_ms)`，相机侧 `measured_frame_bias(frame)`）。台账：1369.94×0.05 = 68.50 counts vs 实测 70.7（0.97 倍） |
| I8 | 能量分母全帧 vs ROI 窗口并存 | `beam_metrics.py:241` `masked_energy_fraction`（分母可传全帧或掩膜外）与 `square_1000_diff_abba` 的窗口版 | 每个能量数必须带 **(分母, 窗口, 单位)** 三元组；同一张表内不得换分母。窗口版必须显式传 `mask` |
| I9 | 衍射效率三分母互换；窗交叠仍报效率 | 复核 §3.5、S16（零级与一级窗口交叠 27.18%，净量出现负值） | `F0` / `M0` / `S0` 三个分母**不可互换**（见 `libs/skills/ao-diffraction-efficiency/SKILL.md`）。交叠面积超门 → `available=false`，不得把负净量解释成可搬光效率 |
| I10 | 展示用的非负裁剪与拟合噪声估计暗中互换 | `transfer/zero_order.py:10-12`（`clip(frame-dark, 0, None)`、取最近曝光档暗帧） | 拟合可用未截断暗减数据 + 偏置模型；展示用裁剪规则必须单独披露。两者不得互换 |
| I11 | 拟合损失的 CV 项奖励「CV 等于目标」，与 `masked_cv` 惩罚方向相反 | `fit.py:302` `fit_loss`（`(1−corr) + 0.25·L_image + 0.25·L_CV`） | 验收与优化必须同向：`masked_cv` 越小越好；任何 CV 项只能是**惩罚偏离目标**。本轮不改生产代码，`L_CV` 改写与 `L_Δ` 一起列为 E1 通过后的唯一候选（§4.3） |
| I12 | 验收只约束图像外观，不约束差分响应 | `fit.py:170` `metrics` 只报 `correlation` / `cv` / `relative_l2` | 验收三段式：图像项 + 差分项 + 能量项，缺一不算通过（§4.2）。差分项是「梯度可用」的硬门（复核 F04） |
| I13 | 同一指标名有多份实现与多种退化值 | corr 8 处、CV 7 处，CV 退化值 4 种（`0.0` / `inf` / `nan` / `None`） | 定义唯一化到 §5 的实现表；退化策略留给调用点但必须在报告里写明用的是哪一种 |
| I14 | 把 160 帧当 160 个独立训练相位 | S08：160 帧 = 32 次方向探针写入 | 独立相位计数只数**命令**（32），帧数是重复测量。所有分组统计按相位与采集块分组 |
| I15 | β 非线性、串扰强度被下结论 | S08/S10（β 正负混杂）、S11（照明外探针无法诊断串扰） | β 只报「本会话、本幅值区间的描述区间」；串扰只报「照明覆盖不足，不能判定」。均不得给结论性数值 |
| I16 | 零轮运行被记为成功 | 11-30 MIL `rounds=0`（USB −10002） | `rounds==0` / `-10002` / `-1000` → 记「未运行」或「中止」，不得记成功、不得计收益 |
| I17 | 跨会话曲线被拼接、噪声跨会话借用 | 复核 §3.4 | 曲线不得跨会话拼接；噪声只在**同一会话**内估计与借用；跨会话只作并列展示 |
| I18 | 三条噪声门被当作可换算；额外盲乘 √2 | relL2 `DELTA=0.20`、corr 0.5、相对强度 2e-3 | 三条门各自独立，不可换算；禁止额外盲乘 √2；块数不足只报描述区间 |
| I19 | 有限优化失败被当作不可达证明 | 复核 §3.5（S05 未达相关性目标、S13 无 Airy 环） | 只报「该模型 + 该参数空间 + 该预算下失败」；不得据此断言物理不可达 |

---

## 1. 有效方向：`n_eff`，不是「秩」

**事实（S08，本报告唯一新计算的量）**：六个方向余弦向量构造的 Gram 矩阵特征值

| 维 | 特征值 | 能量占比 |
|---|---|---|
| 1 | 2.14915 | 53.73 % |
| 2 | 1.68706 | 42.18 % |
| 3 | 0.15701 | 3.93 % |
| 4 | 0.00678 | 0.17 % |
| 和 | 4.00000 | 100 % |

**唯一表述**：`n_eff = 2`，前两项累计 **95.91 %**；第三维 3.93 %、第四维 0.17 % 单独列出。
`n_eff` 定义为「累计能量占比首次 ≥ 0.90 的维数」，门为 0.90（预注册值，不随数据回头调）。

**禁止**：`秩 2`、`秩亏`、`rank deficiency`、`有效秩 2.66`。
`2.66` 是 `direction_abba_design_20261201.py` 对 **7×7 逐模式响应矩阵**的归一化奇异值谱
给出的另一个量，与 Gram 谱无关，不得写进同一句话，也不得互相替代。

**数值防护不等于秩**：`fit.py:62` 的 `cond(matrix) > 100 → degenerate camera geometry`
是 ramp 矩阵可用性门（相机几何退化），与「有效方向」无关；报告不得引用它证明秩。

**每个方向必须同时报**：单块差分 RMS、差分 SNR、与预测差分的余弦、`β`、两块一致性。
缺任一项即不得写「该方向可用」。

---

## 2. 交付布局、面板与中心

### 2.1 交付数组是唯一事实

- 面板 **1920×1200**（`utils/slm/bench_constants.py`），送屏链路无翻转/转置。
- 640×640 命令相位 → 面板：真实下发 = **1:1 居中补零、不插值**
  （`WavefrontCorrection.resize_to_panel`），检查点字段 `command_panel_layout="center_padded"`。
- `command_panel_layout` 的历史默认是 `control_grid`（3 px/样本铺满），**用错会有 3×
  频率压缩**：同一检查点按 `control_grid` 解释得 `corr ≈ −0.32`，按 `center_padded`
  解释得 `0.84–0.97`（`continuous_shaping_contract_20261128.md` §10.9）。
- **新会话规则**：默认 `center_padded`；采集记录与检查点必须写
  `command_panel_layout`、命令网格尺寸、原子数组哈希。
- 规则本身：传播输入由「同一离散映射」从命令相位构造，**不得**用「哪个组合相关性最高」
  反推几何（复核 F01）。

### 2.2 两个中心，两个字段

| 字段 | 定义 | 用法 |
|---|---|---|
| `panel_design_center` | 面板几何中心，本机 `(960, 600)`（x=column, y=row） | 冷启动初值、图案居中 |
| `incident_center_measured` | 实测光束入射中心，本批读数 `(960, 690)` | 模型比较、窗口冻结 |

两者不得互相替换，报告必须写明本次用的是哪一个。

**零级中心**：契约 §1 要求「零级光斑椭圆拟合中心」，全窗 `argmax` 不得作为中心
（`continuous_shaping_contract_20261128.md:43-45`）。而 `beam_metrics.zero_order_center`
是 argmax 锚定 + 局部质心细化，`drivers/AGENTS.md` 又写「0 级 = 帧全局最大」。
**统一**：

1. 判据比较只用**会话内冻结**的 `center_method` + `(x, y)`，逐帧不得重算；
2. `center_method` 必须写进记录，取值只能是 `ellipse_fit` 或 `argmax_anchor_refined`；
3. `argmax` 单独只允许作粗锚点，不得作为上报中心；热像素/杂散光主导帧按 `despike_k`
   剔除后再定锚。

### 2.3 中间缓冲不是面板

`fit.py:150-153` 在 `(1920, 1920)` 缓冲里重采样再取前 1200 行，那是插值辅助数组，
不是物理面板。报告与文档不得据此写「面板 1920×1920」。

### 2.4 编码标度

见 I6：**1023** 是面板灰度满量程（10 bit）与硬件常量（灰阶钳制、CSV、诊断换算），也是
`[slm] two_pi_grayscale` 的缺省编码标度；**993** 是本机 1064 nm 的物理 2π 灰度
（`SLM_Ctrl_ReadWL` → `phase=206` → `1023×2/2.06`），只作诊断与翻转等待估算。
按 1023 编码在该面板上给出 2.06π 即 ≈+3 % 过调制，这是与官方软件/矫正 CSV 对齐的
**有意约定**，不是标定误差；`phase_gain` 不得用来「修正」它。

---

## 3. 单位、分母与可判定性

### 3.1 单位

| 量 | 单位 | 唯一入口 |
|---|---|---|
| 模型 `predict()` 输出 | counts/ms | — |
| 相机帧 | counts（8-bit，`full_scale=255`；MONO12 走 `cam.effective_full_scale`） | — |
| 两者换算 | ÷/× `exposure_ms` | `transfer/radiometry.py::count_rate` |

减偏置必须同单位：模型侧 `forward_bias(forward, exposure_ms)`；相机侧
`measured_frame_bias(frame)`。把速率偏置减到帧上会把整帧裁到 0。

### 3.2 分母

每个能量数写全 **(分母, 窗口, 单位)**：

- 分母：`F0`（平相位同窗能量）/ `M0`（可搬光）/ `S0`（平相位全光量）——三者不可互换；
- 窗口：全帧 / ROI 掩膜 / 零级圆窗（`ZERO_RADIUS_PX = 16.0`）——不得换；
- 单位：counts 或 counts/ms —— 跨曝光比较必须归一。

### 3.3 可判定性

- 零级窗与 `+1` 级窗交叠超门（S16 实测 27.18 %）→ `available=false`；
- `F0 ≤ 0`、任一侧饱和、平相位与整形帧的曝光归一总光量比超出 `LIGHT_RATIO_RANGE=(0.6,1.6)`
  → `available=false`（`transfer/zero_order.py` 三道门禁）；
- 不可判定时禁止套用历史批次的值。

---

## 4. 验收：三段式

### 4.1 分工

| 段 | 回答 | 指标 |
|---|---|---|
| A 图像项 | 像不像 | Pearson `correlation`（声明掩膜）、`relative_l2`、`masked_cv`、`masked_energy_fraction` |
| B 差分项 | 能不能用来做梯度 | 同方向同幅值的 ± 扰动差分：`diff_cosine ≥ 0.8`、`β ∈ [0.75, 1.25]`、`diff_snr ≥ 6`、两块一致性 |
| C 能量项 | 有没有骗过判据 | 掩膜净能量（命名分母）、无饱和、参考漂移在预注册容限内 |

A 通过只说明外观相似；**B 未通过的方向不得用于大步梯度更新**（复核 F04）。
C 未通过时 A/B 的改善不得写成效率提升（变暗可以改善 CV）。

**判据出处与适用范围（防「回头调阈值」）**：`diff_snr ≥ 6` 沿用
`scripts/slm/direction_abba_analysis_20261201.py::TARGET_SNR = 6.0`；`diff_cosine ≥ 0.8`、
`β ∈ [0.75, 1.25]`、两块一致性（`two_block_cosine ≥ 0.8`、`two_block_rms_ratio ∈ [0.7, 1.4]`）、
无饱和、参考漂移为 **E1 新增预注册**，在 E1 数据采集之前写定，不随数据回头调。
这组门**不回套** 2026-12-01 批次：该批次 E1 `β = 1.375`、E2 `cos = 0.724`，
若套用会双双判负 —— 正因如此才需要 E1 的幅值扫描，而不是改写阈值。

### 4.2 噪声分辨门

三条门独立、不可换算：

| 门 | 阈值 | 用途 |
|---|---|---|
| `relative_l2` 变化 | 0.20 | 图像项可分辨性 |
| `correlation` | 0.5 | 图像项可用性 |
| 相对强度变化 | 2×10⁻³ | 能量项可分辨性 |

块数不足时只报描述区间，不做显著性断言；禁止额外盲乘 √2 来「补」缺少的块。

### 4.3 生产代码现状与唯一候选

- 现状：`fit_loss` = `(1−corr) + 0.25·L_image + 0.25·L_CV`（`fit.py:302`）；`metrics`
  只报图像项（`fit.py:170`）。CV 项方向与 `masked_cv` 相反（I11）。
- **本轮不改**。E1（同方向多幅值 ABBA）通过后，允许且仅允许以下改动进入预注册：
  1. `L_Δ`：成对相位差分监督（同基线、同幅值上比较实测与预测差分）；
  2. `L_CV` 改为**惩罚偏离目标**，与 `masked_cv` 同向；
  3. 能量项与噪声权重只在训练/验证阶段选定，权重冻结后不再调。
- 差分项与能量项的权重、噪声估计一律进预注册，不得用最终测试误差回头调。

### 4.4 E1「同方向多幅值 ABBA」是本口径的第一个执行者

- 采集：`scripts/slm/direction_amplitude_abba_capture_20261201.py`（默认 plan-only，
  `--execute` 才开设备）；分析：`scripts/slm/direction_amplitude_abba_analysis_20261201.py`。
- 规模：3 方向（`E1 E2 E3`）× 3 幅值（`0.03 / 0.06 / 0.09 rad`）× 2 块 × `+ - - +`
  = 72 主体状态；加 1 个 `reference_start`、8 个 signed ramp、4 个中途参考、1 个
  `reference_end`，共 **86 个有光状态 × 5 帧 = 430 帧**。
- 暗场**不在**该脚本内采：另走 `scripts/slm/capture_dark_flat_baselines.py --condition dark`，
  需操作员遮挡光路，且必须同曝光档。无同曝光暗场 → 能量项 `available=false`，不得默认 0。
- 目的：用同一方向不同幅值的 `β` 序列区分「相位→强度压缩」与「标称方向失真」；
  `β` 随幅值单调下降本身**只是描述**，不得写成「β 非线性成立」。

---

## 5. 唯一实现落点

改代码或写新判读脚本时按此表取函数，不得另写一份：

| 量 | 唯一实现 | 备注 |
|---|---|---|
| 掩膜内 CV | `utils/image/beam_metrics.py::masked_cv`（:203） | `floor` 由调用点给；空/非正均值返回 `0.0`，绝不 NaN/inf |
| 掩膜能量占比 | `utils/image/beam_metrics.py::masked_energy_fraction`（:241） | 窗口版必须显式传 `mask` |
| 曝光速率 | `transfer/radiometry.py::count_rate` | counts ↔ counts/ms 唯一换算 |
| 辐射度拟合 | `transfer/radiometry.py::fit_radiometry` | 只在 `comps.train` 上估 |
| 零级搬光 | `transfer/zero_order.py` | F0/G0 + 三道门禁 |
| 拟合指标 | `transfer/fit.py::metrics`（:170） | 只报图像项；差分项另立 |
| 衍射效率 | `tools/slm/calibration/diffraction_efficiency`（`movable-light`） | 三分母 |
| 方向判读 | `scripts/slm/hw_window_20261130_direction_verdict.py` | 参考角/轴判已冻结，`--convention` 默认值用于复现旧 A=FAIL 对照 |
| 零级中心 | `utils/image/beam_metrics.py::zero_order_center` | argmax 锚点 + 局部质心；上报须写 `center_method` |

---

## 6. 归因边界（可直接抄进报告的限制条）

1. 160 帧对应 32 个命令相位；独立相位数 = 命令数，不是帧数。
2. `β` 只在本会话、本幅值区间内描述；不得写「β 非线性成立」。
3. 照明覆盖不足的探针不能判定串扰强度；只写「不能判定」。
4. `rounds=0`（USB −10002）与 `-1000` 记「未运行/中止」，不计成功、不计收益。
5. 跨会话曲线不得拼接；噪声只在同会话内估计。
6. 有限预算优化失败不是不可达证明；没有自然 Airy 环不证明环形目标不可近似。
7. 三种分母、三种单位、三种窗口不互换；表中每一行都要能回答「分母是什么」。

---

## 7. 与既有文档的关系

- `docs/dev/continuous_shaping_contract_20261128.md` §10.9：几何订正已落地；本文件补
  「新会话默认 `center_padded` + 记录字段」，并在 §10.9 末尾加指向。
- `docs/terminology_glossary.md` §1.7：新增「差分余弦」「β」「有效方向数 `n_eff`」三条定义；
  §3 登记「秩 2 / 秩亏 → 有效方向数」等禁用表述。
- `docs/dev/hw_window_20261130_direction_freeze_prereg.md` §2/§11.3–§11.6：参考角与轴判
  的裁定不变；本文件不改判据。
- 复核 §5 的神经网络建议、§6 的 E1–E4 计划仍是**建议**：E0 的契约回归由本文件承担，
  E1 的采集/分析脚本另立（`scripts/slm/direction_amplitude_abba_*_20261201.py`）。

---

## 8. 反复验证结论：判据、日期与取代关系

本节收纳**多轮反复出现、易被误读为互相矛盾**的三类结论。每类给出判据、日期与
取代关系；引用时以本节口径为准，报告正文中的旧数值不得脱离判据单独引用。

### C1. Zernike 线性度 25/28 与 26/28

- **判据**：二者判据不同，**不互斥、不取代**。
  - `25/28`：判据为 `diag/A` 变异系数 <15% **且过原点拟合 R²>0.98**，数据源
    `raw_scan_20260916_003515.json`，出自 `report/slm/zernike_linearity/linearity.md`。
  - `26/28`：判据为 CV<15% **且方向余弦>0.9**（多尺寸线性度扫描），出自
    `report/slm/zernike_response_matrix_report/report.md`。
- **日期**：均为 2026-09-16 生成。
- **取代关系**：无。二者是不同判据下的各自统计，引用时须同时注明判据，不得合并或互相否定。

### C2. 闭环改善率 10.2% / 19.7% / 42.1%

- **判据**：均按闭环矫正前后 **RMS 降幅**计。
- **日期与出处**：
  - `10.2%`：2026-09-16，`gain=0.8` 3 轮小信号验证，RMS 0.3514λ → 0.3155λ，
    出自 `report/slm/zernike_linearity/linearity.md`。
  - `19.7%`：半径诊断异常剔除轮（扫描半径修正为 {450,600}），出自
    `report/slm/report2.md` §3.1 第 3 轮。
  - `42.1%`：矩阵 µm→λ + 系数 λ→rad(×2π) 修复轮，RMS 0.3564λ → 0.2065λ，
    出自 `report/slm/report2.md` §3.1 第 5 轮（当前最佳）及
    `report/slm/zernike_response_matrix_report/report.md`。
- **取代关系**：按修复轮次递进，**`42.1%` 为当前最佳，已取代 `19.7%` 与 `10.2%`**。
  后两者保留为历史中间状态，不得作为现行结论引用。

### C3. 噪声地板 0.00282 与 0.00040

- **判据**：同相位重复帧的 ΔJ 标准差；判据 `ΔJ_signal ≥ 2~3×ΔJ_noise` 方可分辨。
- **日期与测量条件**（**条件不同，不可直接比较**）：
  - `0.00282`：40 帧，固定中心 `(168, 155)`，出自
    `report/slm_pib_online/measure_shape_sensitivity/sensitivity.md`。
  - `0.00040`：10 帧，固定中心 `(160, 160)`，出自
    `report/slm_pib_heuristic_hw/measure_shape_sensitivity/sensitivity.md`。
- **取代关系**：无。二者帧数、固定中心不同，不互斥、不取代。各报告须固定并注明测量
  条件；当前各报告内结论以自身条件为准（`0.00040` 版得出 Δa≈0.2 rad 可用）。

---

## 9. 版本

| 日期 | 变更 |
|---|---|
| 2026-12-01 | 首版：按复核 §3–§4 的 I1–I19 建立唯一口径；只登记，不改生产代码，不动阈值 |
| 2026-12-03 | 新增 §8「反复验证结论：判据、日期与取代关系」，收纳 C1 线性度、C2 闭环改善率、C3 噪声地板三类易误读结论；只登记口径，不改判据与阈值 |
