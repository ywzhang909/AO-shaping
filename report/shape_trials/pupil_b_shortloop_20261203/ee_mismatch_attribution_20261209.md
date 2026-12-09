# 短闭环 EE 失配归因定稿：口径分层、同相位差分析与候选原因分级（2026-12-09）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/attrib_ee_mismatch_20261204.py`](../../../scripts/slm/attrib_ee_mismatch_20261204.py)
> **数据/关联脚本**: [`scripts/slm/analyze_retest_20261203.py`](../../../scripts/slm/analyze_retest_20261203.py)
> **运行环境**: 纯离线；只读 `data/model_in_loop_hw/` 两轮 NPY 与既有 `analysis.json`，不占 SLM / CCD / 激光；复算命令见 §7
> **说明**: 收敛 `retest_20261203.md` 记录的失配。核心：+32% 与 +9.7% 是两层不同口径；同 40 相机 px 窗上模型预测 shaped/before=1.13、实拍 0.600；+9.7% 由曝光信号级完全解释；settle 超时 4/4 而非 2/4；并更正 `attribution_20261204.md` 的窗口换算（43 网格 px＝39.7 相机 px，不是 2.48 px）。本报告不改采集/优化逻辑，不放宽 settle 判据，硬门仍为 40×40 相机 px ROI EE。机读结果 data/debug/attrib_ee_mismatch_20261204/attribution.json。
<!-- provenance:end -->

## 摘要

`retest_20261203.md` 把本轮记为「模型内 EE +32%、实机同口径只 +9.7%、ΔEE 两轮均负」的负面结果。本次同相位差分析把它拆成可判定的几条：

1. **两层口径必须分开。** `+32%` 是离线预算扫描在 **43 远场网格 px 窗**上的模型数（0.004456→0.005891）；`+9.7%` 是 **实机 40 相机 px 门**上的 raw EE（0.005029→0.005518）。`+32%` 不能当实机增益；而且它连模型内也不可复现——对**实机实际施加的那组相位**，同一窗口只有 **+13.1%**，150 步重优化才 +30.4%，说明它随重建/相位微差漂移 ~15%。
2. **在同一个 40 相机 px 窗上，模型与实拍符号相反。** 模型（保存相位，43 px 窗）预测 shaped/before＝**1.131**（即比 before 好 13%），实拍 40 相机 px 窗的**信号**比是 **0.600**（run1）/ **0.608**（run2）。这个比较只用窗内信号和，与背景底、曝光都无关，是本次最硬的失配证据。
3. **+9.7% 由曝光信号级完全解释，不是权重。** 名义曝光 0.05→0.08 ms 是 1.6×，实测峰值增益只有 **1.086×（before）/1.104×（shaped）**；把该增益套到 run1 帧的窗口信号上，run2 被预测到残差 **+0.72% / −0.05%**。跨轮差值是信号级，不是封装效率。
4. **settle 超时是 4/4 而不是 2/4。** run1 的 before/shaped 也在 `shape_shortloop_20261203.err.log` 里 `settled=False (timeout)`（7.20 s / 8.21 s），`retest_20261203.md` §5.1 的「上一轮无此告警」与日志不符。超时使采集帧相对最后一次探测漂移 **+2.4% / −3.7% / +3.6% / +10.1%**，是逐帧绝对量的精度上限，但不能解释 40 个百分点的保留率缺口。
5. **主要失配在模型前向，不在权重。** 冻结像差模型（`np.zeros`）的平相位前向把 **99.25%** 能量放进 688 px 窗、平场 FWHM 17 网格 px；实机平场在 40 相机 px 窗里只有 ~0.5（随背景底在 0.5–1.2 摆动）且带强光晕。模型 shaped 图案的 rms 半径 227–242 网格 px、43 px 窗内只有 0.47–0.57%，实机 shaped 是「紧凑核心＋宽光晕」（640 px 内窗能量 / 40 px 内窗能量＝1.93）。模型没有实机的光晕/像差残差，这是绝对量差 2–3× 的直接来源。

**硬门不变**：40×40 相机 px ROI EE。两轮 shaped 均低于 before（−0.003114 / −0.003356）；窗内信号 shaped<before 是稳健事实，ΔEE 的符号不依赖背景底取值。**不声称权重调整改善了封装能量。**

## 1. 两层口径：+32% 与 +9.7% 不是同一个量

| 量 | 数值 | 窗口 / 样本 | 来源 | 能当实机增益吗 |
|---|---|---|---|---|
| 模型内 +32% | 0.004456 → 0.005891（+32.2%） | 43 远场网格 px；离线 9 组扫描的 150 步/0.2·0.8 重建 | `budget_sweep_offline.json` | 不能 |
| 模型内、同一保存相位的 43 窗 | 0.004759 → 0.005381（+13.1%） | 43 px；run1/run2 的**实机施加相位** | `attribution.json` `model.runs` | 不能（仅模型内） |
| 模型内、150 步重优化的 43 窗 | 0.004759 → 0.006207（+30.4%） | 43 px | `reopt_metrics.json` | 不能 |
| 模型内、688 px 窗（loss 的目标箱） | 0.783547 → 0.854201（+9.0%）；重优化 +8.8% | 688 px | `attribution.json` | 不能 |
| 实机 raw EE（官方 40×40 门） | 0.005029 → 0.005518（+9.7%） | 40 相机 px；全帧能量做分母 | `retest/analysis.json` | **不能**（背景稀释，见 §3.3） |
| 实机 40 px 窗内信号（稳健） | 357 466 → 394 265（+10.3%） | 40 相机 px；只取窗内信号，不减全帧底 | 本次复算 §7 | 只能说明曝光更高 |

要点：

- `+32%` 是扫描表在 43 px 窗上的数，**不是** run2 实机施加的那组相位的模型值。run2 施加的是 `hw_phase_20261203_230621.npy`，它在 43 px 窗上的模型值是 **+13.1%**；同一配置两次重建在 43 px 相差 15%、在 688 px 相差 0.2%（上份文档同结论），说明 43 窗的 EE 对相位微差高度敏感，不能作为「模型预测」报出。
- **43 与 688 是同一个 `target_side` 的两个单位**：runbook 日志写 `target 40 camera px -> 43 model px`，dry-run 再写 `43 model px = 39.7 camera px`；而优化器把 `create_target_mask(...,43)` 的掩膜按 `far_field_size/region=16` 放大到 **688 网格 px** 当 loss 目标（`model_in_loop_shaping.py:1142-1148`）。43 被同时当作「远场像素（度量、日志换算）」和「瞳面网格像素（掩膜、再放大 16×）」。按代码自身的换算（0.923 相机 px/网格 px），688 网格 px＝**635 相机 px**，是实验 40 px 门的 **16 倍**，不是同宽。
- 实测支持上述换算，而非上份文档的「43≈2.48 相机 px」：模型平相位在 4096 网格上的 PSF FWHM＝**17 px**，与实机平场 FWHM **15.5–15.8 px** 对得上（1 网格 px≈0.92 相机 px）；且平相位在 43 px 窗的 EE＝**0.868**，若该窗只有 2.48 相机 px 则不可能装下 15.5 px 的平场斑。故 **43 网格 px≈39.7 相机 px**。详见 §6 勘误。

## 2. 同相位差分析：模型预测 vs 实拍

同一批相位（run1/run2 保存相位），三种口径并列。**唯一可比的量是「同一帧内 shaped/before 的窗内信号比」**，它与背景底和曝光都无关。

| 指标 | run1（0.4/0.6，0.05 ms） | run2（0.2/0.8，0.08 ms） |
|---|---|---|
| 实拍 40 px 窗内信号 shaped/before | **0.600** | **0.608** |
| 实拍 40 px 窗内信号（counts） | 595 818 → 357 466 | 648 895 → 394 265 |
| 实拍官方 raw EE（背景稀释） | 0.008144 → 0.005029 | 0.008874 → 0.005518 |
| 实拍 raw CV → 去底 CV（40 px 窗，本次复算） | 1.179→1.020 → 1.226→1.088 | 1.176→1.017 → 1.219→1.078 |
| 模型 43 px 窗 EE（保存相位） | 0.004759（flat 0.868） | 0.005381 |
| 模型 688 px 窗 EE（保存相位） | 0.784 | 0.854 |
| 模型 43 px 窗 shaped/before | **1.131** | — |
| 模型 688 px 窗 shaped/before | **1.090** | — |
| 模型 shaped 图案 rms 半径（网格 px，峰值锚点 §7） | 227 | 242 |
| 模型 shaped 在 43 px 窗内的能量占比（峰值锚点 §7） | 0.47% | 0.57% |

注：模型 43 px 窗的 EE 对锚点敏感（43 px 窗小）：几何中心锚点给 0.004759/0.005381，峰值锚点给 0.00466/0.00570，差 2–6%。§2 表的两行 EE 取几何中心锚点（与 `attribution.json`、reopt 同源），rms 与 43 px 占比取峰值锚点（§7 可复算）。

读法：

- **同一 40 相机 px 窗**上，模型说「提高 13%」，实拍是「降到 60%」。方向与幅度都相反，且与窗宽/像素换算的未决问题无关：无论取 43 窗（1.131）还是 688 窗（1.090），模型的 before→shaped 比都 >1，实拍 40 px 窗是 0.600。
- 实机两轮保留率 0.600 vs 0.608 只差 0.8 个百分点，处于 settle 漂移（§3.4）与单帧噪声之下，**不构成「0.2/0.8 比 0.4/0.6 略差」的结论**；能成立的只有「两轮都没有保留住窗口能量，且都没有比 before 好」。
- CV 的去底改善两轮分别是 −0.138 / −0.141，幅度一致；raw CV 改善主要由平底稀释贡献，不能单独当成功判据（硬门仍是 EE）。
- 模型 shaped 图案是半径 ~230 网格 px 的宽结构（43 px 窗内仅 0.5%），实机是「紧凑核心＋光晕」。模型的前向没有实机的光晕，因此模型 43 px 窗的 0.5% 与实机的 ~34%（S640/S40＝1.93 ⇒ 40 px 窗占 640 px 窗内能量的 1/(1+1.93)≈34%）根本不是同一物理量；把两者相减没有意义，能比较的只有上面的 before→shaped 比。

## 3. 候选原因分级

### 3.1 ① 冻结像差模型残差（defocus / Z5–Z11 / 散射光晕）— 有数据支撑（强），细则不可离线定论

| 证据 | 数值 |
|---|---|
| 模型平相位前向的窗口能量（688 px） | 0.9925（窗外仅 0.75%） |
| 实机平场同一物理宽度（40 相机 px）的窗内占比 | 0.534（背景底取四角 14.88 ADU）～0.59（底取 14.90），上限受底估计支配 |
| 实机光晕（与分母无关的窗比） | before：S640/S40＝1.354、S1280/S40＝1.613；shaped：1.926 / 2.383 |
| 模型 shaped 图案尺度 | rms 227–242 网格 px；EE@43＝0.5%，EE@688＝0.62–0.86 |
| 冻结像差实际取值 | `step_b` 用 `np.zeros(n_coefficients)`（`model_in_loop_shaping.py`）；`bench_geometry.json` 拟合的 bench offset 也为 0，但平场实测有 15.5 px 宽斑＋光晕 |

结论：模型前向**没有**实机的宽光晕与像差残差，对平场窗内能量高估约 1.5–1.7×，对绝对 EE 高估 2–3×（上份文档的 3.0× 用去底 0.327 算，偏大，见 §6）。**「残差存在」是可定论的**；「残差由哪一阶（离焦/彗差/散射/相机 PSF 翼）构成」离线不能拆——没有在焦面测得的 PSF 翼数据，`bench_geometry.json` 的 `calibration_notes` 也只给了 sweep 拟合（joint rel-RMS 4.6%、各模式 offset 0.000 rad）。

### 3.2 ② 口径 / 窗宽（far_field_size=4096 vs 实机 crop ROI；采样坐标）— 代码事实可定论，物理正确侧需上机

| 证据 | 数值 / 位置 |
|---|---|
| 同一 `target_side=43` 的两个用法 | 度量：`square_metrics_at_zero_order(pred, 43)`；loss：`create_target_mask(...,43)` 后 ×16 → 688 px（`model_in_loop_shaping.py:1142-1148`） |
| runbook 自身换算 | 日志 `target 40 camera px -> 43 model px`；dry-run `43 model px = 39.7 camera px`（`model_in_loop_hw_runbook.py:1768-1769`） |
| 实测换算佐证 | 模型平场 PSF FWHM 17 网格 px ↔ 实机 15.5–15.8 相机 px；平相位 43 px 窗 EE＝0.868 |
| 两个窗的模型 EE 差 | 同一相位 0.004759（43）vs 0.783547（688），相差 165× |
| `registration_*` | 本 shape 链路未出现（`grep -n registration_` 于 `model_in_loop_shaping.py` 与 runbook 均无命中）；本轮口径风险来自 `camera_px_per_model_px` 与 `far_field_size` 的采样标定，不是 registration |

结论：**代码内部不一致是可定论的**——同一数字 43 被用作 40 相机 px 的度量窗、又被当作瞳面掩膜再放大 16× 当 loss 箱。后果是「模型报的 EE」与「模型优化的目标」不是同一个物理盒，+32% 是前者的数、相位是按后者优化的。**哪一侧与实机 40 px 门真正同宽**离线不能定：需要一次光栅/单缝标定（固定相位、只改 `far_field_size` 256 vs 4096，比较图案物理宽度），属上机项。本报告不修改优化器代码。

### 3.3 ③ bias_counts / background 加性偏移 — 有数据支撑（强），可定论

| 证据 | 数值 |
|---|---|
| 帧背景底 | 四角均值 **14.78–14.88 ADU**；全帧中位数 15（整数化） |
| 全帧分母的可测精度 | 底从 14.88 变到 15.00（+0.12 ADU），r1 before 的 40 px 窗 EE 就从 0.53 变到 1.18；0.02 ADU 的底误差已让 EE 变动约 5 个百分点——**绝对 EE 不是可测量的量** |
| raw EE 与实际窗内占比 | raw 0.005，实际窗内占比 ~0.5（差 ~100×），因为分母含 ~7.5×10⁷ ADU 平底 |
| 跨轮 +9.7% | 窗内信号比 1.103，峰值增益 1.086/1.104；重投影残差 +0.72%/−0.05% |
| CV | raw 1.179→1.020，去底后 1.226→1.088；改善幅度两轮相同 |

结论：**可定论**。(a) raw EE（含官方 40×40 EE）的绝对值由全帧平底支配，不能跨轮/跨系统比较；(b) 同帧内 ΔEE 的符号只由窗内信号差决定，背景底在分子分母同量抵消，故「两轮 ΔEE<0」稳健；(c) 跨轮 +9.7% 是信号级（曝光），不是权重。**注意**：去背景后 EE「0.327」是「减 15 ADU 再截零」的约定值，截零噪声本身≈1.0×10⁶ counts，与真实束能量同量级，故该数没有绝对物理意义——本报告只用「窗比」和「窗内信号和」，不用去底 EE 的绝对值。

### 3.4 ④ settle 超时 — 有数据支撑（中），量化后不足以解释主失配

| 采集 | 日志 | 探测数 / 用时 | 探测峰值 → 保存帧峰值 |
|---|---|---|---|
| run1 before | `20:13:28.262` | 4 / 7.20 s | 2042 → 2091（+2.4%） |
| run1 shaped | `20:17:27.831` | 8 / 8.21 s | 1175 → 1131（−3.7%） |
| run2 before | `23:06:11.401` | 7 / 7.63 s | 2190 → 2269（+3.6%） |
| run2 shaped | `23:06:20.618` | 7 / 7.33 s | 1132 → 1247（**+10.1%**） |

判据未变：`settle_time_s(frac=0.10, run=3)`、`n_stable=3`、`min_wait_s=0.3`，runbook 默认 `--settle-s 0.5 --stable-tol 0.02 --max-wait-s 6.0`；四次都在 `max_wait_s` 之后仍判未稳（循环按探测计，7–8 次探测把用时推到 7–8 s）。**事实更正**：`retest_20261203.md` §5.1 写「上一轮无此告警」，但 `shape_shortloop_20261203.err.log` 里 run1 两次都是 `settled=False (timeout)`；实际是 **4/4** 超时。

注：保存帧是 `n_frames=4` 的平均、探测峰值是单帧，两者定义不同，上表比值只作漂移量级，不是严格的同一统计量。

结论：超时使单帧绝对量有最高 ~10% 的漂移误差（run2 shaped），因此 (a) 单帧绝对 EE 的精度只能到 ~10%；(b) 「run2 比 run1 略差 0.8 个百分点」在噪声之内；(c) 但它**不能**解释 1.13 vs 0.60 的方向反转，也不能解释两轮一致的 0.60 保留率——这是共模、且逐帧独立。**不放宽判据**；复测应提高 `--max-wait-s` / 降低 `--stable-tol`（§5）。

### 3.5 ⑤ 曝光混杂 — 有数据支撑（强），可定论

| 证据 | 数值 |
|---|---|
| 名义 | 0.05 vs 0.08 ms（1.6×），均低于 last safe 0.0800 ms（两轮上限探测 0.1048 / 0.1008 ms） |
| 实测峰值增益 | 1.086（before）/ 1.104（shaped），**不是 1.6×** |
| 重投影 | run1 帧 × 峰值增益 → 预测 run2 raw EE，残差 +0.72% / −0.05% |
| 曝光不变的量 | 40 px 窗内信号比（0.600 / 0.608）、去底 CV 改善 |

结论：**可定论**。名义曝光与实际信号不呈线性（1.6× vs 1.09×），说明采集管线的实际曝光/增益与设定值不等价，只能用实测峰值做信号级归一。跨轮 raw EE 的 +9.7% 是信号级；两轮的保留率与 CV 改善幅度在曝光归一后一致，权重没有带来可分辨的变化。

## 4. 结论与离线不可定论的项

**可以定论（有数据支撑）**

1. +32% 是模型内、43 px 窗、离线扫描重建相位的数；实机施加相位在 43 px 窗只有 +13.1%。**不能当实机增益，也不应作为「模型预测」引用。**
2. 同一 40 相机 px 窗上，模型 shaped/before＝1.131，实拍＝0.600/0.608；**模型预测改善，实拍是损失 40% 窗内能量**。这是本次失配的主证据，且与背景/曝光/窗宽换算无关。
3. 实机跨轮 +9.7% 由曝光信号级（1.086–1.104×）完全解释；权重项不需要参与。
4. 两轮 ΔEE<0 稳健（窗内信号 shaped<before）；硬门不通过。
5. 模型前向缺实机的光晕/像差残差（平场窗内能量 0.99 vs ~0.5，窗外/窗内比 0.008 vs ≥0.35），是绝对量差 1.5–3× 的来源。
6. 模型链内部有 16× 的单位混用（43 同时当远场 px 与瞳面 px），使「报出的 EE」与「loss 优化的箱」不是同一个物理盒。
7. settle 超时是 4/4，且带来最高 ~10% 的单帧漂移；不是 2/4，也不足以解释主失配。

**离线不能定论（需 A/B 复测或上机）**

| 项 | 为什么 | 需要的动作 |
|---|---|---|
| 模型光晕缺口的物理构成 | 无在焦面 PSF 翼/散射数据；`bench_geometry` 只给 sweep 拟合 | 焦面 PSF 翼测量、暗场、或在 `bench_geometry.json` 加 PSF 翼模型 |
| 43 vs 688 哪侧是实机口径 | 需要相位→面板→焦面的物理尺度基准 | 固定相位、只改 `far_field_size`（256/4096）比较图案宽度；或用已知光栅重标 |
| 两轮保留率 0.600 vs 0.608 是否有意义 | 差值在 settle 漂移（±10%）与单帧噪声内 | settle 达标后同曝光 A/B，≥20 帧平均 |
| 权重在实机是否完全无效 | 单次 A/B、单帧、两种曝光；效应量 < 噪声 | 同曝光、settle 达标、多帧的 A/B（§5） |
| 去背景 EE 的绝对水平 | 全帧分母对底估计 0.02 ADU 的误差就翻倍 | 暗场同曝光 ≥20 帧，逐帧估计底与噪声 |

## 5. 回退建议与 A/B 复测待办

**回退条件（沿用 `retest_20261203.md:128`）**：若 A/B 复测确认权重无效，回退 CLI 默认 `w_uniformity=0.4 / w_efficiency=0.6`（源码默认本就未改，`model_in_loop_shaping.py:351-352`；只需撤销 run2 的 CLI 调参），并把本轮负面结果保留为决策依据。

**当前状态**：本轮证据已足以判定「0.2/0.8 在实机没有带来可分辨的改善」——保留率方向相反、幅度在噪声内、跨轮增益由曝光解释。**但「完全无效」仍需同曝光 A/B 才能写死**，因为两轮还夹着曝光与 settle 两个混杂。

**A/B 复测待办（不改判据定义，只改等待参数）**

1. **settle 达标**：`--max-wait-s 15.0`（或 12.0）＋ `--stable-tol 0.01`；**不改** `frac=0.10 / run=3 / min_wait_s=0.3 / n_stable=3`。验收：日志零条 `settled=False (timeout)`。
2. **两轮同曝光**：均 0.08 ms（last safe），并在产物里同时记录实测峰值/窗内信号，不只记名义曝光——本轮的 1.6× 名义只兑现 1.09× 实测。
3. **暗场同曝光 ≥20 帧**：用于逐帧估计背景底与噪声，把绝对量从「全帧分母」转到「窗内信号＋窗比」。
4. **判据**：仍是 40×40 相机 px ROI；比较 `S40_shaped/S40_before`（曝光不变）与同分母 ΔEE 的符号，不看 raw EE 绝对值。
5. **口径判别（可选、需上机）**：固定一组相位，只把 `far_field_size` 在 256/4096 间切换，量同一图案的物理宽度与像素宽度之比；这决定 `target_side` 的 43 属于瞳面 px 还是远场 px，也决定 loss 的 ×16 放大是否正确。

## 6. 对 `attribution_20261204.md` 的勘误

| 位置 | 原文 | 本次实测/代码证据 | 更正 |
|---|---|---|---|
| §1 表（两窗口） | 「43（4096 网格）折合 2.48 相机 px」 | 模型平场 PSF FWHM 17 网格 px ↔ 实机 15.5–15.8 相机 px；平相位 43 px 窗 EE＝0.868；runbook 日志 `43 model px = 39.7 camera px` | **43 网格 px≈39.7 相机 px**，与 40 px 门同宽；2.48 是把 4096 网格当成比相机细 16× 推出来的，与平场 PSF 不符 |
| §1 表 | 「688 与实验 40×40 ROI 物理同宽」 | 同上换算：688 网格 px≈635 相机 px | 688 是 40 px 门的 **16 倍**；它是 loss 的目标箱，不是实验门 |
| §2 表 / §3.1 | 「+32% 出自 2.48 相机 px 的窗口」 | 43 窗即 40 相机 px 门；不可复现的原因是相位按 688 px 箱优化 | 结论「不要把 +32% 当实机增益」**仍然成立**，但机理改为「同一个 43 被度量与 loss 两种单位混用」，不是「窗口太小」 |
| §1 表 | 硬件帧「4096²」 | `np.load` 形状 **(1944, 2592)** | 硬件帧是 1944×2592；4096 只是模型远场网格 |
| §2 表 / 摘要 3 | 「去背景后 before EE 0.008→0.33，模型/实验差 3.0×」 | 去底「减 15 ADU 再截零」的值被截零噪声支配（噪声项≈1.0×10⁶ counts，与束能量同量级）；底取 14.88 时 r1 before 为 0.534，取 14.90 时为 0.590，取 15.0 时为 1.18 | 0.327 不是可比的绝对量；用「窗比」替代，模型/实验平场差按窗比是 **1.5–1.7×**，不是 3.0× |

勘误不改变上份文档的最终建议（不把 +32% 当实机增益、硬门不通过），只更正窗口换算与去底 EE 的用法。

## 7. 复算命令与产物

全部为只读复算，不写新采集、不碰设备。运行目录 `D:\Projects\TIFO\AO-shaping`。

```powershell
# 1) 两轮硬件帧：逐帧背景底（四角均值）、40 px 窗内信号、窗比、CV
@'
import numpy as np
files={"r1_before":"hw_before_20261203_201728","r1_shaped":"hw_shaped_20261203_201728",
       "r2_before":"hw_before_20261203_230621","r2_shaped":"hw_shaped_20261203_230621"}
S={}
for k,s in files.items():
    f=np.load(f"data/model_in_loop_hw/{s}.npy").astype(np.float64)
    b=np.concatenate([f[:200,:200].ravel(),f[:200,-200:].ravel(),
                      f[-200:,:200].ravel(),f[-200:,-200:].ravel()]).mean()
    cy,cx=np.unravel_index(np.argmax(f),f.shape)
    w=f[cy-20:cy+20,cx-20:cx+20]; sub=(w-b).ravel()
    S[k]=float(w.sum()-b*w.size)
    print(k,"shape",f.shape,"pedestal %.4f"%b,"peak",float(f.max()),
          "S40",int(S[k]),"CV_raw %.4f"%(w.std()/w.mean()),
          "CV_sub %.4f"%(sub.std()/sub.mean()))
print("retention r1",round(S["r1_shaped"]/S["r1_before"],4),
      "r2",round(S["r2_shaped"]/S["r2_before"],4),
      "S40 r2/r1 shaped",round(S["r2_shaped"]/S["r1_shaped"],4))
'@ | .venv\Scripts\python.exe -
# 退出码 0；输出：shape (1944, 2592)，pedestal 14.78–14.88，S40 595818/357466/648895/394265，
# retention 0.6000 / 0.6076，S40 r2/r1 shaped 1.1029

# 2) 模型同相位：平场 PSF/EE 与 shaped 图案尺度（只读 bench_geometry.json 与两轮相位）
@'
import sys; sys.path.insert(0,"src")
import numpy as np
from ao_shaping.optimizer.wfless.model_in_loop_shaping import BenchGeometry
from ao_shaping.algorithm.signal_processing.zernike_coefficient_optimizer import ZernikeCoefficientOptimizer
from ao_shaping.tools.kernels.bench_kernels import gaussian_grid
geo=BenchGeometry.from_json_text(open("data/model_in_loop_hw/bench_geometry.json").read())
opt=ZernikeCoefficientOptimizer(n_orders=6,region=geo.region,dtype="float64",device="cpu",seed=0,
                                far_field_size=geo.far_field_size)
amp=gaussian_grid(geo.region, geo.beam_waist_panel_px*geo.region/(2*geo.panel_disc_radius))
def ee(A,s,c): y0=max(0,c[0]-s//2); x0=max(0,c[1]-s//2); return float(A[y0:y0+s,x0:x0+s].sum()/A.sum())
def rms(A,c):
    y0,y1=max(0,c[0]-300),min(A.shape[0],c[0]+300); x0,x1=max(0,c[1]-300),min(A.shape[1],c[1]+300)
    sub=A[y0:y1,x0:x1]; yy,xx=np.mgrid[y0:y1,x0:x1]
    return float(np.sqrt((sub*((yy-c[0])**2+(xx-c[1])**2)).sum()/sub.sum()))
for label,ph in (("flat",np.zeros((geo.region,geo.region))),
                 ("r1",np.load("data/model_in_loop_hw/hw_phase_20261203_201728.npy")),
                 ("r2",np.load("data/model_in_loop_hw/hw_phase_20261203_230621.npy"))):
    A=np.asarray(opt.forward_intensity(np.zeros(opt.n_coefficients),ph,amp),dtype=np.float64)
    cy,cx=np.unravel_index(np.argmax(A),A.shape); h=A.max()/2
    idx=np.where(A[cy,:]>=h)[0]; rowh=int(idx.max()-idx.min()+1)
    print(label,"FWHM_row",rowh,"rms %.1f"%rms(A,(cy,cx)),
          "EE43 %.5f"%ee(A,43,(cy,cx)),"EE172 %.4f"%ee(A,172,(cy,cx)),
          "EE344 %.4f"%ee(A,344,(cy,cx)),"EE688 %.4f"%ee(A,688,(cy,cx)))
'@ | .venv\Scripts\python.exe -
# 退出码 0；输出 flat FWHM_row 17 / rms 31 / EE43 0.87056 / EE688 0.99254
#   r1 rms 227.3 / EE43 0.00466；r2 rms 241.8 / EE43 0.00570（与 attribution.json 的 0.004759/0.005381 同源，差异来自质心 vs 几何中心锚点）

# 3) 既有同相位差归因（读缓存，不重优化；机读结果 attribution.json）
.venv\Scripts\python.exe -X utf8 scripts/slm/attrib_ee_mismatch_20261204.py
# 退出码 0；打印 40×40 硬门、背景、模型双窗、曝光重投影、settle 计数
```

产物：本报告为唯一新增文件；机读结果沿用 `data/debug/attrib_ee_mismatch_20261204/attribution.json`（`.gitignore` 第 38 行排除 `data/debug/*`，不入库）。本次没有新增 NPY、没有运行任何硬件脚本。
