# 闭环整形算法建议离线评估与测量口径修正报告

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/closed_loop_algorithm_offline_evidence_20261208.py`](../../../scripts/slm/closed_loop_algorithm_offline_evidence_20261208.py)
> **复现命令**: `python scripts/slm/closed_loop_algorithm_offline_evidence_20261208.py --out report/shape_trials/closed_loop_algorithm_offline_20261208T113203Z/evidence.json`
> **运行环境**: 离线，不占 SLM / CCD / 激光；只读既有采集帧（run8 r3、G1）
> **说明**: 闭环整形算法 12 项离线建议逐条裁定（采纳 2、部分采纳 2、拒绝 4、缓行 4），只落地 3 项有设备证据的测量口径修正：F2 饱和占比改在 binning 前原生帧统计（2x2 均值把单饱和像素稀释到阈值 25%，旧口径 sat_ratio=0.0 漏报，新口径 1/256）；F3 自动曝光目标由 MONO8 换算到生效满量程（MONO12 下原只推到 200/4095=4.9%，修正后目标 raw counts 3211.76）；F4 门禁质心扣中值背景 + 半高加权（12-bit 帧中值 14/4095 使旧质心落到取景框中心、真实 1 px 平移只读出 0.0136 px，稀释约 73 倍，修正后 0.99 px）。F1（binning 触发条件）前提不成立已完整撤回。冻结门禁阈值未动；E1/E2/E3 与 G1 的漂移由 ABBA 脚本自算质心，历史判定不受影响。F4 源码已被另一车道提交 9072659e 一并带入 HEAD（提交信息未提及），对应测试仍未跟踪。证据脚本初版位于被 .gitignore 的 scripts/dev/，已由 lead 移到 scripts/slm/，移动后重跑 evidence.json 逐字段一致。报告页面: http://127.0.0.1:3425/a/4bvucbd6g2joaqcydivlev46yy/
<!-- provenance:end -->

**日期**：2026-12-08（UTC 20261208T113203Z）
**范围**：`src/ao_shaping/gui/ccd/beam_quality/`（测量层）+ `src/ao_shaping/gui/slm/closed_loop_shaping.py`（门禁质心一处，理由见 §4.3）
**性质**：全离线。本轮**未打开 SLM / CCD / 激光**，**未提交、未推送**，未改动任何冻结门禁阈值，未改动原始数据与历史报告。
**待裁定来源**：`docs/dev/beam_quality_algorithm_analysis_20261208.md` §四/§五 的 12 项优化点与建议。

---

## 摘要

对 12 项建议逐条给出「采纳 / 拒绝 / 缓行」及证据来源，并只在**有设备证据**或**属纯量纲/口径/异常路径正确性**的条目上动手。最终落地 3 项修正（F2 饱和统计口径、F3 自动曝光目标量纲、F4 门禁质心背景与半高权重），另有 1 项在实施前被实测证据推翻并**撤回**（F1 binning 触发条件），4 项属于模型响应或特征范畴被拒绝，5 项缓行。

关键实测结论（全部离线读取历史采集，脚本见 §8）：

- 2026-12-08 run8 复采的 12-bit 原生帧：中值暗偏置 **14.0 / 4095**，峰值 **2182**，光斑高于偏置的能量只占全帧 **4.4%**。
- 该帧上**修正前**的门禁质心是全幅强度加权 → 得到**取景框中心** `(647.19, 486.00)`；真实光斑在 `(615.13, 551.79)`，绝对偏差 **约 −32.1 px（x）/ +65.8 px（y）**。
- 修正前对真实 1 px 平移的读出量 **0.0136 px（x）/ 0.0053 px（y）**，即 `max_centroid_jump_px` 实际被稀释约 **73 倍**（x 向）；修正后同一组帧读出 **0.990 px（x）/ 0.488 px（y）**。
- G1（8-bit、中值 0）两套口径的绝对质心仍有 `(−17.32, +47.69)` 的差异 → 门禁质心**不是**跨数据集可比的物理量，只是跳变判据（见 §4.3 风险）。

---

## 1. 范围与硬约束

| 约束 | 本轮执行情况 |
|---|---|
| 冻结门禁阈值一律不动 | 未动。β∈[0.75,1.25]、余弦 ≥0.8、diff_snr ≥6、参考漂移 ≤1 px（全幅单位）、饱和=0、双块一致性、指纹位等、就绪判定，均只读引用 |
| E1/E2/E3 是模型响应问题 | 仅写根因记录（§5），**未**通过改测量层"修好" |
| 允许实施范围 | 漂移/背景补偿（有正向证据）、量纲与坐标尺度换算错误、信号处理与异常路径正确性 |
| 优先 `beam_quality/` | 3 项修正中 2 项在 `beam_quality/`；1 项必须进入 `gui/slm/closed_loop_shaping.py`（门禁质心在控制链内），理由见 §4.3 |
| 原始数据只读 | 仅 `np.load` 读取 `data/capture/**`，未写入 |
| 测试范围 | 只跑指定测试文件，未跑全量 pytest |

---

## 2. 12 项建议逐条裁定

| # | 建议（原文位置） | 裁定 | 证据来源 | 预期可验证效果 |
|---|---|---|---|---|
| 1 | `target_field()` 形状族扩展 + 中心/半宽自动估计（§4.1） | **缓行** | 特征增强，需上机验证中心自动估计的精度 | 新形状族的远场 CV 与模板余弦；本轮不动 |
| 2 | `analysis_grid()` span 自适应、与质心联动（§4.1） | **缓行** | 网格 span 开跑锁定是既有契约；自适应会改变冻结门禁的比对窗口 | 需重采 ABBA 才能判定 |
| 3 | `pattern_specs` / `pattern_controls` 统一入口（§4.1） | **缓行** | 结构性重构，离线无法证明行为不变 | 需回归测试 + 上机形状一致 |
| 4 | `refine_phase()` 步长调度/多起点/候选策略（§4.2） | **拒绝**（模型响应） | 离线 replay：`FrozenDefocusForward` 在 `pilot_multishape_20261128_4shapes` 上 `target_pearson` 排序一致性仅 9/28（低于随机），模型空间 EE_ROI 0.10–0.13 vs 实测 0.26–0.32 | 属前向模型精度问题；另：该模块已有另一车道的 warm-start 改动，本轮不叠加 |
| 5 | `ClosedLoopConfig` 参数暴露面扩展（§4.2） | **缓行** | 与 #4 同属优化器范畴，且另一车道正在改该文件 | 页面积压测试 + 上机收敛步数 |
| 6 | `check_frame()` 质心跳动门禁 → 漂移补偿 / 软门（§4.3） | **部分采纳** | **F4**：run8 实测稀释 73 倍（§4.3）。漂移补偿本身缓行 | 1 px 平移在门禁质心上读出 0.99 px（修正前 0.014 px） |
| 7 | 两套质心口径未统一，`_centroid()` 与四法定心对齐（§4.3） | **部分采纳** | F4 已把门禁质心改为**扣背景 + 半高加权**，与包围椭圆的半高阈值同口径 | 与 `utils.image.centroid` 完全对齐仍需上机 A/B（§6 V2） |
| 8 | `transfer_progress` / `verdict_lines` ABBA 口径同步（§4.3） | **缓行** | 闭环侧尚无 ABBA，无配对数据可同步 | 需闭环 ABBA 采集 |
| 9 | `compare_to_target()` 接受判据合成权重 / 偏置鲁棒性（§4.4） | **拒绝**（模型响应） | E2 余弦 0.62–0.74、E3 余弦 0.07–0.26 普遍 <0.8：目标相位预测与实测远场不符，改测量权重只是掩盖 | 冻结门禁不动 |
| 10 | 能量守恒 / 0 级占比口径（§4.4） | **拒绝** | `ao-diffraction-efficiency` skill 明确三种分母**不可互换**；改写会破坏既有口径一致性 | 冻结 |
| 11 | `OnlineTransferAdapter` 样本策略（`register_rejected_samples`）（§4.4） | **拒绝**（本轮） | 拒绝样本回灌存在数据泄漏风险，离线无法归因 | 需上机对照 |
| 12 | 曝光策略口径一致（自动曝光目标量纲）（§4.4/§五） | **采纳** | **F3**：目标按 MONO8 录入却在 `frame_statistic` 的 raw counts 上比较，MONO12 下只能推到满量程的 **4.9%** | 见 §4.2 |

另有 2 项**不在 12 条内**、由本次核查新增的条目：

| 项 | 裁定 | 说明 |
|---|---|---|
| F1 binning 触发条件（边长 vs 像素面积） | **撤回**（前提不成立） | 见 §5.1 |
| F2 饱和占比在 binning 后统计 | **采纳** | 见 §4.1 |

---

## 3. 改动清单

| 文件 | +/- 行 | 归属 |
|---|---|---|
| `src/ao_shaping/gui/ccd/beam_quality/analyzer.py` | +17 / −3 | F2 |
| `src/ao_shaping/gui/ccd/beam_quality/app.py` | +19 / −4 | F2 + F3 |
| `src/ao_shaping/gui/ccd/beam_quality/exposure_control.py` | +22 / −1 | F3 |
| `src/ao_shaping/gui/slm/closed_loop_shaping.py` | `_centroid` 函数体 +26 / −5（本车道部分） | F4 |
| `tests/ao_shaping/gui/ccd/test_beam_quality.py` | +77 / −0 | F2 + F3 测试 |
| `tests/ao_shaping/gui/slm/test_closed_loop_centroid_background.py` | 新增 53 行 | F4 测试 |
| `scripts/dev/closed_loop_algorithm_offline_evidence_20261208.py` | 新增 140 行 | 证据复现脚本 |
| `report/shape_trials/closed_loop_algorithm_offline_20261208T113203Z/evidence.json` | 新增 63 行 | 证据数据 |

> **重要**：`closed_loop_shaping.py` 的 F4 改动（`_centroid`）**已被另一车道的提交 `9072659e`（2026-12-08 19:50:59，`feat(slm): 闭环热启动复用最优相位并接入参考环能量口径`）一并提交进 HEAD**。该提交的意图是热启动/参考环能量口径，提交信息未提及门禁质心；共工作树下本车道的未暂存改动被他车道的 `git commit` 带走。`git diff --numstat -- src/ao_shaping/gui/slm/closed_loop_shaping.py` 当前**为空**（工作树 == HEAD），代码未丢失、未被改写，但**需要用户确认是否要补一笔说明性提交**。对应测试文件 `tests/ao_shaping/gui/slm/test_closed_loop_centroid_background.py` 当时**未**被该提交带走，仍是未跟踪状态。

> 另：`closed_loop_shaping.py` 与 `tests/ao_shaping/gui/slm/test_closed_loop_shaping.py` 同时含**另一车道**的 warm-start 改动（`warm_start` 配置项、`closed_loop_warm_start.py`），不属于本报告。上表只统计 `_centroid` 函数体的行数差。

---

## 4. 已落地修正与证据链

### 4.1 F2 — 饱和占比必须在 binning 之前的原生帧上统计

**问题**：`app._analyze` 对 >1080p 的帧先做 `bin_2x2`（4 像素**均值**合并），再把合并后的帧交给 `analyze_frame` 统计饱和占比。均值合并会把**单个真实饱和像素**与 3 个背景像素平均到阈值以下，使冻结门禁「饱和 = 0 px」假通过。

**证据**（`evidence.json` → `F2_native_saturation`）：

| 量 | 值 |
|---|---|
| 原生帧饱和像素数（16×16 上 1 个 = 4095） | 1 |
| `bin_2x2` 后该处最大值 | 1023.75（阈值 4095 的 25%） |
| 由合并帧统计的 `sat_ratio` | **0.0**（漏报） |
| 传入原生帧后的 `sat_ratio` | **0.00390625**（= 1/256，正确） |

**实现**：`analyze_frame(..., saturation_img=...)` 新增参数；`app._analyze` 传入合并前的 `np.asarray(img)`。默认 `None` 时 `sat_arr is arr`，行为与旧版位等；`bin_2x2` docstring 与模块 docstring 记录该陷阱。

**可验证效果**：任何 >1080p 帧上，若原生帧存在饱和像素而合并后帧峰值已低于满量程，`sat_ratio` 由 0.0 变为 > 0。

### 4.2 F3 — 自动曝光目标灰度的量纲换算

**问题**：目标值在界面上按 MONO8（0–255）录入（`app.py` 取值范围 1.0–255.0、`DEFAULT_TARGETS` 为 200/128/100），却在 `frame_statistic` 给出的 **raw sensor counts** 上直接比较。对 12-bit 相机（满量程 4095），闭环只能把画面推到 **200/4095 = 4.9%** 相对亮度就"收敛"。

**证据**（`evidence.json` → `F3_mono8_target_conversion`）：

| 量 | 值 |
|---|---|
| 目标（MONO8） | 200.0 |
| 8-bit 帧的目标 raw counts | 200.0（行为不变） |
| 12-bit 帧的目标 raw counts | **3211.76** |
| 修正后相对满量程 | **0.7843**（= 200/255） |
| 未修正的相对满量程 | **0.04884** |

**实现**：`exposure_control.target_counts(target_mono8, full_scale)` + `MONO8_FULL_SCALE = 255.0`；`app._on_auto_exposure_tick` 用 `full_scale(frame, camera)` 换算后再比较；提示文本改为 `目标 X/full_scale`；输入框 tooltip 明确量纲。满量程读不出（`ValueError`）时**本周期不动相机**，等下一帧（异常路径修正，不吞掉闭环定时器）。

**可验证效果**：8-bit 数据上 `target_counts(200, 255) == 200.0`（位等）；12-bit 数据上目标 raw counts = 3211.76。

### 4.3 F4 — 门禁质心：扣背景 + 半高加权（触及控制链，理由在此）

**为什么必须进 `gui/slm/`**：`_centroid` 被 `check_frame` 调用，`check_frame` 是闭环每一轮的硬门禁，不在 `beam_quality/` 内。测量层（beam_quality）没有该判据，改测量层无法影响门禁。这是本轮唯一越过优先目录的改动。

**问题**：旧实现是全幅强度加权质心。高动态相机帧带**常值暗偏置**，全幅加权得到的是**取景框中心**而不是光斑中心；且光斑能量被暗偏置淹没后，真实位移在读出量上被极大稀释。

**证据**（`evidence.json` → `F4_gate_centroid_background`，数据为 `data/capture/run8_e1e2e3_deviceverify_r3_20261208/sample_0000.npz` 的 12-bit 原生帧）：

| 量 | 值 |
|---|---|
| 帧中值（暗偏置） | **14.0** / 4095 |
| 帧峰值 | **2182** |
| 光斑高于偏置的能量占全帧 | **0.0439（4.4%）** |
| 修正前质心 | (647.19, 486.00) ← 取景框中心 |
| 修正后质心 | **(615.13, 551.79)** ← 光斑位置 |
| 绝对偏差 | −32.06 px（x）/ +65.79 px（y） |
| 对真实 1 px 平移的读出（修正前） | **0.0136 px（x）/ 0.0053 px（y）** |
| 对真实 1 px 平移的读出（修正后） | **0.9900 px（x）/ 0.4878 px（y）** |
| x 向稀释倍数 | **约 73×** |
| 修正后多帧质心标准差 | (0.127, 0.519) px（噪声水平） |

**口径影响（重要，如实记录）**：G1（8-bit、中值 0）上两套口径的**绝对**质心差 `(−17.32, +47.69)`。这意味着门禁质心**不是一个跨数据集可比的物理量**，它只是"光斑是否还在原处"的跳变判据。历史 G1 的 `drift_px = 1.0` 与 E1/E2/E3 的参考漂移数字由 `scripts/slm/direction_amplitude_abba_analysis_20261201.py` 的 `reference_drift`（自带质心）算出，**不调用** `_centroid`，因此**冻结的历史判定不受本次改动影响**（已用 grep 确认 `_centroid` 无外部导入方，爆炸半径限于本模块内的 `check_frame`）。

**实现**：`CENTROID_BACKGROUND_STRIDE = 4`（常值暗偏置用 4 px 步进中值，1.26 MP 帧上比全幅中值快约一个量级）、`CENTROID_LEVEL_RATIO = 0.5`（半高，与包围椭圆阈值同口径）；权重为 `max(强度 − (背景 + 0.5×(峰值−背景)), 0)`。无光斑（`total ≤ 0` 或非有限）时返回 `None`，保持 `check_frame` 原有的跳过语义。

**风险与后续**：y 向读出 0.488 px 说明**光斑不是各向同性的圆形**（y 向更弥散），半高权重在 y 向覆盖更少能量。这会**收紧**跳变门禁的有效灵敏度（1 px 物理位移在 y 向读出 0.49 px，仍远低于 40 px 硬门，故不会造成误停）。是否要在 y 向改用别的阈值，需上机 A/B（§6 V2）。

---

## 5. 撤回项与拒绝项

### 5.1 撤回 F1：「binning 触发条件应改用像素面积」—— 前提不成立

原假设：G1 采集帧 972×1296（1.26 MP）因竖边 1296 > 1080 被无谓 2×2 binning，白丢一半空间分辨率。

**核查结果**：`evidence.json` → `F1_g1_binning_trigger` 中 `edge_rule_would_bin = false`。实际规则是 `shape[0] > ANALYSIS_MAX_HEIGHT(1080) or shape[1] > ANALYSIS_MAX_WIDTH(1920)`；972 与 1296 **两个方向都未超限**，旧规则**本来就不 binning**。

**处置**：已完整回退 F1 的全部改动（`ANALYSIS_MAX_PIXELS` / `needs_2x2_binning` / 相关测试与界面文案），`app.py` 恢复 `ANALYSIS_MAX_WIDTH/HEIGHT` 与边长判定。**不提交一个前提不成立的"修正"**。

### 5.2 拒绝：`analyze_frame(full_scale=None)` 从 dtype 推断满量程

dtype 猜测（uint16 → 65535）对 12-bit 传感器是错的（真值 4095）。保持显式 `full_scale` 参数、缺省回退 255.0 的既有兼容行为。

### 5.3 口径注记（不改判定）：G1 的 `ee_40x40`

`ee_40x40` 在**已 binning 的 972×1296 帧**上取 40×40 盒 → 对应全幅 **80×80 像素**。before/shaped 两臂用同一盒、同一口径，因此 −2.52% 的相对比较**内部自洽**，冻结判定维持不变。此处仅补记口径说明，不重定阈值。

### 5.4 拒绝项汇总（模型响应 / 特征范畴）

#4、#5、#9、#11（见 §2）：E1 的 β 2.1–2.6 超上界、E2/E3 的模板失配，根因是**目标相位预测与实测远场不符**，属模型侧；本轮只写根因记录，不改测量层去"修好"它们。

---

## 6. 上机验证规范（本轮**不执行**）

| 编号 | 验证项 | 判据 | 前置 |
|---|---|---|---|
| V1 | F2 饱和口径 | 12-bit 相机取一帧**含饱和像素**的画面，`sat_ratio > 0` 且数值 = 原生帧饱和像素数 / 原生像素数；同帧在旧口径下应漏报 | 需 >1080p 帧才触发 binning 分支 |
| V2 | F4 门禁质心 | 用已知的 1 px 级机械位移（或 SLM 小相位）制造漂移，记录 `check_frame` 的质心跳动；应读出 ≈1 px 而非 ≈0.014 px；并核对 y 向读出比例是否与 §4.3 一致 | 需要 SLM + CCD 占用 |
| V3 | F3 自动曝光 | MONO12 相机上把目标灰度设为 200，收敛后画面相对亮度应 ≈ 78% 满量程（而非 4.9%） | 需 CCD 占用 |
| V4 | 门禁灵敏度回归 | 在 y 向读出 0.488 px 的实测基础上，评估 `max_centroid_jump_px` 是否仍有余量；**不得**为此放宽阈值 | 需采集一轮闭环 |

**冻结门禁阈值一律不动**：V1–V4 只验证"口径是否正确"，不验证"阈值是否合适"。

---

## 7. 未实现项清单

| 项 | 原因 |
|---|---|
| #1 形状族扩展 | 特征增强，离线无法证明效果，需上机 |
| #2 span 自适应 | 会改变冻结门禁的比对窗口，需重采 ABBA |
| #3 规格/控件统一入口 | 结构性重构，离线无法证明行为不变 |
| #4 相位优化器策略 | 模型响应问题；且文件正被另一车道改动 |
| #5 配置参数暴露面 | 同上 |
| #6 漂移补偿（ABBA 化闭环） | 闭环侧无配对数据 |
| #8 ABBA 口径同步 | 闭环侧尚无 ABBA |
| #9 接受判据权重 | 模型响应问题 |
| #10 能量/0 级口径 | 三种分母不可互换，skill 明确禁止 |
| #11 拒绝样本回灌 | 数据泄漏风险，离线无法归因 |
| #7 完全对齐四法定心 | 部分采纳（F4 半高口径）；完全对齐需上机 A/B |

---

## 8. 复现方式

**生成脚本**：`scripts/slm/closed_loop_algorithm_offline_evidence_20261208.py`（只读读取历史采集，不接设备）

**复现命令**（PowerShell，工作目录 `D:\Projects\TIFO\AO-shaping`）：

```powershell
$env:AO_SKIP_CUBLAS_PRELOAD='1'
.venv\Scripts\python.exe scripts/slm/closed_loop_algorithm_offline_evidence_20261208.py `
    --out report/shape_trials/closed_loop_algorithm_offline_20261208T113203Z/evidence.json
```

**读取的历史采集（只读）**：
- `data/capture/run8_e1e2e3_deviceverify_r3_20261208/sample_0000.npz`（12-bit 原生帧，F2/F4 证据）
- `data/capture/closed_loop_shaping_ab_20261207_g1/frames.npz`（8-bit，F1 前提核查与 F4 零偏置对照）

**脚本存放位置**：初版落在 `scripts/dev/`（被 `.gitignore` 的 `scripts/dev**` 忽略、不可复现），已由 lead 移到 `scripts/slm/`；移动后原路径重跑，`evidence.json` 逐字段一致（1668 B，无时间戳字段），该脚本无外部路径依赖（`ROOT` 仍为仓库根）。

**测试命令**：

```powershell
$env:AO_SKIP_CUBLAS_PRELOAD='1'
.venv\Scripts\python.exe -m pytest tests/ao_shaping/gui/ccd/test_beam_quality.py `
    tests/ao_shaping/gui/slm/test_closed_loop_centroid_background.py -q --import-mode=importlib
```

---

## 9. 验证证据

| 命令 | 退出码 | 结果 |
|---|---|---|
| `pytest tests/ao_shaping/gui/ccd/test_beam_quality.py tests/ao_shaping/gui/slm/test_closed_loop_centroid_background.py -q --import-mode=importlib` | 0 / −1073740791（见注） | **50 passed**（多次重复均 50 passed） |
| `pytest tests/ao_shaping/gui/ccd/test_beam_quality.py -q --import-mode=importlib` | 0 / −1073740791（见注） | **46 passed**（连续 4 次均 46 passed） |
| `pytest tests/ao_shaping/gui/slm/test_closed_loop_centroid_background.py -q --import-mode=importlib` | **0** | **4 passed in 2.26s** |
| `pytest tests/ao_shaping/gui/ccd/test_beam_quality_shell.py -q --import-mode=importlib` | **0** | **16 passed in 3.97s** |
| `ruff check`（4 个源文件 + 2 个测试文件 + 证据脚本，共 7 个） | **0** | All checks passed! |
| `ruff check --select RUF100`（3 个新文件） | **0** | All checks passed! |
| `py_compile`（上述 7 个文件） | **0** | 无输出 |
| BOM 检查（3 个新文件） | **0** | 全部 `no-BOM` |

**注（如实记录，已排除为本轮改动所致）**：上述两条命令的进程**退出阶段**在本机不稳定返回 `-1073740791`（0xC0000139，STATUS_ENTRYPOINT_NOT_FOUND，DLL 卸载顺序问题），**发生在所有测试通过之后**，测试计数每次都是全绿。已做基线隔离：把该测试文件恢复为 **HEAD 原始版本**另存后运行同一命令——

```powershell
.venv\Scripts\python.exe -c "import subprocess; subprocess.run(['git','show','HEAD:tests/ao_shaping/gui/ccd/test_beam_quality.py'],stdout=open('tests/ao_shaping/gui/ccd/test_beam_quality_head_baseline.py','wb'),check=True)"
.venv\Scripts\python.exe -m pytest tests/ao_shaping/gui/ccd/test_beam_quality_head_baseline.py -q --import-mode=importlib
```

基线同样复现（整文件 3 次中 2 次为 −1073740791，`-k trend` 稳定复现），且该基线运行的是 **HEAD 测试代码 + 本轮已改动的源文件**。故该退出码属**先于本次改动存在的环境问题**，与本轮改动无关；本车道新增的 4 个测试单独运行退出码为 **0**。临时基线文件已删除。

---

## 10. 结论

1. 12 项建议中：**采纳 2 项**（#6 部分、#12）、**部分采纳 2 项**（#7、#6 的另一半）、**拒绝 4 项**（#4/#5/#9/#11）、**缓行 4 项**（#1/#2/#3/#8）。
2. 落地 3 项有设备证据的修正：**F2 饱和统计口径**、**F3 自动曝光量纲**、**F4 门禁质心背景与半高权重**；撤回 1 项前提不成立的 **F1**。
3. 冻结门禁阈值、原始数据、历史报告均未改动；本轮改动未触碰 `scripts/_common/provenance.py`（本报告的溯源登记由 lead 统一补入）。
4. 最有价值的单条实测结论：12-bit 帧的暗偏置使门禁质心**稀释约 73 倍**、并整体偏到取景框中心 —— 这类"测量口径把信号稀释掉"的问题，比任何算法调参都更值得优先修。
5. 后续若把门禁质心与 `utils.image.centroid` 完全统一，须按 §6 V2 上机 A/B；在此之前门禁质心只应被视为跳变判据，不可作为跨数据集可比的物理量引用。
6. **F4 源码的版本控制状态**（如实记录）：`_centroid` 的改动在 2026-12-08 19:50:59 被另一车道的提交 `9072659e`（`feat(slm): 闭环热启动复用最优相位并接入参考环能量口径`）一并带入 HEAD，该提交信息未提及门禁质心；对应测试 `tests/ao_shaping/gui/slm/test_closed_loop_centroid_background.py` 仍是未跟踪文件。代码本身未丢失也未改写（该文件工作树与 HEAD 一致）。是否补一笔说明性提交由用户决定。
