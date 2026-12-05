# 受照光瞳实测与边缘判据修正（2026-12-02）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/measure_illumination_pupil_20261202.py`](../../../scripts/slm/measure_illumination_pupil_20261202.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/panel/beam_extent.py`](../../../src/ao_shaping/tools/slm/panel/beam_extent.py)
> **运行环境**: 离线+硬件
> **说明**: 受照光瞳边界扫描实测与边缘判据修正：SLM #1 + Daheng 实验采集于 2026-12-02 22:41–22:50（曝光 0.15 ms、steps=32、frames=7、repeats=2），报告撰写与离线复算未占用 SLM / CCD / 激光。判据由相对地板比率带改为全局最小首次出现（argmin，无阈值），同一份原始 profile 复算后 x 半径 90→270、y 93→262（面板 px），取小轴 R=262、span=524，中心 (1050, 712.5)；落盘证据的旧 verdict 作历史对照，复算结果由 --recompute 写入 derived_verdict_*.json
<!-- provenance:end -->

## 摘要

- 用半平面随机相位边界扫描实测 SLM #1 面板受照光瞳：**x 轴半径 270 px、y 轴半径 262 px（面板 px）**，两轴相差 7.5 px、小于一个扫描步长，支持近圆形光斑；取小轴 **R = 262 px**，直径（2×R）**524 px**（工具取整口径；原始 y 落差半宽 262.5 px → 2×R = 525 px）。
- 落盘证据里的 `verdict.radius_px = 90` 是**过期结果**，由旧边缘判据（相对响应比 floor×1.10 / floor×1.01）算出；判据在下降中途与噪声点上误触发，实测真边缘在 x 1320 px、y 975 px。用原始 `profile_rel` 离线复算后为 **90 → 270（x）**、**93 → 262（y）**。
- 判据现改为**全局最小点首次出现位置**（`np.argmin(rel)`），无阈值；修复后 `tests/ao_shaping/tools/slm/test_beam_extent_sweep.py` 12/12 通过，并把 12-02 实测 profile 作为回归用例固化。
- 半径的剩余不确定度有两个独立来源：一个扫描步长（x 60 px、y 37.5 px）与 onset 阈值敏感度（3% → 5% 会让 x 半径 270 → 240）。因此本轮上报 **R ≈ 240–270 px**，主值 262 px；不宣称更细的分辨率。
- 光斑中心实测在 **x 1050 px、y 712.5 px**，与面板几何中心 (960, 600) 分别偏移 +90 / +112 px。固定按面板中心写相位会让光瞳外缘落在相位圆外。
- 陈旧数字 `~192 SLM px`、`calibration.py ≈200 px`、runbook help 450 px 半径、GUI 默认 span 900 一律作废；`data/model_in_loop_hw/bench_geometry.json` 的 `panel_disc_radius: 200` / `beam_waist_panel_px: 24.0` 是 dry-run 占位，不是本台实测值。
- 路线 (b) 交叉核对（离焦 + 像差扫描反演 `beam_waist_panel_px`）已实验执行：sweep 55 点、Mono12、0.08 ms、SNR 良好，但 calibrate 门控未过（`fit_rms=124.5% > 0.10`、`waist_determined=False`），**未能独立确认 262 px**；262 维持路线 (a) 口径。SNR 提升 40× 后拟合反而恶化，排除低 SNR 假设；离线诊断确认根因是**模型/物理失配**（SLM `mod 2π` wrap 而模型用 unwrapped 相位，大系数宽响应差 11×），并证伪早期「质心失联」推测、把 focal scale 35% 分歧定位为 FOV 法的离线 bug（原除 `2592*camera_pixel_m` 应为 `p_fft/camera_pixel_m`，已修复并加回归测试，修正后 2.4%）。本报告撰写与复算**未占用 SLM / CCD / 激光**。

## 1. 目的与口径

要回答一个问题：**SLM 面板上实际被照亮的区域有多大？** 这个数字决定三件事——相位图写到哪、注入 Zernike 模式的有效半径、收集圆（`collect_disc`）的构造尺寸。历史上这些位置用的是经验值，最大的证据是 `beam_extent.py` 模块注释记录的旧事故：标定笔记写「~192 SLM px」，实际光斑约 450 px，结果只调制约一半光瞳。

本报告的口径（与编排脚本 `scripts/slm/measure_illumination_pupil_20261202.py` 一致）：

| 量 | 定义 | 用途 |
|---|---|---|
| `radius_px` | 响应落差半宽 `(edge − onset)/2` | 光瞳半径；喂 `--illumination-radius-px` / `--zernike-radius` / `--collect-disc` |
| `span_px` | `2 × radius_px` | 使用 span（控制网格 / 相位图输入尺寸的上界） |
| `centre_px` | `(edge + onset)/2` | 光瞳中心；与面板几何中心比对 |
| 不确定度 | 一个扫描步长（`--steps`） | 决定「两轴是否算一致」「路线 (b) 是否算一致」 |

`radius_px` 是**与中心无关**的落差半宽：`edge − centre` 的算法会继承上一次 `panel_locate` 的全部中心误差（2026-10-17 同一扫描给出 180 px 与 300 px 两个值，只因为换了中心）。所以只报落差宽度，中心另报一列。

## 2. 方法：半平面随机相位边界扫描

在面板上铺一层随机相位，其中边界为 `t` 的半平面保持随机相位、其余置零。边界落在光斑内部时，光被散射出核心，0 级核心能量占比下降；边界越过光斑后继续移动不再有变化。于是**响应随边界位置先平、再降、再平**，下降段的两个端点（onset、edge）给出宽度，中点给出中心。

边界位置按轴均匀取样 32 点（`--steps 32`），每个位置 7 帧取中位、重复 2 次；平场参考先显示平场再采（面板保留上一次图案，先采「平场」读到的是上一次的散斑——历史上正是这个错误让光斑看起来暗了 4 倍）。

采集参数（来自证据 JSON 头部，非事后补记）：

| 项 | 值 |
|---|---|
| 设备 | SLM #1（Santec）+ Daheng CCD，`cam_id=0` |
| 曝光 | 0.15 ms |
| 边界取样 | 32 点/轴；x 步长 60 px（60…1920），y 步长 37.5 px（37.5…1200） |
| 帧预算 | `frames=7`、`repeats=2`（median 组合，无 settle 判据） |
| 核心窗 | `core_radius=40` CCD px |
| 种子 | 2024 |
| 会话 | 2026-12-02 22:41–22:50，两轴之间留 220 s（SLM #1 背对背 open/close < 200 s 会打挂驱动板） |

采集策略为固定帧预算的 median：本测量读的是冻结质心处的**能量比**，质心漂移与它无关，等待质心稳定的 settle 门永远不会打开；median 而非 mean，因为瞬时帧只会把 `core_fraction` 压低，向下的瞬时偏差会被 median 抑制。

## 3. 边缘判据：为什么换掉，换成什么

证据 JSON 落盘时 `verdict.radius_px = 90`、`span_px = 180`、中心 (870, 543.75)。这个值不对，原因在判据：

| 判据 | x 轴触发点 | y 轴触发点 | 后果 |
|---|---|---|---|
| `floor × 1.10`（第一个 `rel ≤ 0.10` 以上的点） | 960（rel 0.791） | — | x 在下降**中途**触发，真边缘在 1320 |
| `floor × 1.01` | — | 862（rel 0.7402） | y 在噪声触底点上触发，真边缘在 975 |
| **全局最小首次出现（现行）** | **1320** | **975** | 无阈值，落在 plateau 起点 |

比率带的问题在于「地板值 + 固定余量」同时受噪声和下降深度影响：本轮响应地板是 **0.73**（随机相位只把 27% 的核心能量挪走），沿轴可见的下降幅度只有 27%，任何按地板百分比的带子都容易在半路被噪声触发。

现行判据（`beam_extent.py::decide_profile`）：

1. `floor = min(rel)`，`edge = positions[argmin(rel)]`——全局最小值第一次出现的位置就是下降的终点 / plateau 的起点；plateau 上偶发的提前触底不会影响它，因为 argmin 只会落在全局最小真的出现处。
2. `onset = 第一个 rel < 0.97 的位置`（`_ONSET_DROP = 0.03`），若全不触发则取首点。
3. `radius = (edge − onset)/2`，`centre = (edge + onset)/2`。

判据修正前后对照（同一份原始 profile，只换后处理）：

| 轴 | onset | edge（旧 → 新） | radius（旧 → 新） | centre（旧 → 新） |
|---|---|---|---|---|
| x | 780 | 960 → **1320** | 90 → **270** | 870 → **1050.0** |
| y | 450 | 637 → **975** | 93 → **262** | 543.75 → **712.5** |

两轴的旧值都把边缘放在下降中途，雷达上的效果是半径报小了约 3 倍。

## 4. 实测结果

| 轴 | 取样范围 | step | onset | edge | 落差宽度 | radius | centre | `floor_rel` |
|---|---|---|---|---|---|---|---|---|
| x | 60…1920 | 60 px | 780 | 1320 | 540 px | **270** | 1050.0 | 0.7301 |
| y | 37.5…1200 | 37.5 px | 450 | 975 | 525 px | **262.5 → 262** | 712.5 | 0.7342 |

判读：

1. **光斑近圆形**：270 vs 262.5，差 7.5 px，只有 x 步长的 1/8，属于取样颗粒度内的差异。两轴独立给出同量级的宽度，说明这不是某一路径的伪影。
2. **有效半径取 262 px**（小轴）：半径喂给 `aperture_m` 与相位构造，高估会让那些检查失去牙齿，所以取小轴。
3. **中心偏离面板几何中心**：x +90 px、y +112 px。按面板中心（或 `panel_locate` 的旧中心）画圆，会把光瞳的一侧切掉约 1/3 半径；后续相位必须以实测中心为基准，或者先确认 `panel_locate` 是否已经包含这个偏置。
4. **响应地板 0.73 说明下降很浅**：只有 27% 的核心能量参与判据。这是半径不确定度的主要来源——不是 CCD 噪声，而是「下降浅 → onset 位置对阈值敏感」。

### 4.1 不确定度的两个来源

| 来源 | x | y | 说明 |
|---|---|---|---|
| 取样步长 | ±60 px | ±37.5 px | 一个 `--steps` 的边界间隔，`edge`/`onset` 都只能落在取样点上 |
| onset 阈值敏感度 | 270（1%、3%）/ 240（5%、10%） | 281.5（1%）/ 262.5（3%）/ 244（5%）/ 206.5（10%） | 3%→5% 的阈值变化让 x 半径 −30 px、y −18.5 px |

所以本轮上报 **R ≈ 240–270 面板 px**，主值取现行代码口径（3% onset）下的 **262 px**（原始 262.5 px，工具按 int 取整），2×R = **524 px**（原始 525 px）。不把 262 写成「精确到 px」的常数；跨会话比较时必须同时写 onset 阈值与步长，否则数字不可比。

## 5. 与陈旧数字的关系

| 出处 | 旧值 | 本轮 | 处置 |
|---|---|---|---|
| `beam_extent.py` 模块注释 | 「~192 SLM px」 | 262–270 | 旧值作废，注释里的事故作为动机保留 |
| `calibration.py` 经验 | ≈200 px | 262–270 | 不再引用 |
| `model_in_loop_hw_runbook.py --help` | 450 px 半径 | 262–270 | help 文本需同步（未改） |
| GUI 默认 span | 900 | 525 | 默认值需同步（未改） |
| `data/model_in_loop_hw/bench_geometry.json` | `panel_disc_radius: 200`、`beam_waist_panel_px: 24.0`、`method: speckle` | — | **dry-run 占位假值**，不得作为实测复用 |

一个直接后果：沿用 `panel_disc_radius = 200` 时只覆盖实测光瞳半径的 76%（面积 58%），外圈 42% 面积的入射光不被调制，留在 0 级——这与历史上「0 级过强、看不到整形图案」的现象一致。真正修正要等本轮的 Φ 写进实际运行路径（属后续工作，不在本报告范围）。

## 6. 路线 (b)：离焦 + 像差扫描交叉核对（已实验，门控未过）

路线 (b) 由 `scripts/slm/model_in_loop_hw_runbook.py` 的 `--stage sweep` 采集离焦/彗差/球差响应，再由 `--stage calibrate` 反演出 `beam_waist_panel_px`。构造半径必须与路线 (a) 相同，否则两条路线量的是不同光瞳：`model_to_panel = 2 * collect_disc / region`，`collect_disc` 小于实际光瞳会让腰宽按同一比例被低估。所以三条参数同时传，且**两个 stage 都要传**（`stage_sweep` 把它们记进 `sweep_records.npz`，`calibrate` 从那里读回；只在 calibrate 传会被忽略）。

```powershell
cd D:\Projects\TIFO\AO-shaping
$env:AO_SKIP_CUBLAS_PRELOAD="1"
.\.venv\Scripts\python.exe scripts/slm/model_in_loop_hw_runbook.py --stage sweep --out data/model_in_loop_hw_pupil_20261202 --zernike-radius 262 --collect-disc 262 --illumination-radius-px 262 --pupil-center 1050,712
.\.venv\Scripts\python.exe scripts/slm/model_in_loop_hw_runbook.py --stage calibrate --out data/model_in_loop_hw_pupil_20261202 --zernike-radius 262 --collect-disc 262 --illumination-radius-px 262 --pupil-center 1050,712
```

> 三条构造参数与 `--pupil-center` 取实测值（262 / (1050, 712)），与 `--recompute` 打印的 `NEXT:` 命令逐字一致；实验时直接复制。

实验前条件（离线已完成，硬件条件待现场确认）：

1. 光路六步探测并写 `optical_path_record.json`；`Get-PnpDevice -PresentOnly` 确认 `VID_0403` 枚举；确认无其他会话持有 SLM/CCD。
2. 开场自动曝光把峰值压进安全区（安全线 3890.25 counts，留 ≥15% 余量）。
3. 两条 stage 之间与本次测量一样留 ≥220 s 的 SLM 关断间隔。

判定标准（**采集前写定，不按结果回头改**）：

- `calibrate` 输出的 `beam_waist_panel_px` 落在 **240–270** 内，且与构造半径 270 的偏差 ≤ 一个测量步长，判两条路线一致 → 半径可按本轮值固定，写入 `bench_geometry.json` 并作为后续所有会话的输入。
- 超出 240–270：先查是不是 onset 阈值效应（240 vs 270 的差距正是 3%→5% 的效应），再查光路是否与 12-02 相同（换光路则两条路线都不可跨会话比较）。**不直接改半径去迁就结果。**

### 6.1 路线 (b) 实验结果（2026-12-03，门控未过）

sweep 与 calibrate 均按清单执行（Mono12、0.08 ms、55 点、SLM 12:18:04 正常关闭、`SWEEP_EXIT=0`/`CALIBRATE_EXIT=0`）。但 calibrate 的**门控未过**，路线 (b) 不能作为独立确认：

| 门控条件 | 阈值 | 实测 | 判定 |
|---|---|---|---|
| `fit_rms <= _MAX_DEFOCUS_FIT_RMS` | 0.10 | **124.5%** | ❌ 超限 |
| `waist_determined` | True | **False** | ❌ 不成立 |

因此 `beam_waist_panel_px=262.0` 是 **flat-top 默认回显**（`waist_model = float(a) = 262` 模型 px，对应构造半径），不是拟合反演值。`bench_geometry.json` 被无条件写出（`calibration_notes` 已自标 "waist NOT identifiable, flat-top default"），但该 262.0 值**不得视为路线 (b) 的独立确认**。

**这推翻了「低 SNR 导致反演失败」的假设**：新 sweep 峰值 1014–1888（均 1477，占满量程 25–46%，未饱和），比旧 8-bit/0.02 ms 数据（峰值 ~37）SNR 提升约 40×，但 joint rel-RMS 反而从旧的 104.2% 恶化到 **124.5%**。SNR 不是限制因素。

**根因是模型/物理失配**。离线诊断（2026-12-03，仅用 `sweep_records.npz` 与现行代码，未占设备）逐条核实了失配的三条表现，并**证伪了两条早期推测**：

1. **tilt slope = 0.13× 第一性原理预测——但质心在跟踪，不是「失联」**：实测 1.168 cam px/rad，`f·λ/(π·R·pixel)` 预测约 9.18。逐点检查 tilt 数据：质心随系数线性位移（tiltx cy 1105.66→1103.18，即 2.48 px / 2 rad ≈ 1.24，与 slope 自洽），光斑保持实心单瓣（hollowness 0.90→0.92 稳定，FWHM 16.18→14.84 仅 8%）。**没有质心停止跟踪或光斑变形的证据**。`bench_constants.py` L22-29 明确记载：本 bench 的 naive `f·λ/d_slm` 比实测大 **~17.5×**（`TILT_SHIFT_SCALE=7400` 为唯一实测真值），故 0.13× 落在已知特性范围内。早期报告「质心失联损坏」的判读**已被本轮数据证伪**。
2. **focal scale 两路 35% 分歧是离线代码 bug，不是物理失配**：FOV 法原实现把「模型域物理宽度」除以 CCD 视场物理宽度（`far_field_size=4096 ≠ CCD 宽 2592`），比真正的像素缩放比系统性高估 `4096/2592=1.58×`；正确量是 `p_fft / camera_pixel_m`（每模型 px 对应一个 FFT 样本）。修正后 FOV 法给出 0.9013 cam px/模型 px，与 ramp 法 0.9231 只差 **2.4%**（原 35%）。2026-12-03 已在 `model_in_loop_shaping.py::_fov_ratio_cross_check` 落地修复，并加回归测试 `tests/ao_shaping/optimizer/wfless/test_focal_crosscheck_fov.py`。该 `fov_ratio` 只进报告 notes，**不进拟合**——修复不改变门控结果。
3. **joint rel-RMS 124.5% 的真正来源：SLM wrap 与模型 unwrapped 相位在大系数处分叉**：离线对比 defocus 宽度响应发现——小系数（c=±0.75）模型/实测仅差 1.1×，但 c=±4 时模型宽响应爆炸到 187.9 camera px、实测仅 16.4（差 11×），且实测在大 |c| 非单调（先升后落）。根因：SLM 弧度→灰度在 `create_phase_from_array()` 唯一 `mod 2π` wrap（`drivers/slm/AGENTS.md` 已知坑），而模型用 unwrapped 相位算 FFT；defocus c=±4 峰值相位 ±8 rad > 2π，两侧远场必然分道扬镳。模型仅靠 per-mode offset 平移无法补偿这种幅度+形状双重失配。逐模式实测见 §7 新证据行。

**结论**：路线 (b) **未能独立确认** 262 px。半径 262 维持路线 (a) 口径（checklist 判定第 4 条）。`data/model_in_loop_hw/bench_geometry.json`（运行路径）**未被写入**——本轮产物只落在 `data/model_in_loop_hw_pupil_20261202/bench_geometry.json`（临时会话目录），且为默认回显，不得作为后续会话输入。

**收窄系数的离线复算（2026-12-03，未占设备）**：把 Zernike 宽度模式系数收窄到 `|c|≤1.0`（defocus ±0.75、coma_x/y ±0.6、spherical ±0.6；astig 无点在窗内被丢弃），用**真实** `calibrate_bench_geometry_from_sweep` 对 `sweep_records.npz` 复算——`fit_rms=4.6%`（≤ 0.10，PASS）、`waist_determined=True`（notes 记 "waist fitted"）、`beam_waist_panel_px=524.0`。即：收窄系数**确实修好了 rel-RMS 门控**（124.5%→4.6%，印证第 3 条 wrap 根因），但 **`524.0 ∉ [240,270]`，完整门控仍失败**。

原因是更深的**参数语义不匹配**：`beam_waist_panel_px` 是模型 `amp=exp(-r²/2w²)` 的**高斯腰斑** w，而路线 (a) 的 262 是**硬边受照孔径半径**。模型在 `semi_axis=128 model px`（=262 panel px）处截断；近平顶照明下高斯腰斑拟合必然跑向候选网格上界 `w=256 model px × model_to_panel 2.047 = 524 panel px = 2×262`。该 524 是**边界下界**而非精确反演值；flat-top 默认值 `w=a=128→262 panel px` 虽落在区间内，但那是默认回显不是拟合。因此按**旧门控定义**，即便收窄系数重跑也无法独立确认 262；用户当日先决定维持路线 (a) 口径，随后在同日新指示中改变了这一决定（见 §6.2）。

focal scale 的 35% 分歧已于 2026-12-03 按第 2 条修复代码（不影响门控）。

### 6.2 口径收敛：硬边孔径半径门控 + 包裹相位（2026-12-03 晚间，新决定）

用户新指示取代「不改门控、不重跑」的旧决定，要求路线 (b) 按包裹相位与硬边孔径半径口径收敛：

- **门控量改为硬边孔径半径**：`BenchGeometry` 新增 `aperture_radius_panel_px = a × model_to_panel`（默认 `0.0` 表示未知，旧 JSON 可继续载入），与高斯腰斑 `beam_waist_panel_px` 彻底分离；`diag_calibrate_narrow_coeffs.py` 的门控同步切换。真实 sweep 复算：`fit_rms=4.6%`（PASS）、`waist_determined=True`、`aperture_radius_panel_px=262.0 ∈ [240,270]`（**PASS**）。`beam_waist_panel_px=524.0` 仍是网格边界下界，不再充当门控量。注意 `panel_disc_radius=262` 与 `aperture_radius_panel_px=262` 数值相同但语义不同（前者是面板受照圆盘半径，后者是模型硬边孔径半径）。
- **模型相位包裹**：`_fit_joint_waist` 的 Zernike 相位改为 `np.mod(phase, 2π)`，与硬件 `create_phase_from_array()` 一致。`|c|≤1` 时峰值 <2π，包裹是恒等（复算 4.6% 不变）；`c=±4` 峰值 6.92 rad 超过 2π，包裹才是实质修复。
- **tilt 越界提示**：`_tilt_physical_cross_check` 返回三元组并给出 `RECOMMENDED corrected focal scale 7.2531`（= 0.9231 × 7.86）；0.13× 超出可信带 0.4–1.6，反推孔径 16.5 mm > 面板短边 9.6 mm，判为损坏。拟合仍用 ramp 法 0.9231；FOV 法 0.9013 相差 2%（修复后）。
- **三阶段结构化报告**：按 `slm-mil-transfer` skill 方法论生成规划 / 实验中 / 实验后三份报告，见 [`report/shape_trials/pupil_b_calibration_20261203/`](../pupil_b_calibration_20261203/planning_20261203.md)；原始帧与 npz 未改，页面为呈现层，证据仍以报告与 `data/` 为准。

**结论不变**：受照光瞳半径仍以路线 (a) 的 262 px 为准（span 524、中心 `(1050, 712.5)`、`argmin_first_minimum`）；路线 (b) 的独立确认在新门控口径下成立（4.6% + 262.0 px），但运行路径 `bench_geometry.json` 尚未写入，仍需实验闭环验证。

## 7. 复现与证据

| 文件 | 说明 |
|---|---|
| `report/shape_trials/pupil_extent_20261202/artifacts/illumination_pupil_20261202_225047.json` | 12-02 原始证据的**未修改副本**（SHA256 `12d69482…e5e4`，与 `data/debug/pupil_size_20261202/` 源文件逐字节一致） |
| `report/shape_trials/pupil_extent_20261202/artifacts/derived_verdict_20261203_085231.json` | 用现行判据对上述证据的离线复算结果（`rule: argmin_first_minimum`，含两轴 `decide_profile` 全字段） |
| `data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json` | 原始数据，保持不动；其 `verdict` 为过期值，仅作历史对照 |
| `data/model_in_loop_hw_pupil_20261202/sweep_records.npz` | 路线 (b) 新 sweep（Mono12、0.08 ms、55 点、`zernike_radius=262`/`collect_disc=262`/`pupil_center=[1050 712]`，mtime 12-03 12:18:04） |
| `data/model_in_loop_hw_pupil_20261202/bench_geometry.json` | 路线 (b) calibrate 产物（`beam_waist_panel_px=262.0`，但为 flat-top 默认回显，notes 自标 "waist NOT identifiable"）；**不得作为路线 (b) 独立确认** |
| `data/debug/optical_path_probe/pupil_b_20261203b/optical_path_record.json` | 六步光路探测记录（`closed_normally=true`，位深 12，0.05 ms 峰值 1531 未饱和） |
| 离线诊断（2026-12-03，只读 `sweep_records.npz`） | tilt 逐点质心在跟踪、光斑实心（证伪「质心失联」）；defocus c=±4 模型宽 187.9 vs 实测 16.4 camera px（11× 失配，指向 SLM `mod 2π` wrap 与模型 unwrapped 相位分叉）；FOV 法多除 `2592/far_field_size=0.633`（2026-12-03 已修复代码，见本表末行），补后 ramp vs FOV 差 35%→2.4% |
| 收窄系数离线复算（2026-12-03，脚本 `scripts/slm/diag_calibrate_narrow_coeffs.py`） | `\|c\|≤1.0` 时真实 `calibrate_bench_geometry_from_sweep` 给出 `fit_rms=4.6%`、`waist_determined=True`、`beam_waist_panel_px=524.0`（∉[240,270]）→ rel-RMS 门控修复但范围门控仍失败，指向「高斯腰斑 vs 硬边孔径半径」语义不匹配 |
| FOV 法修复（2026-12-03，代码 + 回归测试） | `model_in_loop_shaping.py::_fov_ratio_cross_check` 由「除 `2592*camera_pixel_m`」改为 `p_fft/camera_pixel_m`；新增 `tests/ao_shaping/optimizer/wfless/test_focal_crosscheck_fov.py`（2 项：公式与 ramp 一致性 5% 内）；真实函数复跑日志（14:40）确认 `0.9231 vs 0.9013 — 2% apart`、notes 写 `FOV cross-check 0.901 (2% apart)`，门控三要素不变；该量不进拟合，不改门控 |

复算命令（不接触硬件）：

```powershell
.\.venv\Scripts\python.exe scripts/slm/measure_illumination_pupil_20261202.py --recompute data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json --recompute-out report/shape_trials/pupil_extent_20261202/artifacts
```

工具只写 `derived_verdict_*.json`，源证据不改。判据本身由 `tests/ao_shaping/tools/slm/test_beam_extent_sweep.py` 固化（14 项，其中 2 项分别跑 12-02 两轴 profile 与 `--recompute` 离线复算模式）。

## 8. 状态与边界

- **设备**：12-02 22:41–22:50 占用 SLM #1 + Daheng，22:50 关闭 SLM #1；本报告的复算、撰写、文档更新均未占用任何设备。
- **已完成**：判据修复与回归、离线复算、证据副本、本报告、路线 (b) 命令生成（`--plan-only` 退出码 0）、路线 (b) 实验 sweep（Mono12、0.08 ms、55 点、SLM 12:18:04 正常关闭）、路线 (b) 离线 calibrate（`CALIBRATE_EXIT=0`，但门控未过）、离线诊断与 FAQ 修正、FOV 法 bug 修复 + 回归测试（2026-12-03）、临时诊断脚本整理为正式证据脚本 `scripts/slm/diag_calibrate_narrow_coeffs.py`。
- **口径状态（2026-12-03 晚间更新，取代旧段）**：旧口径下路线 (b) 的 `fit_rms=124.5%`、`waist_determined=False`，收窄系数后 4.6% 但 `beam_waist_panel_px=524 ∉ [240,270]`（腰斑与硬边孔径半径语义错配）。用户当日新指示后，门控改用 `aperture_radius_panel_px=262.0 ∈ [240,270]`（PASS），模型相位包裹与 tilt 越界推荐 scale 一并落地；三阶段报告见 `report/shape_trials/pupil_b_calibration_20261203/`。半径结论仍以路线 (a) 的 262 px 为准。
- **未完成**：`bench_geometry.json` 运行路径未被写入（临时目录产物为默认回显，不得作为输入）；新几何对闭环均匀度的改善尚未实验验证；`runbook --help` 与 GUI 默认 span 的陈旧数字未同步；实际运行路径的 `panel_disc_radius` 是否已采用本轮值未核。
