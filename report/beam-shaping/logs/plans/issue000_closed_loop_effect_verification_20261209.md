# 闭环整形效果验证实验计划（2026-12-09）

> **GitHub issue**: #0（待建） — 本计划服务该 issue 的采集目的（本次为新建 issue，凭据恢复后由 `scripts/docs/create_plan_issues.sh` 建号回填）。
> **kind**: data-collection
> **采集目的**：在同会话、同曝光、同 ROI 下判定 shaped 相对 before 是否满足冻结硬门，从而回答「实验系统闭环整形是否产生可归因效果」。
> **门禁**：判据在采集前冻结；**不因报告落地或时间流逝而关闭 issue**。
> **设备声明**：执行时将占用 SLM #1 / CCD / 激光；按 `docs/dev/hardware_discipline.md` 前后报告占用与释放。
>
> **状态**：**仅计划（预注册）**。本文件撰写阶段完全离线，未占用 SLM / CCD / 激光，未启动任何设备，未修改生产代码。
>
> **适用范围**：以最新低频结构检查点为模型基线，验证实机闭环整形相对同曝光 before 是否产生可归因效果。本文**不授权执行**；执行须逐次人工放行，并在全部硬门冻结后再判读。
>
> **与前次实测的关系**：2026-12-07 的配对实测已按冻结纪律停手，硬门「40×40 ROI 能量占比」未通过（shaped 0.05136 < before 0.05268，方向为下降 2.52%），CV 改善只作报告。本次是**新实验**，不是对旧结论的重判，也不复用旧帧。见 `report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:14`、`:16`、`:18`。

---

## 1. 目的与边界

### 1.1 目的

在**同一次设备会话、同曝光、同 ROI** 下，对同一目标采集 before（平相位参考）与 shaped（闭环整形相位）两帧组，判定 shaped 是否满足预先冻结的硬门。全部硬门通过，才允许写「实验系统整形效果」；任一硬门未过，只能写「本配对未通过验证」。

### 1.2 边界

1. **这是新实验目的**。低频结构检查点的离线门禁与部署端一致性均已通过，但现有报告明确把「闭环整形效果验证」列为新实验、另立计划，本周不重复实验：`report/shape_trials/lowfreq_structure_refit_20261203.md:45`。
2. **模型一致性不等于效果结论**。离线门禁的 `corr` / `rel_l2` 只回答「模型预测与离线样本是否同口径」；部署端 `max|Δcorr|` / `max|Δrel_l2|` 只回答「冻结前向与拟合器是否逐位一致」。两者都不回答「实机上整形相位是否把能量按目标搬进判读 ROI」：`report/shape_trials/lowfreq_structure_refit_20261203.md:42`、`:44`；统一口径把图像项、差分项、能量项分开，并规定 C 未通过时 A/B 的改善不得写成效率提升：`docs/dev/unified_shaping_measurement_standard_20261201.md:161-163`、`:166`。
3. **本轮不做**：不做模型重拟合、不改任何阈值、不改生产代码、不启动设备、不做 E2/E3。
4. **前次失败的归因不自动沿用**。2026-12-07 的失败发生在能量项（可分辨的下降 2.52%），不是图像项；且该次采集存在画幅/位深与检查点不一致的偏差：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:69-72`、`:91`。本计划把这些列为执行前置阻断项（§3.5），不把它们当作「整形无效」的证据。

### 1.3 判定的蕴含关系

- **全部门禁通过 ⇒ 实验系统效果**。
- **任一硬门失败 ⇒ 该配对未通过验证**，不得表述为「有效」或「部分有效」；不重定阈值、不放宽门禁。
- **CV 改善不单独判成功**：CV 变暗或变平都可能改善 CV，但能量可能同时移出 ROI。该约束在下一阶段计划中已冻结为「40×40 ROI 的 EE 不低于 before，CV 改善不能单独判定成功」：`docs/dev/next_experiment_plan_20261203.md:67`。

---

## 2. 检查点基线

### 2.1 学到参数

检查点目录：`data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/`，含 `result.json`、`adaptation.json`、`frozen_parameters.json`、`provenance.json`，以及 `full/`、`alignment/` 两个子目录。

| 参数 | 值 | 出处 |
|---|---|---|
| 迭代次数 | 100 | `result.json:2` |
| `defocus_diopter` | 0.01027020625770092 | `result.json:5`；`frozen_parameters.json:2` |
| `gain` | 547.7937616717842 | `result.json:27`；`frozen_parameters.json:24` |
| `lowfreq_gain` | 0.49748796224594116 | `result.json:34`；`frozen_parameters.json:31` |
| `lowfreq_sigma_panel_px` | 12.0 | `result.json:35`；`frozen_parameters.json:32` |
| `bias_counts` | 0.5256208706676782 | `result.json:36`；`frozen_parameters.json:33` |
| `grid_size` | 1920 | `result.json:31` |
| `fft_size` | 2048 | `frozen_parameters.json:44` |
| `registration_scale` | 1.37 | `result.json:33`；`frozen_parameters.json:30` |
| `registration_shift_ccd_px` | [9.35, −1.81] | `frozen_parameters.json:46-49` |
| `command_panel_layout` | `center_padded` | `frozen_parameters.json:27` |
| `phase_gain` | 1.0 | `result.json:32`；`frozen_parameters.json:29` |
| 残余 Noll 5–11（rad） | 5: −0.3073；6: 0.2660；7: −0.0765；8: −0.4071；9: 0.9856；10: −1.2333；11: 0.2700 | `result.json:18-26` |

### 2.2 离线门禁与部署端一致性

| 项 | 值 | 判定 | 出处 |
|---|---|---|---|
| 选中阶段 | `full`，`escalated=true` | — | `adaptation.json:2-3` |
| full `corr` | 0.9383838807899538 | ≥ 0.90 通过 | `adaptation.json:43` |
| full `rel_l2` | 0.3282993843417736 | ≤ 0.50 通过 | `adaptation.json:44` |
| alignment `corr` | 0.9162656871040068 | 亦过 | `adaptation.json:23` |
| alignment `rel_l2` | 0.3836924566319684 | 亦过 | `adaptation.json:24` |
| 部署端 `max|Δcorr|` | 4.291e-08 | 逐位级一致 | `report/shape_trials/lowfreq_structure_refit_20261203.md:44` |
| 部署端 `max|Δrel_l2|` | 8.304e-08 | 逐位级一致 | `report/shape_trials/lowfreq_structure_refit_20261203.md:44` |

这些数字只锁定「模型与离线样本/部署前向一致」，不构成实机效果。尤其注意：2026-12-08 的实测复盘指出，冻结前向对实测窗口的代理能力有限（模型空间 EE_ROI 0.099–0.126 vs 实测 0.260–0.324，CV 0.098–0.225 vs 实测 0.592–1.245，见 `docs/dev/agent_notes_20261208.md:33`），因此**不能用模型预测的 EE/CV 代替实测判读**。

### 2.3 数据源澄清

本检查点来自 `data/debug/grid1920_recalibration_20261203/calib1920/manifest.json` 与同目录 22 个 `sample_*.npz`，不是某个格式化 CSV。全库检索未发现名为 `shared_1920_formatted.csv` 的文件（检索零匹配）；凡假定该 CSV 存在并作为证据来源的写法，均须先澄清，不能直接沿用。该源澄清同时被既有自检脚本列为禁止误引项：`scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py:11`、`:59`。

### 2.4 低频自由度语义（判读前必须分清）

| 自由度 | 语义 | 对本实验的含义 | 出处 |
|---|---|---|---|
| `phase_gain` | 只乘命令相位，本检查点为 1.0 | 不改变目标形态 | `report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md:105` |
| `defocus_diopter` + Noll 5–11 残余 | 叠加到命令相位的频率相关项 | 改变传播后的相位结构，但改动它等于改模型，不是本实验变量 | `report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md:107` |
| `gain` / `irradiance_scale` | 全局标量，会被 `gain` 吸收 | 不改变 CV 形态；不能靠调它把 EE 拉回 | `report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md:110`、`:120` |
| `bias_counts` / `background` | 加性偏移 | 直接影响实测帧的 CV 与暗场口径，判读时必须固定口径 | `result.json:36`；`docs/dev/unified_shaping_measurement_standard_20261201.md:149-151` |
| `lowfreq_gain` / `lowfreq_sigma_panel_px` | 仅作用低频、与高频探针解耦的对比度结构项 | 本次检查点新增项；不是能量项 | `report/shape_trials/lowfreq_structure_refit_20261203.md:18-24` |
| `registration_scale` / `registration_shift_ccd_px` | 只改采样坐标 | 只影响模型与相机的对齐，不是光学效果 | `frozen_parameters.json:30`、`:46-49` |

---

## 3. 实验设计

### 3.1 配对设计

每一对 before / shaped 必须满足：

1. **同一设备会话**：同一 SLM、同一 CCD、同一激光状态；会话内只允许「是否下发闭环整形相位」这一项系统性差异。
2. **同曝光**：请求值与设备回读值一致；两变体曝光不得不同。
3. **同 ROI**：40×40 判读 ROI 的中心取 before 变体的实测质心，两变体共用同一盒；不得按各自质心分别移动 ROI。
4. **同暗场、同参考帧、同像素位深、同画幅**：任何一项不同，EE 不可直接比较。
5. **新采集**：before 与 shaped 都必须是本次会话新采的帧；不得引用 2026-12-07 配对帧、Step C 帧或任何历史批次作为 before/shaped 证据。

配对的口径来源：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:26`、`:36-43`、`:45`。

### 3.2 holdout 目标

- 预注册至少 **1 个 holdout 目标**，仅在最终验证时采集，**不参与**相位优化、模型微调、窗口选择或阈值选择。
- holdout 的 before / shaped 只在**全部门禁与判读口径冻结之后**采集并判读；先决判据不因 holdout 结果回改。
- 若 holdout 目标在 PSF 预检中被判为「目标对比度高于窗口可达上限」，只能记录为不可判定，不得为了让它通过而放宽阈值或改窗口。

### 3.3 路径点与节奏

| 项 | 计划值 | 出处 / 说明 |
|---|---|---|
| 路径点数 | 由几何与 `max_step_px` 自动生成；自检样例为 2–3 个 | `scripts/slm/continuous_shaping_run_20261128.py:1141-1146` |
| 每次下发停留 | 200 ms | `scripts/slm/continuous_shaping_run_20261128.py:1191-1196` |
| 每路径点最大轮次 | 8 | `scripts/slm/continuous_shaping_run_20261128.py:1197-1199` |
| 相位下发后稳定等待 | 0.15–0.5 s（会话内固定） | `scripts/slm/continuous_shaping_run_20261128.py:1177`；前次为 0.5 s，见 `report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:40` |
| 每变体帧数 / 丢弃帧 | 5 / 3 | `report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:39` |
| 两变体间隔 | ≥ 210 s（关→开静置） | `report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:41` |

路径点节奏遵守「先近后远、每步不超过 1 px 几何变化」的既有约束：`scripts/slm/continuous_shaping_run_20261128.py:124-128`。

### 3.4 相位设计窗口与判读窗口必须分开

- **判读窗口**是固定的 40×40 ROI；EE 只在这个盒内计算。
- **相位设计窗口**必须覆盖该 40×40 盒（半宽至少 20 px）。2026-12-07 的配对采用 span 262（524×524）与半宽/半高 20：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:30-32`。
- Step C 使用的 `--span 12` 是「模型—实测一致性已验证」的拟合窗口，不是几何腰斑口径；几何侧的 `beam_waist_panel_px=524.0` 是模型高斯腰斑，与硬边受照孔径半径 262 px 语义不同，三者不可互换：`docs/dev/pupil_b_shortloop_checklist_20261203.md:46`；`docs/dev/next_experiment_plan_20261203.md:36`。
- 因此：**不得因为 40×40 ROI 装不下就把 `--span 12` 盲改**；若采用覆盖 ROI 的设计窗口，必须在计划中显式登记为「超出已验证一致性窗口的新假设」，并承认模型预测在该窗口不能替代实测判读。

### 3.5 执行前置阻断项

出现下列任一情况，不得进入 paired 采集：

1. 采集画幅/位深与检查点不一致（例如 binning 残留导致半幅、8 bit）；检查点标定为 12 bit、全幅 2592×1944：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:91`。
2. 没有本次会话的同曝光暗场，或暗场不满足统一口径的暗减规则：`docs/dev/unified_shaping_measurement_standard_20261201.md:136-151`。
3. 相位设计窗口不覆盖 40×40 判读 ROI。
4. 设备锁残留、SLM 进程残留、或上一次 SLM 关闭后的冷却间隔不足 220 s：`docs/dev/pupil_b_shortloop_checklist_20261203.md:21-22`。

---

## 4. 硬门

### 4.1 硬门表

| 门 | 判据 | 类型 | 出处 |
|---|---|---|---|
| 能量项 `ee_40x40` | shaped 的 40×40 ROI 能量占比 **≥ before** | **硬门（唯一效果硬门）** | `docs/dev/next_experiment_plan_20261203.md:67`；前次执行见 `report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:53` |
| 模型契合 `corr` | 实测窗口 `correlation ≥ 0.90` | 硬门 | `scripts/slm/continuous_shaping_run_20261128.py:1183-1184` |
| 模型契合 `rel_l2` | 实测窗口 `relative_l2 ≤ 0.50` | 硬门 | `scripts/slm/continuous_shaping_run_20261128.py:1183-1184` |
| 平场防骗 `cv_field` | 实测归一化场 `cv_field ≥ min_cv_field` | 硬门（与上两项 AND） | 判定实现见 `src/ao_shaping/gui/slm/continuous_shaping.py:1655-1658`；命令行默认值见 `scripts/slm/continuous_shaping_run_20261128.py:1186-1189` |
| 饱和像素 | 任一变体任一帧饱和像素 = 0 | 硬门 | `report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md:40` |
| 参考漂移 | ≤ 1 px | 硬门 | `report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md:39` |
| 帧间峰值起伏 | ≤ 0.03（3%） | 硬门 | `report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md:41` |
| 能量可分辨 | 相对强度变化 ≥ 2×10⁻³（0.2%） | 硬门（否则 EE 差异不可判定） | `docs/dev/unified_shaping_measurement_standard_20261201.md:183` |

> 口径纠正（执行前必须确认）：命令行 `--min-cv-field` 的**实际默认值是 0.05**，不是 0.5（`scripts/slm/continuous_shaping_run_20261128.py:1186-1189`；`src/ao_shaping/gui/slm/continuous_shaping.py:261`）。0.05 的作用是挡住「平场骗过 corr ≥ 0.90」，其依据是实测平场 CV 约 6e-5、真实整形场 0.19–0.27（`src/ao_shaping/gui/slm/continuous_shaping.py:1643-1645`）。若本实验要提高该门，必须作为新的预注册值并单独说明，不能口头写成 0.5。

### 4.2 EE 的算法

1. 取同曝光、同暗场、同 ROI 的 before / shaped 帧组。
2. 逐帧做暗场扣除；不得用未扣除的原始 counts 直接比 EE。
3. 在 40×40 ROI 内计算净能量，并以**同一次会话、同曝光的平相位同窗能量**作分母；分母、窗口、单位三元组必须写全：`docs/dev/unified_shaping_measurement_standard_20261201.md:140-144`。
4. 报 `ee_before`、`ee_shaped`、`ΔEE`（带符号）与相对幅度 `|ΔEE|/ee_before`；方向由带符号的 `ΔEE` 决定，不得只报相对幅度。
5. 若任一侧饱和、平相位同窗能量 ≤ 0、或平相位与整形帧的曝光归一总光量比超出 0.6–1.6，则 EE 记为 `available=false`，不得套用历史值：`docs/dev/unified_shaping_measurement_standard_20261201.md:149-151`。

### 4.3 CV 的位置

CV 只作为图像项报告，不单独判成功。统一口径明确规定：C 未通过时，A/B 的改善不得写成效率提升，因为「变暗可以改善 CV」：`docs/dev/unified_shaping_measurement_standard_20261201.md:166`。前次实测正是 CV 从 3.7628 改善到 3.4104、但 EE 下降 2.52%，因此 CV 改善不能救回失败的能量项：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:16`、`:69-72`。

---

## 5. 测量口径

1. **ROI**：40×40，中心取 before 变体实测质心；两变体共用同一盒，不允许按各自质心分别平移。ROI 的盒坐标、中心、漂移必须写入采集记录：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:42-43`。
2. **曝光**：同一次配对的两变体曝光请求值与设备回读值必须一致；跨曝光比较前必须按 counts/ms 归一，且总光量比必须落在 0.6–1.6：`docs/dev/unified_shaping_measurement_standard_20261201.md:144`、`:149`。
3. **暗场**：每帧扣除同曝光的暗场；暗场与参考漂移的口径见 `docs/dev/unified_shaping_measurement_standard_20261201.md:136-151`。没有暗场时 EE 不可判定，不得用「未扣除也差不多」代替。
4. **位深与画幅**：必须与检查点一致（12 bit、全幅 2592×1944）；8 bit 或半幅帧只能作为执行偏差记录，不能作为效果证据：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:91`。
5. **不可判定是一等结果**：出现 `available=false` 或 `verdict=undecidable` 时，必须写中文理由，不得插值、裁剪或换分母凑数：`docs/dev/unified_shaping_measurement_standard_20261201.md:17-18`。
6. **差分项**：本配对只有「before → shaped」两个状态，不含同方向同幅值的 ± 扰动结构，因此差分项（`diff_cosine`、`β`、`diff_snr`、两块一致性）只能标 `not_applicable`；若要产出差分项，必须另立独立 ABBA 会话，不得用模型预测差分替代实测差分：`docs/dev/unified_shaping_measurement_standard_20261201.md:162`、`:170`；`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:17`、`:76`、`:78-79`。

---

## 6. plan-only 自检命令

plan-only 模式只校验参数、检查点与分析窗口，不导入驱动、不占用设备：`scripts/slm/continuous_shaping_run_20261128.py:12-14`、`:1247-1263`；退出码由 `return 0 if ok else 2` 给出：`:1310`。

### 6.1 样例命令（沿用 Step C 的拟合窗口）

```powershell
.venv\Scripts\python.exe scripts/slm/continuous_shaping_run_20261128.py `
  --checkpoint data\debug\grid1920_recalibration_20261203\delivery1920_lowfreq `
  --grid-size 1920 --centre-x 1226 --centre-y 1105 --span 12 `
  --allow-target-below-psf
```

- 2026-12-09 离线实测：**exit 0**；输出 `mode="plan"`、`execute=false`、`checkpoint_exists=true`、`waypoints=3`。
- 若去掉 `--allow-target-below-psf`，同一命令 **exit 2**，`psf_reject` 为「目标 CV 1.957 > 窗口可达上限 0.716」。该拒绝是模型在 ±12 窗口内对默认目标的可达性判断，不是命令解析失败；是否接受该 override 必须作为预注册决定写清，不能默认跳过。

### 6.2 样例命令（效果验证的几何窗口）

```powershell
.venv\Scripts\python.exe scripts/slm/continuous_shaping_run_20261128.py `
  --checkpoint data\debug\grid1920_recalibration_20261203\delivery1920_lowfreq `
  --grid-size 1920 --centre-x 1237.6677 --centre-y 1098.3303 --span 262 `
  --final-hw 20 --final-hh 20 --steps 1 --allow-target-below-psf
```

- 中心取模型原点加注册位移（1228.3177 + 9.35，1100.1403 − 1.81）：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:28-32`。
- 2026-12-09 离线实测：**exit 0**；输出 `mode="plan"`、`execute=false`、`waypoints=2`。
- 该命令只证明参数可解析、检查点可读、窗口可构造；不证明模型在 524×524 窗口内已达到效果判读所需的精度。`psf_reject` 仍会记录「目标 CV 41.688 > 可达上限 17.746」，必须原样保留在会话记录中，不得删除或改写。

---

## 7. 失败即停矩阵

| 失败项 | 触发条件 | 处置 | 禁止动作 |
|---|---|---|---|
| 能量硬门 | shaped 的 40×40 EE < before | 立即停手；记录带符号 `ΔEE`、相对幅度、总能量；判「本配对未通过验证」 | 不重定阈值、不放宽门禁、不改口为「部分有效」 |
| EE 不可判定 | 饱和、平相位同窗能量 ≤ 0、光量比越界、无暗场 | 记 `available=false` + 中文理由；本次配对作废 | 不用历史值补、不换分母凑数 |
| 模型契合 `corr` | 实测 `corr < 0.90` | 该路径点 `waypoint_blocked`，停止该路径点；不进入下一路径点 | 不把模型预测分数当实测分数 |
| 模型契合 `rel_l2` | 实测 `rel_l2 > 0.50` | 同上 | 同上 |
| 平场防骗 | 实测 `cv_field < min_cv_field` | 判「平场骗高相关」，停止判读 | 不把高 `corr` 当整形成功 |
| 饱和 | 饱和像素 ≠ 0 | 停；降曝光后重采整对 | 不用饱和帧算 EE/CV |
| 参考漂移 | > 1 px | 停；重新定位 ROI 后重采整对 | 不按各自质心分别平移后强行配对 |
| 帧间起伏 | > 3% | 停；先排查面板/驱动/曝光稳定性 | 不用起伏超限的帧组下结论 |
| 能量不可分辨 | 相对强度变化 < 0.2% | 判「EE 差异不可判定」，不算通过 | 不把噪声当改善 |
| 画幅/位深不符 | 非全幅或非 12 bit | 停；复位 binning 后重采 | 不用半幅/8 bit 帧作效果证据 |
| 差分项缺失 | 无独立 ± 扰动 ABBA 会话 | 标 `not_applicable` | 不用模型差分替代实测差分 |
| 设备纪律 | 锁残留、进程残留、冷却不足 | 停；等待或人工处置 | 不杀进程、不绕过锁 |

判据来源：`report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md:36-44`；`docs/dev/unified_shaping_measurement_standard_20261201.md:149-151`、`:181-183`；`scripts/slm/continuous_shaping_run_20261128.py:1183-1189`；`src/ao_shaping/gui/slm/continuous_shaping.py:1655-1658`。

---

## 8. 红线与注意事项

1. **不复用旧检查点**。不得回到低频结构项之前的旧检查点重跑本次实验；本次模型基线固定为 `delivery1920_lowfreq`。旧检查点的口径问题已由低频结构重拟合解除，见 `report/shape_trials/lowfreq_structure_refit_20261203.md:16-24`、`:42`。
2. **不复用旧帧**。2026-12-07 配对帧、Step C 帧、以及任何历史 before 帧都不得作为本次 before 或 shaped 证据；本次必须新目录、新采集。
3. **不把模型一致性当效果结论**。离线 `corr` / `rel_l2` 与部署端逐位一致只证明模型口径，不证明能量搬移；代理模型对实测 EE/CV 的失真已有实测记录：`docs/dev/agent_notes_20261208.md:33`。
4. **不假定 `shared_1920_formatted.csv` 存在**。全库检索零匹配；交付数据源是 `calib1920/manifest.json` 加 22 个 `sample_*.npz`。任何以该 CSV 为前提的计划或脚本必须先澄清，不能默认它有。
5. **不盲改 `--span`**。Step C 的 `--span 12` 是模型—实测一致性拟合窗口；`beam_waist_panel_px=524.0` 是模型高斯腰斑；`aperture_radius_panel_px=262.0` 是硬边受照孔径半径。三者语义不同，不能因为「窗口装不下目标」就互相替换：`docs/dev/pupil_b_shortloop_checklist_20261203.md:46`；`docs/dev/next_experiment_plan_20261203.md:36`；`scripts/slm/continuous_shaping_run_20261128.py:124-128`。
6. **不改阈值**。`corr ≥ 0.90`、`rel_l2 ≤ 0.50`、EE ≥ before、无饱和、漂移 ≤ 1 px、起伏 ≤ 3%、能量可分辨 ≥ 0.2% 全部预注册冻结；执行中不回改，也不用 holdout 结果反推阈值。
7. **不改生产代码**。本次只做实验与判读；不修改拟合模块与并行拟合模块（属其他车道未提交改动），不做损失重构、不做模型重拟合。
8. **不把 CV 改善写成成功**。CV 改善只能作为图像项报告；能量项未过时，不得写「有效」或「效率提升」：`docs/dev/unified_shaping_measurement_standard_20261201.md:166`。
9. **设备纪律**。执行前明确报告 SLM / CCD / 激光占用；执行中不杀非本会话进程、不绕过设备锁；执行后正常关闭并保留最后一帧、不回零、不改激光状态：`report/shape_trials/stepC_closed_loop_acceptance_20261203.md:10`、`:30`。
10. **前次失败的偏差必须复述，不能隐藏**。2026-12-07 的采集为 8 bit、半幅 972×1296（binning=2 残留），与检查点的 12 bit、全幅 2592×1944 不一致；该偏差不改变「EE 失败」的裁定，但会限制对失败机理的归因：`report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md:91`。

---

## 9. 执行前置清单（逐项打勾后才可申请设备）

- [ ] 检查点确认：`delivery1920_lowfreq`，`selected_stage=full`，离线 `corr=0.9384` / `rel_l2=0.3283`。
- [ ] 画幅/位深确认：全幅 2592×1944、12 bit，binning=1；若设备不支持则停，不改用半幅凑数。
- [ ] 暗场确认：本次会话同曝光暗场已采并落盘。
- [ ] 窗口确认：相位设计窗口覆盖 40×40 判读 ROI；窗口语义与 `beam_waist_panel_px` 的区别已写入会话记录。
- [ ] 目标确认：主目标与至少 1 个 holdout 目标均已预注册；holdout 不参与优化与阈值选择。
- [ ] plan-only 确认：§6 命令退出码为 0；`psf_reject` 原样保留。
- [ ] 判据确认：§4 硬门与 §7 失败即停矩阵已冻结，执行中不回改。
- [ ] 设备确认：无锁残留、无进程残留、SLM 冷却间隔 ≥ 220 s。

---

## 10. 证据索引

| 用途 | 文件 | 关键行 |
|---|---|---|
| 检查点参数 | `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/result.json` | 2、5、18-36 |
| 检查点冻结参数 | `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/frozen_parameters.json` | 2、24-49 |
| 离线阶段选择与门禁 | `data/debug/grid1920_recalibration_20261203/delivery1920_lowfreq/adaptation.json` | 2-3、23-24、43-44 |
| 低频结构重拟合验收 | `report/shape_trials/lowfreq_structure_refit_20261203.md` | 18-24、42、44、45 |
| 统一测量口径 | `docs/dev/unified_shaping_measurement_standard_20261201.md` | 17-18、136-151、161-166、181-183 |
| Step C 命令与协议 | `report/shape_trials/stepC_closed_loop_acceptance_20261203.md` | 10、16-24、30 |
| 前次配对失败与偏差 | `report/shape_trials/closed_loop_shaping_ab_20261207/closed_loop_shaping_ab_20261207.md` | 14-18、26-45、53-57、69-79、91 |
| 下一阶段硬门 | `docs/dev/next_experiment_plan_20261203.md` | 19、36、67 |
| 几何语义 | `docs/dev/pupil_b_shortloop_checklist_20261203.md` | 21-22、46 |
| 低频自由度语义 | `report/beam-shaping/logs/archive/bandlimited_collapse_analysis.md` | 103-123 |
| 代理模型失真 | `docs/dev/agent_notes_20261208.md` | 33-34 |
| 实机入口与判据 | `scripts/slm/continuous_shaping_run_20261128.py` | 12-14、124-128、1183-1189、1247-1263、1306-1310 |
| 判据 AND 实现 | `src/ao_shaping/gui/slm/continuous_shaping.py` | 1643-1645、1655-1658 |
| 禁止误引项 | `scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py` | 11、59 |
