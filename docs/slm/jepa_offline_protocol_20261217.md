# JEPA 离线仿真实验协议（已冻结 v1.1）

**状态**：**已冻结（2026-12-18）**。冻结前按 `docs/slm/jepa_task_a_baseline_note_20261217.md` 的实测证据修正了三处口径（§3.1 目标族与尺寸档、§3.2 teacher 预算归属、§3.3 主指标改为 `shape_sum_delta`），并回写 §10 接口审计结论。冻结后本文件的判据与划分不得放宽；任何改动视为新实验，需新开目录。
**冻结依据（2026-12-18 裁定，v1.2）**：任务 A 的划分冻结只以 `split_sha256` 为准（见 §5），早期记录的 `table_sha256 = 90bdb9aa…` 作废；本修订不放宽任何判据、划分或预算。
**范围**：纯离线仿真。不连接、不占用、不标定任何真实 SLM / CCD / DM / 激光设备；不修改既有实验数据、既有冻结判据、其他车道的未提交改动。
**定位说明**：本文件是离线仿真实验协议，不涉及设备采集，故不按 `docs/dev/plans/README.md` 的“计划必绑 GitHub issue”规则登记；设备类计划仍按该规则执行。

## 0. 研究假设与证伪判据（预先登记）

一手调研（[jepa_sota_survey_20261217.md](jepa_sota_survey_20261217.md)）未发现任何面向 optical/AO 的 JEPA 变体；JEPA 在潜空间预测并刻意丢弃像素细节，而本任务要求 `|FFT(SLM 场)|²` 的逐像素强度精度。据此预先登记两条互斥假设：

- **H1（适用）**：JEPA 表征或潜世界模型在至少一项任务的主指标上，相对同预算传统基线有可统计分辨的优势（逐样本配对符号翻转检验，Holm 校正后 `p < 0.05`，且 Cohen's dz ≥ 0.3）。
- **H0（不适用）**：JEPA 相对基线无优势或在指标上显著更差，优势不存在；其失败主要体现为形状判别尚可、逐像素强度/能量集中度显著退化。

**证伪规则**：若 H1 在两任务上均不成立，则结论写“在本算力与数据规模下未证实 JEPA 的性能优势”，不得改口径事后翻案；若 H0 成立，仍需报告 JEPA 可作为低成本形状诊断工具的可能性（单独指标，不并入主判据）。

**选型与许可约束**（已抽查复核）：

- `facebookresearch/vjepa2` 的 `LICENSE` 原文确为 MIT（已直接抓取核验），是唯一可商用且提供公开权重的系列；I-JEPA / V-JEPA / LeJEPA 仓库均为 `CC BY-NC 4.0`，本工作仅作研究用途，涉及商用需另行确认。
- arXiv:2610.36493 的 `AC-JEPA` 是 **Anchored Cross-Modal**（视觉→符号翻译），并非 action-conditioned；动作条件世界模型来自 V-JEPA 2-AC / VI / MA 等，且缺数据、缺算力、缺精度匹配，不进入本次实现。
- 本实现定位为**缩小规模复现 + 面向光学任务的适配**：手写小规模 I-JEPA 式 EMA 目标编码器 + 预测头，并做动作条件消融；不声称原始复现，也不使用预训练权重初始化主结果（避免把自然图像先验混入物理结论）。冻结的 V-JEPA 2 ViT-B/16（80 M）仅作为可选的外部表征探针，若做须单列为诊断臂，不进主比较。

## 1. 研究问题

在 AO-Shaping 的两个代表任务上，JEPA 系列自监督表征 / 潜空间世界模型相对传统方法与现有监督学习基线，是否存在**可统计分辨**的性能或样本效率优势：

- **任务 A（2f SLM 远场整形）**：给定目标光斑形状，求 SLM 相位，使 CCD 远场帧匹配目标。
- **任务 B（DM 无波前校正）**：在湍流扰动下，仅凭远场强度观测量驱动变形镜电压，最大化 Strehl / 桶内能量。

两任务共用一套冻结的划分、指标与统计口径；结论分别报告，不合并成一个总分。

## 2. 复用优先清单（已第一手核验）

| 用途 | 复用件 | 核验状态 |
|---|---|---|
| 2f 可微正向模型 | `ml.sim2f.Sim2f`（`forward(phase)->(B,1,ccd_px,ccd_px)`，`pupil_mask`/`nominal_illumination`/`zernike_basis` 为属性） | 已核验：`grid=128`、`ccd_px=256`、`exposure_ms=0` 时 `forward` 返回纯强度；瞳面掩膜 7232 px（半径约 48 px，`pupil_fill=0.75`） |
| 2f 配置与像差 | `ml.sim2f.Sim2fConfig`、`OpticsErrors`、`draw_aberration` | 已核验字段存在（`errors.slm_zernike`、`zero_order_eta`、`phase_blur_px` 等） |
| 光束指标 | `ml.zernike.metrics`（`per_sample_beam_metrics`、`roi_shape_terms`、`summarise_beam_metrics`） | 已核验符号存在；`per_sample_beam_metrics` 返回 `correlation`/`efficiency`/`centroid_offset_px`/`spot_diameter_ratio`/`peak_ratio` 等，按单位总和归一化，尺度无关 |
| 统计口径 | `ml.zernike.eval_stats`（`paired_comparison`、`sign_flip_pvalue`、`holm_bonferroni`、`min_attainable_pvalue`、`cohens_dz`、`skill_scores`、`seed_agreement`、`aggregate_by_arm`、`iter_paired_diffs`） | 已核验符号存在；**不新写统计代码** |
| DM 电压→瞳面相位 | `ao_shaping.drivers.sim.dm_optics.SimDmOptics`（可分离高斯影响力函数，`opd_um = stroke_um * v / v_max`，0 V 为平场，量程 `V_Min=-300`/`V_Max=499` 非对称） | 已核验文件与单位链（详见 `src/ao_shaping/drivers/sim/AGENTS.md`） |
| 湍流扰动 | `ao_shaping.drivers.sim.disturbance.SimDisturbance`（`none`/`static`/`dynamic`，raw 弧度相位） | 已核验存在；报告一律引用实测 σ，不用解析式反推 |
| 既有监督基线 | `ml.sim2f`（teacher + 摊销 U-Net）、`ml.shaping`（physics/models/dataset/train/evaluate） | 已核验包结构；具体入口待接口审计确认 |

**明确不复用**：

- `SimulatedWFS` 不作为波前真值来源（其模式间串扰实测达 83%，只能跑控制环、验符号，不能当基准）。任务 B 的“无波前”设定本来就不允许使用 WFS 观测量，评估用真值仅来自注入的仿真扰动，且只用于打分。
- `slm_shaping_bench` 的 `cn2` 是死配置（`forward_intensity` 从不调用 `turbulence_phase`），不作为湍流实验后端。

## 3. 任务 A：2f SLM 远场整形

### 3.1 数据生成（离线）

1. 目标族：`square`、`rect`、`disc`、`ring`、`cross`、`two_spot`、`triangle`、`ellipse` 共 8 族，每族 3 档尺寸（`small` 0.12–0.19、`medium` 0.22–0.31、`large` 0.32–0.44 × `ccd_px=256`），共 24 个 `(族, 尺寸档)` 格子；目标掩膜在 CCD 坐标系定义，几何参数随划分文件冻结。`triangle`/`ellipse` 掩膜的最细特征若低于 `mask_target` 的 24 px 下限（本台 PSF 的 FWHM），几何按 5% 步进放大到被接受，并把实际尺寸与放大倍数记入场景 `geometry`。
   - 冻结时更正：草案曾写「6 族 × 3 档」，代码实际为 8 族（多出 `rect` 与 `cross`）且原只有 `small`/`large` 两档；按冻结决策补齐 `medium` 档与 `ring` 族，`split_of` 使 test 覆盖全部 8 族。
2. 教师相位：对每个目标用可微物理优化（`Sim2f` 反向传播）求 `phi_teacher`，固定迭代数与学习率，保存为资产。直接复用 `ml.sim2f.Teacher` + `TeacherConfig(iters=300)`（审计确认，见 §10）。实测成本：RTX 5080 Laptop（与其他车道共享）每标签 1.52 s，1800 个标签约 45.6 min，该成本计入**数据生成阶段**，不占单臂 10 分钟预算；A4 监督 U-Net 的训练集标签按 1800 标签规划（只来自 train 划分）。
3. 观测帧：`frame = Sim2f.forward(phi, aberration=eps_i, detector=True)`，其中 `eps_i` 为按种子抽样的像差（`draw_aberration`，固定 `rms_rad` 与 `n_max`），并叠加固定探测器噪声配置。
4. 样本三元组：`(target_mask, frame, phi)`。JEPA 只用 `frame`（及可选 `target_mask`）自监督；`phi` 只作为监督臂的标签与评估上界。

### 3.2 对照臂（冻结）

| 臂 | 说明 | 在线可用信息 |
|---|---|---|
| A0 平场 | 不做整形 | 无 |
| A1 GS | Gerchberg-Saxton，固定迭代数 | 目标 + 正向模型 |
| A2 SPGD | 无模型随机并行梯度下降，固定评估预算 | 仅远场帧 |
| A3 可微物理优化 | 直接对 `Sim2f` 反传（教师本身，**上界参考**；标签生成成本单列于数据生成阶段，见 §3.1） | 目标 + 正向模型 |
| A4 监督 U-Net | `ml.sim2f` 既有摊销学生（标签即 A3 的 1800 条教师标签） | 目标 |
| A5 JEPA-表征 + probe | JEPA 自监督预训练 → 冻结编码器 → 线性/注意力 probe 出相位或 Zernike 系数 | 帧（+目标） |
| A6 JEPA-世界模型 + MPC | 潜空间预测 + 滚动优化选相位 | 帧（+目标） |

A5/A6 与 A1–A4 的差异必须能被消融拆开：去掉 EMA 目标编码器、去掉动作条件、去掉物理先验，各一档。

### 3.3 指标（冻结）

主指标：`shape_sum_delta = shape_sum − target_shape_sum`（`ml.zernike.metrics.roi_shape_terms` 原生返回，越接近 0 越好；配对比较中同一场景的 `target_shape_sum` 为常数，故其逐样本差值等价于 `shape_sum` 的差值）。**并列报告**（不做等权合成排序）`pib_term`（ROI 内能量占比，越高越好）与 `uniformity`（`rms_pib_terms` 的 `rms_term = 1 − u/(1+u)`，越高越均匀）。次指标：`correlation`、`centroid_offset_px`、`spot_diameter_ratio`、`peak_ratio`、`efficiency`。

冻结原因（实测，36 个 test 场景均值）：flat 的 `pib_term` 0.9893 / `uniformity` 0.3042、GS 60 迭代 0.3512 / 0.7431、teacher 300 迭代 0.8822 / 0.5968、目标自身 1.6061；等权 `shape_sum = pib_term + uniformity` 会让「pib 满分但极不均匀的平场」（1.2934）排在「均匀但搬走窗口内光的 GS」（1.0943）之前，系统性偏袒不整形的解。

以上项来自 `ml.zernike.metrics.roi_shape_terms(...)` 与 `per_sample_beam_metrics`；**不自造口径**。闭环臂另报 `iters_to_threshold`（首次达到 `shape_sum_delta >= 0.9 × teacher_shape_sum_delta` 的评估次数）与 `final_shape_sum_delta`。

零级扣除口径只能作为诊断并列，不得用于推翻主判据。

## 4. 任务 B：DM 无波前校正

### 4.1 环境

- 瞳面相位 = `SimDmOptics.phase(v)` + `SimDisturbance.phase()`（静态与动态两档）。
- 观测量：远场强度帧（可含探测器噪声），**不含** WFS slope、不含注入相位真值。
- 动作：DM 电压向量，裁剪到设备真实量程（非对称，负向半程短于正向）。

### 4.2 对照臂（冻结）

| 臂 | 说明 |
|---|---|
| B0 0 V 平场 | 无校正 |
| B1 SPGD（PIB 目标） | 既有 `optimizer/wfless` 口径，固定评估预算 |
| B2 随机搜索 | 同预算随机扰动，检验目标函数是否真有梯度信号 |
| B3 AC-JEPA 潜世界模型 + 规划 | 动作条件潜转移 + 滚动规划 |
| B4 消融：无动作条件 JEPA | 只预测未来帧、不做动作条件 |

### 4.3 指标（冻结）

主指标：Strehl（由注入真值算，仅评估）；次指标：桶内能量占比、残差 RMS（rad）、`iters_to_threshold`。评估真值只出现在打分函数中，控制器代码路径不得读取。

## 5. 数据划分与冻结

- 划分键：`(target_family, size_tier, aberration_seed)`；`split_of(family_index, size_index)` 在 RNG 抽样之前按 `(族, 尺寸档)` 格子整体分配（不拆格），24 格中 12 格进 train、12 格进 test，因此 test 覆盖全部 8 族，且同一族的 train/test 尺寸档互不相同；`test` 只在最终评估调用一次。
- 划分结果写 `splits.json`，并记录**冻结依据** `split_sha256`（由 `TaskAEnv.split_sha256()` 按 `index|family|size_tier|split|phase_seed` 重算，任何进程可独立复核）；`splits.json` 每次导出时的 `table_sha256`、`labels_seed<K>.npz` 的 `sha256` 与文件摘要只作为该次产物的校验值，**不作冻结依据**。冻结后任何改动视为新实验，需新开目录。
- 任务 A 冻结依据为 `split_sha256 = f38ea50b6bbb94e85665de83ba542f2b9980135410255dc5da195b1279c7d6bd`（seed 0），与 `labels_seed0.npz` 内嵌 `sha256` 字段一致；seed 1–4 各自的 `split_sha256` 同样以 `splits.json` 记录值为准。早期记录的 `table_sha256 = 90bdb9aa…` 已作废：它对应的产物不复存在，且其键集合未在代码中固定，无法独立复核。
- 随机种子：`{0,1,2,3,4}` 共 5 个，覆盖初始化、数据顺序、像差抽样、探测器噪声。
- 配对方式：同一 `(目标, 像差种子, 探测器种子)` 下各臂共享输入，逐样本配对求差。

## 6. 统计口径

- 配对差 → `eval_stats.paired_comparison`（符号翻转精确置换 p 值 + Cohen's dz）。
- 多臂多重比较 → `eval_stats.holm_bonferroni`。
- `n=5` 时 `min_attainable_pvalue(5)=0.0625`，因此**任何 p < 0.05 的结论在 5 个种子下不可能达成**；报告必须显式声明这一点，改用效应量 + 逐样本配对（样本数远大于 5）作为主证据，种子层面只报 `seed_agreement`。
- 显著性只在逐样本配对（`n` = 测试样本数）上宣称，不把 5 个种子的均值当作 `n=5` 的样本做检验。

## 7. 计算预算

- 硬件：单张 RTX 5080 Laptop 16 GB，与其他车道共享（实测占用约 8.2 GB、利用率约 61%）。所有训练配置必须能在**独占时 10 分钟内**跑完，且提供 `--device cpu` 降级路径。
- 模型规模：JEPA 编码器限制在 1–4 M 参数（ViT-tiny 量级以下），patch 16、输入 128×128 或 256×256。
- 单次实验记录：配置、种子、耗时、峰值显存、指标原始值，落 `data/debug/jepa/<run_id>/`。
- 总量上限：任务 A + 任务 B 全部臂 × 5 种子，GPU 总时长不超过 6 小时；超出则缩减臂数或样本数，并在报告中说明缩减依据。

## 8. 禁止事项

1. 不连接真实设备；`AO_OOPAO_BACKEND`、CuPy 相关路径按仓库既有纪律处理，不在 import 期引入。
2. 控制器不得使用实机不可获得的仿真真值（注入相位、真实 DM 电压目标、湍流屏原始数组）。
3. 不修改既有冻结判据、既有报告数值、既有 `data/` 产物。
4. 不在共享工作树里 `git checkout -- .`、不 `git add -A`；提交只用 `git commit --only -m "..." -- <本车道路径>`。
5. 不新增第三方依赖；JEPA 实现用仓库现有 torch 手写，不引入 `timm`/`transformers`/`einops`。

## 9. 产出与验收

- 代码：`src/ml/jepa/`（库）+ `scripts/ml/jepa/`（入口）+ 对应测试。
- 数据：划分文件、教师相位资产、原始指标 JSON/CSV，落 `data/debug/jepa/`。
- 报告：`report/shape_trials/jepa_offline_20261217/`，简体中文，含摘要、方法、仿真设置、结果（图 + 表）、讨论、结论、复现命令；按 `docs/dev/report_provenance.md` 登记到 `provenance.py::REPORTS` 后同步索引。
- 验收：任一结论都能用一条命令从冻结配置重跑；报告里每个数字都能追到 `data/debug/jepa/` 下的原始产物。

## 10. 待接口审计确认项

以下条目为接口审计结论（证据见 [jepa_sim_audit_20261217.md](jepa_sim_audit_20261217.md)）：

- [x] 任务 A 的 teacher 相位生成直接复用 `ml.sim2f.Teacher` + `TeacherConfig(iters=300)`（`teacher.optimise(target, support=...)`），不另写脚本；标签成本计入数据生成阶段。
- [x] 任务 B 的远场帧统一用 `SimPibSystem.far_field()`（DM 相位与扰动叠加后归一化到峰值≈100 的相机灰度，与硬件计数/曝光参考一致）；与直接 `SimDmOptics.phase()+FFT` 的 raw 强度口径不同，报告中并存时须注明，不混用。
- [x] 既有监督基线与权重：`ml.sim2f` 摊销学生入口 `build_unet(cfg, sim_cfg, ...)`，`ml.shaping` 入口 `build_phasor_unet(...)`；既有权重 `runs/sim2f_fair/train/model_best.pt`、`runs/sim2f_smoke800/train_c/model_best.pt` 属既有实验，不作本实验基线权重，本实验按冻结配置重新训练 A4。
- [x] `ml.zernike.metrics` 中 ROI 版本指标已确认为 `roi_shape_terms` → `pib_term` / `uniformity` / `shape_sum` / `shape_sum_delta`（内部调 `ao_shaping.utils.image.target.metrics.rms_pib_terms`，`pib_term` 为 ROI 内能量占比，`uniformity = 1 - u/(1+u)`，二者越大越好）。
- [x] 冻结决策记录（用户确认，2026-12-18）：①主判据 `shape_sum_delta`，`pib_term` 与 `uniformity` 并列；②teacher 标签生成 45.6 min 计入数据生成，训 1800 标签，A3 标上界参考；③补 `ring` 族与 `medium` 档，8 族 × 3 档，`split_of` 使 test 覆盖全部族。
