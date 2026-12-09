# Phase B：物理修正候选矩阵的离线评估与裁定

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/phase_b_adjudicate_20261209.py`](../../../scripts/slm/phase_b_adjudicate_20261209.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/phase_b_adjudicate_20261209.py --root data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209 --out data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209\phase_b_decisions.json`
> **数据/关联脚本**: [`scripts/slm/phase_b_run_candidates_20261209.py`](../../../scripts/slm/phase_b_run_candidates_20261209.py)
> **数据/关联脚本**: [`scripts/slm/phase_b_run_remaining_20261209.py`](../../../scripts/slm/phase_b_run_remaining_20261209.py)
> **数据/关联脚本**: [`scripts/slm/phase_b_correction_eval_20261209.py`](../../../scripts/slm/phase_b_correction_eval_20261209.py)
> **数据/关联脚本**: [`scripts/slm/phase_b_candidates_figure_20261209.py`](../../../scripts/slm/phase_b_candidates_figure_20261209.py)
> **数据/关联脚本**: [`tests/ao_shaping/algorithm/signal_processing/test_phase_b_compatibility.py`](../../../tests/ao_shaping/algorithm/signal_processing/test_phase_b_compatibility.py)
> **运行环境**: 离线（未开 SLM / CCD / 激光，不占 bench.lock；只读已落盘的 refit 检查点与数据集）
> **说明**: 验证 FrozenDefocusForward 的物理约定候选修正（phase_sign／center_padded／phase_gain／registration_scale／sigma_ccd_px／硬边光瞳门控 R）。8 个候选 refit 逐项裁定：C1 phase_sign=-1 方向 42/42 翻正但中位 0.4697<0.50 单模门禁、部署前向 l2/cv 变差→拒绝默认保留候选；C2/C3/gain/reg 弱支持不翻转；C4 sigma=3.624 退化拒绝；C5 光瞳门控在 128 网格中心小命令下与 C3 逐位恒等（max|diff|=0），R=262 未复现亦未证伪、离线不可裁定。全部新增字段缺省关闭，缺省行为逐位不变。未 commit、未开设备。报告页面：http://127.0.0.1:3425/a/cvfiixfx763qwica5ogzbs2prq/
<!-- provenance:end -->

- 日期：2026-12-09
- 阶段：Phase B（离线评估，不开 SLM / CCD / 激光，不占 bench.lock）
- 组件：`FrozenDefocusForward`（transfer shaping 前向组件）
- 基座：`20261124_transfer_geometry_v1/fit_baseline/frozen_parameters.json`（SHA256 前缀 `927ac13f…`）
- 数据集：`…/refit_forward_20261207/dataset`（161 train / 7 validation / 10 calibration，full_scale=4095）

---

## 摘要

本报告把用户分析中提出的每一项"物理修正"做成**默认关闭的可选字段 + 可测候选**，在离线数据集上逐项 refit 与评估，用数据裁定采纳 / 拒绝。

**核心结论（三项诚实发现，与用户分析有出入）：**

1. **相位极性（phase_sign=−1）存在两条口径的冲突**：训练路径（`PhysicalForwardFit`）三项指标全改善（corr 0.9652→0.9731），但部署前向路径（`FrozenDefocusForward`）的 `relative_l2` 与 `cv_abs_error` 反而变差（0.1548→0.1676、0.0337→0.0741）。方向梯 42/42 翻正（中位 +0.4697），但**低于 0.50 的门禁**——方向正确但强度未过线。故**不作为默认开启**，列为下一次硬件同相位复采的首选候选。

2. **光瞳门控（pupil gate）在本数据集上是逐位恒等（no-op）**：R=240 / 250 / 262 / 270 四种半径，`max|diff| = 0`。本验证集 7 条全部是中心小命令（同一 Zernike 幅值 +0.10），无法激励门控裁剪。**离线无法裁定**，需硬件全面板命令复采。

3. **布局 / 增益 / 配准在本验证集上不可分**：C2（center_padded）、C3、C4g0.5、C4g1.5、C4r1.05 的部署前向指标都在 ±0.004 `rel_l2` 内，处于 7 行单幅值集的噪声量级。只能记为"弱支持"，不翻转默认。

**采纳 / 拒绝一览：**

| 候选 | 内容 | 部署前向 corr / l2 / cv（中位） | 裁定 |
|---|---|---|---|
| C0 | 基线（未修正） | 0.9876 / 0.1548 / 0.0337 | 参考 |
| C1 | phase_sign=−1 | 0.9878 / 0.1676 / 0.0741 | **拒绝（保留候选）** |
| C2 | center_padded | 0.9882 / 0.1520 / 0.0424 | 弱支持 |
| C3 | C1+C2 | 0.9882 / 0.1521 / 0.0424 | 弱支持 |
| C4 | C3 + PSF σ 拟合 | 0.9876 / 0.1551 / 0.0453 | **拒绝** |
| C4g0.5 | C3 + gain 0.5 | 0.9882 / 0.1521 / 0.0423 | 弱支持 |
| C4g1.5 | C3 + gain 1.5 | 0.9882 / 0.1520 / 0.0426 | 弱支持 |
| C4r1.05 | C3 + reg 1.05 | 0.9885 / 0.1513 / 0.0421 | 弱支持 |
| C5（R240–270） | C3 + 光瞳门控 | 0.9882 / 0.1521 / 0.0424 | **离线不可裁定** |

**最终落地的默认关闭字段**：本轮没有任何一项被证明应作为新默认开启。全部候选字段保持缺省关闭（phase_sign=+1、command_panel_layout=control_grid、phase_gain=1.0、registration_scale=1.0、sigma_ccd_px=0.0、pupil_gate=None）。

---

## 1. 方法

### 1.1 候选矩阵与基座

从 refit 基座 `927ac13f…`（非 latest）出发，逐项叠加候选修正并 refit：

| 候选 | 叠加字段 | 是否 refit |
|---|---|---|
| C0 | 无（基线） | 是 |
| C1 | `phase_sign=−1` | 是 |
| C2 | `command_panel_layout=center_padded` | 是 |
| C3 | `phase_sign=−1` + `center_padded` | 是 |
| C4 | C3 + `learn_psf`（拟合 CCD PSF σ） | 是 |
| C4g0.5 / C4g1.5 | C3 + `phase_gain=0.5 / 1.5` | 是 |
| C4r1.05 | C3 + `registration_scale=1.05` | 是 |
| C5 | C3 + `PupilGate(centre=(1050,712.5), R)`，R∈{240,250,262,270} | 否（在 C3 checkpoint 上直接评估） |

每个候选 refit 后落盘 `frozen_parameters.json`（含 provenance），写入 `…/phase_b_candidates_20261209/<folder>/refit/`。

### 1.2 兼容性先行（缺省关闭）

所有新增字段缺省关闭。定向单测 `tests/ao_shaping/algorithm/signal_processing/test_phase_b_compatibility.py`（3 项）验证：

- 旧 JSON（无新键）加载后新字段取缺省值；
- 缺省下 `FrozenDefocusForward` 预测与旧模型逐位相同（max abs diff == 0）；
- `phase_sign` 写回往返一致。

**3 passed**（`--import-mode=importlib`）。此外 C0 refit 产物与原始 refit（`7ddac362`）对比：**只差两个新键**（`/phase_sign`、`/phase_sign_scope`），所有共享值逐位相同，`shared_values_identical=true`。证明"缺省关闭"成立，未改变旧行为。

### 1.3 两条指标口径

- **refit 路径**：`PhysicalForwardFit.prediction()` + conv2d（训练时的自报指标，`metrics.refit.validation`）。
- **部署前向路径**：`FrozenDefocusForward.predict()`（成交付前向组件，评估脚本用它）。

两者口径不同，报告**并列出**，不合并成一个数字。C0 参考：refit corr 0.9652 vs 部署前向 0.9876（FrozenDefocusForward 的验证集整体更高）。

### 1.4 评估口径

- 7 条 validation（p06_Z5–Z11，幅值 +0.10）的 `correlation` / `relative_l2` / `cv_abs_error` 中位与范围。
- 诊断：预测两两 NCC 中位 vs 实测两两 NCC 中位。
- 离线方向检查：42 对单模屏 ladder（三个文件 × 14 对），非翻转候选用 C0 方向值。
- 失败判据：validation 中位不改善或方向一致性降 → 拒绝。

### 1.5 方向梯

方向梯数据源（42 对，单文件 n=14 各中位 −0.4409 / −0.4964 / −0.4587，合并 42 对中位 **−0.4697**）：

- `issue234_single_mode_screen_20261107/direction_screen_20261107.json`
- `issue234_amp05_screen_20261107/direction_screen_amp005_M1_defocus.json`
- `issue234_amp02_screen_20261107/direction_screen_amp002_M1_defocus.json`

---

## 2. 结果

### 2.1 候选矩阵指标（图 1）

![图 1 候选矩阵：两条指标口径的 validation 中位](figures/fig_candidate_matrix.png)

**图 1**：Phase B 候选矩阵，两条指标口径（蓝=训练路径 PhysicalForwardFit，橙=部署前向 FrozenDefocusForward）的 validation 中位。(a) 相关中位（越高越好）；(b) 相对 L2 中位（越低越好）。

### 2.2 裁定表（每项独立裁定，拒绝也给数字）

| 候选 | 内容 | refit corr | 部署 corr | 部署 l2 | 部署 cv | 方向正比 | 裁定 | 理由 |
|---|---|---|---|---|---|---|---|---|
| C0 | 基线 | 0.9652 | 0.9876 | 0.1548 | 0.0337 | 0.000 | 参考 | 基线 |
| C1 | sign=−1 | 0.9731 | 0.9878 | 0.1676 | 0.0741 | 1.000 | **拒绝（保留候选）** | 方向 42/42 翻正但中位 +0.4697<0.50；refit 全改善但部署前向 l2/cv 变差（口径冲突） |
| C2 | center_padded | 0.9702 | 0.9882 | 0.1520 | 0.0424 | 0.000 | 弱支持 | 部署改善但 Δl2≈0.003 属噪声量级 |
| C3 | C1+C2 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 弱支持 | 与 C2 几乎相同，不可分 |
| C4 | +PSF σ | 0.9668 | 0.9876 | 0.1551 | 0.0453 | 1.000 | **拒绝** | σ=3.624 拟合，refit 与部署均较 C3 降 |
| C4g0.5 | +gain 0.5 | 0.9703 | 0.9882 | 0.1521 | 0.0423 | 1.000 | 弱支持 | 与 C3 几乎相同 |
| C4g1.5 | +gain 1.5 | 0.9701 | 0.9882 | 0.1520 | 0.0426 | 1.000 | 弱支持 | 与 C3 几乎相同 |
| C4r1.05 | +reg 1.05 | 0.9756 | 0.9885 | 0.1513 | 0.0421 | 1.000 | 弱支持 | 数据最佳（0.9756）但属敏感性扫描点，非原理性修正 |
| C5 | +门控 R262 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | **离线不可裁定** | 与 C3 逐位相同（max|diff|=0），门控不裁剪 |
| C5-R240 | +门控 R240 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 离线不可裁定 | 同上 |
| C5-R250 | +门控 R250 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 离线不可裁定 | 同上 |
| C5-R270 | +门控 R270 | 0.9702 | 0.9882 | 0.1521 | 0.0424 | 1.000 | 离线不可裁定 | 同上 |

> "方向正比" = 候选在 42 对方向梯上相关为正的比例（翻转候选=翻正占比，非翻转候选=C0 值 0.0）。

### 2.3 方向梯细节

- 翻转假设（phase_sign=−1）作用于全部 42 对：`c0_median_corr −0.4697`，`candidate_median_corr +0.4697`，`candidate_positive_fraction 1.0`。
- **门禁判定**：`candidate_clears_stored_bench_pass_band = false`——中位 +0.4697 < 0.50 门禁。
- 说明：center_padded 或单改 gain 的候选不翻转指令相位，其方向与 C0 相同，方向梯对该类候选不提供新信息。

### 2.4 光瞳门控逐位恒等

| 半径 R | max|diff| | mean|diff| | 恒等(<1e-6) |
|---|---|---|---|
| 240 | 0.000e+00 | 0.000e+00 | True |
| 250 | 0.000e+00 | 0.000e+00 | True |
| 262 | 0.000e+00 | 0.000e+00 | True |
| 270 | 0.000e+00 | 0.000e+00 | True |

**解释**：本验证集 7 条全部是中心小命令（幅值 +0.10 的 Z5–Z11），命令足迹被 `center_padded` 居中后落在光瞳盘内，光瞳外的区域无命令可裁。故门控在任何半径下都不改变预测。**要激励门控，需硬件采集合面板命令（边缘命令落在光瞳外）**。

### 2.5 兼容性与复现证据

- 定向单测：`3 passed in 5.66s`（`--import-mode=importlib`）。
- C0 refit 与原始 `7ddac362` 差异：仅 `{/phase_sign, /phase_sign_scope}` 两个新增键，共享值逐位相同。
- 数据流：基座 `927ac13f…` → 候选 refit（`b66d0edd…` 为 C0）→ 部署前向评估 → `evidence.json` → `phase_b_decisions.json`。

### 2.6 计时

| 候选 | refit 耗时 |
|---|---|
| C0–C3 | 未记入 run log（有 provenance 时间戳） |
| C4（learn_psf） | 约 27 分钟（远慢于其余 ~9 分钟） |
| C4g0.5 | 540.6 s |
| C4g1.5 | 628.2 s |
| C4r1.05 | 544.7 s |

---

## 3. 讨论

### 3.1 为什么 phase_sign=−1 不落默认（与用户"已确证修正"不符）

用户分析称 phase_sign=−1 "已确证修正"。本次数据给出的判定是**方向正确但强度未过线**：

- 方向：42/42 翻正，方向一致性从 0.0 提高到 1.0——方向确实修正了。
- 强度：中位 +0.4697 **< 0.50 门禁**（存台基准 pass band）。方向梯绝对强度不足。
- 口径冲突：训练路径全改善（0.9652→0.9731），部署前向路径 l2/cv 变差。两条路径不一致，不能作为交付默认。

故 C1 判定为"**拒绝作为默认开启，保留为候选**"，列为下一次硬件同相位复采的首选。**phase_sign=−1 不应作为本轮的默认值落地。**

### 3.2 为什么 C2/C3 只能算弱支持

C2（center_padded）部署前向较 C0 改善（corr 0.9876→0.9882，l2 0.1548→0.1520），但：

- Δrel_l2 ≈ 0.003，处于 7 行单幅值（+0.10）验证集的噪声量级；
- C2 与 C3 几乎逐位相同（Δ<0.0001），说明本验证集对 layout 不敏感；
- 因此不能据本轮数据翻转默认，仅记为"弱支持"。

### 3.3 为什么 C4（PSF σ 拟合）被拒绝

- refit 路径 corr 从 0.9702（C3）降到 0.9668；
- 拟合 σ=3.624 px，但部署前向指标也变差（l2 0.1521→0.1551）；
- 属退化候选，拒绝。

### 3.4 为什么 C4r1.05 虽最佳但不落默认

C4r1.05 在 refit 路径 corr 0.9756 为全矩阵最佳，部署前向也略优于 C3（0.9885/0.1513）。但：

- `registration_scale=1.05` 是敏感性扫描的孤立点，不是原理性修正（没有独立物理依据）；
- 优势量级（Δl2≈0.0008）仍在噪声内；
- 故记"弱支持"，不翻转默认。

### 3.5 两条指标口径的说明（重要）

refit 路径（PhysicalForwardFit）与部署前向路径（FrozenDefocusForward）的指标**不可直接比较**：

- C0 参考：refit corr 0.9652 vs 部署前向 0.9876（部署前向整体更高）；
- C1 出现**相反方向**的变化：refit 改善 vs 部署前向 l2/cv 变差。

这是本报告最关键的诚实发现：**单看训练自报指标会误判 C1 为改善，单看部署前向会误判为退化**。两口径必须并列出，且以部署前向（交付组件）为主要裁定依据。

### 3.6 R=262 未复现

用户分析引用 R=262（2026-12-02 / 12-08 半平面边界扫描）。本轮对 R=240/250/262/270 的敏感性评估显示：**门控在本数据集上不裁剪任何像素，R 值对结果无影响**（全部恒等）。故 R=262 的具体数值在本数据上既未复现也未证伪，仅证明"该数值在本数据集上不可分辨"。

---

## 4. 局限

1. **验证集过小且单一幅值**：7 条全部为同一 Zernike 幅值 +0.10 的 Z5–Z11 单模，指标噪声大，对 layout / gain / registration 不敏感。布局/增益/配准在本验证集上不可分。
2. **光瞳门控离线不可裁定**：中心小命令无法激励门控，需硬件全面板命令复采。
3. **方向梯门禁未过**：phase_sign=−1 中位 +0.4697 < 0.50，绝对强度不足（方向正确但强度未过线）。
4. **两条口径冲突未解决**：refit 与部署前向对 C1 给出相反结论，需硬件同相位复采裁决。
5. **R=262 具体数值不可分辨**：在本数据集上恒等，未复现也未证伪。
6. **同相位复采属硬件**：本阶段纯离线，未占 bench.lock，未进行任何硬件复采。

---

## 5. 未做项与原因

| 未做项 | 原因 |
|---|---|
| phase_sign=−1 落默认 | 方向 42/42 翻正但中位 +0.4697<0.50 门禁；两条口径冲突 → 拒绝作为默认 |
| center_padded / gain / reg 落默认 | Δ 指标在噪声量级，仅弱支持，不翻转 |
| 光瞳门控落默认 | 离线不可裁定（逐位恒等），需硬件全面板命令复采 |
| PSF σ 拟合 | 退化（refit corr 降至 0.9668），拒绝 |
| 硬件同相位复采 | 属硬件实验，本阶段纯离线不开机 |
| R=262 复现 | 本数据集恒等，不可分辨 |

---

## 6. 复现

```powershell
cd D:\Projects\TIFO\AO-shaping

# 1) 兼容性单测
.venv\Scripts\python.exe -m pytest tests\ao_shaping\algorithm\signal_processing\test_phase_b_compatibility.py -q --import-mode=importlib

# 2) 部署前向评估（C0–C4 + gain/reg + C5-R240/250/262/270）
.venv\Scripts\python.exe scripts\slm\phase_b_correction_eval_20261209.py `
  --candidate-root data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209 `
  --dataset data\debug\slm_transfer\b1_single_mode_train_20261203\derived\refit_forward_20261207\dataset `
  --out data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209\evidence.json

# 3) 裁定汇总
.venv\Scripts\python.exe scripts\slm\phase_b_adjudicate_20261209.py `
  --root data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209 `
  --out data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209\phase_b_decisions.json

# 4) 图
.venv\Scripts\python.exe scripts\slm\phase_b_candidates_figure_20261209.py `
  --decisions data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209\phase_b_decisions.json `
  --out data\debug\slm_transfer\b1_single_mode_train_20261203\derived\phase_b_candidates_20261209\fig_candidate_matrix.png
```

**产物：**

- 证据：`…/phase_b_candidates_20261209/evidence.json`、`phase_b_decisions.json`、`run_log_sensitivity.json`
- 图：`…/phase_b_candidates_20261209/fig_candidate_matrix.png`
- 8 个候选 refit：`…/phase_b_candidates_20261209/<folder>/refit/frozen_parameters.json`

**代码改动（未提交）：** `src/ao_shaping/tools/slm/transfer/fit.py`、`scripts/slm/refit_transfer_forward.py`、新增 `scripts/slm/phase_b_*.py`、新增 `tests/ao_shaping/algorithm/signal_processing/test_phase_b_compatibility.py`。

---

*报告由 Phase B 离线评估脚本自动生成依据；所有数字来自 `phase_b_decisions.json` 与 `evidence.json`，未人工修改。*
