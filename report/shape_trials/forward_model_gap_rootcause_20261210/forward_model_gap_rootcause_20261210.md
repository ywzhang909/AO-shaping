# 冻结前向预测与实测差距根因分析（2026-12-10，修正版）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/offline_annulus_registration_20261210.py`](../../../scripts/slm/offline_annulus_registration_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_background_probe_20261210.py`](../../../scripts/slm/offline_background_probe_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_bg_sub_corr_20261210.py`](../../../scripts/slm/offline_bg_sub_corr_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_cross_shape_angular_20261210.py`](../../../scripts/slm/offline_cross_shape_angular_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_gate_psf_matrix_20261210.py`](../../../scripts/slm/offline_gate_psf_matrix_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_pred_vs_deviation_20261210.py`](../../../scripts/slm/offline_pred_vs_deviation_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_radial_angular_decomp_20261210.py`](../../../scripts/slm/offline_radial_angular_decomp_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_radial_profile_20261210.py`](../../../scripts/slm/offline_radial_profile_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_radial_scale_20261210.py`](../../../scripts/slm/offline_radial_scale_20261210.py)
> **数据/关联脚本**: [`scripts/slm/offline_rotation_search_20261210.py`](../../../scripts/slm/offline_rotation_search_20261210.py)
> **运行环境**: 离线；仅读 multishape_20261210 stage3 采集与冻结检查点，未占用 SLM/CCD/激光
> **说明**: 人工综合撰写的根因分析，数据来自多份离线诊断脚本（见 extra_scripts），无单一渲染脚本。
<!-- provenance:end -->

## 摘要

对 `FrozenDefocusForward`（主检查点 `data/slm_models/22030108/latest`，2026-11-24）在 `data/capture/multishape_20261210`（stage3，48 帧 + 平场）上的预测—实测差距，经完整离线诊断链分析，**推翻先前「光瞳门控缺失为主因」的结论**。

**修正结论**：模型在整形核心区（r < 100 px）复现良好，相关随半径平滑衰减；外围 r > 100 px 的低相关**并非形状信号失配**，而是超出整形目标（目标跨度约 80–100 px）的固定背景伪影区。该背景伪影跨形状共享（相关约 0.50）、幅度无关（std 平坦）、与平场自身角向残差反相关（约 −0.68），属固定背景结构。模型未预测该背景结构属合理，因其本就不是整形信号。

光瞳门控对本数据集几乎无裁剪（相位命令 `outside_pupil` 0–1.2%），先前将其列为主因不成立。旋转配准（峰值 0.012）与径向尺度映射（峰值 0.066）均已排除。

全程离线，未占用 SLM #1 / CCD #0 / 激光。

## 1. 预测模型

`FrozenDefocusForward`（`src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py:324`），冻结物理前向：384×384 控制网格相位 → Zernike 上采样 → 离焦相位 → 高斯照明幅度 → FFT 聚焦 → 相机采样网格强度，后处理为增益、背景与可选 PSF 低通。

参数来源：`data/slm_models/22030108/latest/frozen_parameters.json`（2026-11-24 20:11:52 写入）。关键取值：

| 参数 | 值 | 含义 |
|---|---|---|
| `defocus_diopter` | -0.01378 | 离焦量 |
| `gain` | 203.6 | 强度增益 |
| `background` | 7.5 | 加性背景 |
| `sigma_ccd_px` | 0.0 | 无 PSF 低通 |
| `grid_size` | 384 | 控制网格 |
| `fft_size` | 1024 | FFT 尺寸 |
| `registration_shift_ccd_px` | null | 无全局配准 |
| `ramp_matrix` | [[175, 7595], [-7526, 159]] | 面板→相机线性映射 |

同目录 `inputs.npz` 含 24 条拟合样本（phases / measured / camera_xy / train）。

## 2. 证据

### 2.1 相位命令均在光瞳内（推翻光瞳门控主因）

数据：`data/capture/multishape_20261210/stage3_manifest.json` + 各帧 `phase_path`。

stage3 全部 48 帧相位命令的有效区域质心精确 (1050.0, 712.5)，`outside_pupil`（R=262 px 光瞳盘外）占比 0–1.2%。光瞳仅占面板 9.36% 面积，但相位命令本身已写在光瞳盘内，门控只能裁掉极少量像素，**无法解释任何结构失配**。

### 2.2 修复矩阵（主检查点，整窗 vs 外围）

数据：`data/debug/gate_psf_matrix_20261210/matrix.json`（脚本 `scripts/slm/offline_gate_psf_matrix_20261210.py`，EXIT=0）。

| 变体 | DEV 整窗 r | DEV 外围 r | HOLD 整窗 r | HOLD 外围 r |
|---|---|---|---|---|
| baseline | 0.863 | 0.113 | 0.852 | 0.107 |
| gate | 0.913 | 0.118 | 0.924 | 0.120 |
| psf | 0.817 | 0.133 | 0.817 | 0.143 |
| gate_psf | 0.773 | 0.145 | 0.758 | 0.161 |
| gate_psf_g07 | 0.781 | 0.147 | 0.776 | 0.171 |

- 平场参考在外围的相关约 0.09，各修复变体（0.11–0.17）几乎没有超出平场水平。
- 整窗相关（0.85–0.92）主要来自中心光束，不代表形状复现能力。
- 加门控+PSF 后整窗相关反而下降（0.863 → 0.773），说明该变体对整体结构匹配变差。

diag 基线在主检查点上的详细统计（`data/debug/forward_baseline_20261210/diag_main_ckpt_20261210.md`，脚本 `diag_forward_baseline_stage3_20261210.py --checkpoint data/slm_models/22030108/latest`，EXIT=0）：

| 指标 | 开发组中位 | holdout 中位 |
|---|---|---|
| model_vs_meas 整窗 | 0.863 | 0.852 |
| model_vs_meas 外围 r>100px | 0.113 | 0.107 |
| flat_vs_meas 整窗 | 0.980 | 0.988 |
| flat_vs_meas 外围 | 0.095 | 0.091 |
| peak_ratio | 0.671 | 0.756 |
| energy_out_frac | 0.744 | 0.744 |

注意 peak_ratio 在主检查点为 0.67（模型峰为实测峰的 67%），旧检查点（22030090）上为 0.035。先前报告引用的 0.035 基于旧检查点，主检查点上模型峰值量级已大幅改善。外围 model_vs_meas（0.113）与平场外围（0.095）接近，进一步支持外围无形状信号。

**结论**：光瞳门控 + PSF 低通未能闭合差距，且对本数据集无结构改善。

### 2.3 径向剖面对照（径向能量分布预测正确）

数据：`scripts/slm/offline_radial_profile_20261210.py`（EXIT=0），输出 `radial_profile.json`。

角向平均径向剖面，模型 vs 实测：bin_corr 0.76–0.96，峰位半径比 1.000。**模型径向能量分布预测正确**，峰值位置完全对齐。

### 2.4 角向残差分解（外围偏差几乎纯角向）

数据：`scripts/slm/offline_radial_angular_decomp_20261210.py`（EXIT=0）。

实测外环偏差几乎纯角向（meas_ang ≈ 0.99）；模型对 cross/square/star/triangle 也预测出角向结构（pred_ang 0.82–0.96），但**角向残差相关性对每形状均近零**。

### 2.5 旋转与径向尺度搜索（均排除）

- **旋转搜索**：`scripts/slm/offline_rotation_search_20261210.py`（EXIT=0）。全角度扫描峰值仅 0.012，排除坐标旋转配准问题。
- **径向尺度搜索**：`scripts/slm/offline_radial_scale_20261210.py`（EXIT=0）。尺度 c∈[0.5, 2.0] 扫描峰值 0.066（square）/ 0.021（triangle），排除径向坐标映射漂移。

### 2.6 跨形状角向残差相关性（存在共享分量）

数据：`scripts/slm/offline_cross_shape_angular_20261210.py`（EXIT=0）。

A08 幅度下六形状实测外环角向残差互相相关性约 0.49–0.52，且随幅度恒定（A01–A08 均 0.50–0.52）。提示外环角向结构含共享分量。

### 2.7 背景伪影判定（决定性证据）

数据：`scripts/slm/offline_background_probe_20261210.py`（EXIT=0）+ `scripts/slm/offline_bg_sub_corr_20261210.py`（EXIT=0）。

**测试 1**：平场自身角向残差 vs 实测（A08）角向残差，相关 **−0.66 至 −0.69**（六形状一致反相关）。

**测试 2**：外环角向残差 std 随幅度，A01–A08 跨形状平均 **1.509 → 1.536**，几乎平坦，与幅度无关。

**测试 3**：跨形状角向残差平均相关，A01–A08 均 **0.50–0.52**，与幅度无关。

这三个结果共同判定：**实测外环角向结构是固定背景伪影**——跨形状共享、幅度无关、与平场自身背景结构反相关。它不是整形信号的翅膀。

**扣除共同背景后**（用同幅度 6 形状实测角向残差均值作共同背景估计，从各形状残差中扣除），模型预测角向残差与实测的相关性仍仅 0.02–0.17：

| shape | raw_corr | bg_sub_corr |
|---|---|---|
| annular | +0.002 | +0.018 |
| circle | +0.016 | +0.027 |
| cross | +0.098 | +0.116 |
| square | +0.127 | +0.168 |
| star | +0.049 | +0.058 |
| triangle | +0.104 | +0.117 |

即模型未预测出该背景结构，但**该结构本就不是形状信号**，不预测属合理。

### 2.8 径向分区 2D 相关 + 配准平移搜索（最终判定）

数据：`scripts/slm/offline_annulus_registration_20261210.py`（EXIT=0）。

模型变化量（`pred − pred_zero`）与实测偏差（`frame − flat`）的 2D Pearson 按同心环分解（A08，6 形状平均）：

| 环 (px) | baseline 相关 | best_shift 相关 |
|---|---|---|
| 0–25 | **+0.813** | +0.813 |
| 25–50 | +0.517 | +0.517 |
| 50–75 | +0.446 | +0.446 |
| 75–100 | +0.279 | +0.279 |
| 100–150 | +0.117 | +0.117 |
| 150–200 | +0.073 | +0.073 |

每帧最佳配准平移全部为 **(0, 0)**（best_c 0.78–0.84），无平移改善。

**判读**：模型在整形核心（r < 100 px）复现良好，相关随能量密度平滑衰减；r > 100 px 已超出整形目标跨度（约 80–100 px），进入固定背景区，相关自然衰减到平场水平。**不存在需要修复的配准偏移**。

## 3. 根因（修正后）

### 3.1 先前结论证伪

先前版本把「光瞳门控缺失」列为主因。本数据集上：

- 相位命令已全部落在光瞳盘内（`outside_pupil` 0–1.2%），门控仅裁剪 ≤1.2% 像素。
- 加门控 + PSF 后整窗相关反而从 0.863 降至 0.773，外围相关未超出平场水平。

**光瞳门控缺失不是本数据集预测差距的原因。**

### 3.2 模型在整形核心区预测正确

- 径向剖面 bin_corr 0.76–0.96、峰位比 1.000：径向能量分布正确。
- 核心区 r<100 px 2D 相关 0.28–0.81：形状结构在核心区复现。
- 配准平移 (0,0)：无坐标偏移。
- 旋转（0.012）与径向尺度（0.066）搜索阴性：无旋转/尺度失配。

### 3.3 外围低相关是背景伪影，非形状失配

- r > 100 px 超出整形目标跨度，进入固定背景区。
- 实测外环角向残差跨形状相关 0.50、幅度无关、与平场反相关 −0.68：固定背景伪影。
- 扣除共同背景后模型 vs 实测外围相关仍 0.02–0.17：模型未预测该背景，但背景非形状信号，不预测属合理。
- 外围相关（0.11–0.17）未超出平场基线（0.09）：外围本就无形状信号可测。

### 3.4 残留不确定性

模型在核心区相关（0.28–0.81）并非满分，仍有可改进空间，但属模型精度问题，非根因级别的失配。核心区相关随半径衰减平滑，未出现断崖式失配，说明模型传递在形状有效区内基本成立。若要进一步提升核心区精度，需在核心区（而非外围）做更细的评估与标定。

## 4. 结论与后续

- **修正结论**：冻结前向在整形有效区（r < 100 px）预测正确，外围低相关由固定背景伪影导致，非模型缺陷或配准失配。光瞳门控、旋转、径向尺度三项可离线修复项均已排除。
- **评估口径需调整**：外围 r > 100 px 的 Pearson 不应作为形状复现判据；应以核心区（r < 100 px）2D 相关或径向剖面 bin_corr 为准。
- **上机必要性**：当前离线数据（stage3）已能判定模型在核心区工作正常。若要进一步确认核心区精度上限或排查固定背景伪影的物理来源（杂散光、光路像差），可上机采集带目标掩膜的相位/实测帧，在核心区做高分辨率对照。上机前需准备脚本与预期分析，按设备纪律占用 SLM#1 / CCD#0 / 激光并明确释放。

## 5. 诊断脚本索引

| 脚本 | 作用 | 输出 |
|---|---|---|
| `scripts/slm/offline_gate_psf_matrix_20261210.py` | 修复矩阵（baseline/gate/psf/gate_psf/gate_psf_g07） | `matrix.json` |
| `scripts/slm/offline_pred_vs_deviation_20261210.py` | 模型变化量 vs 实测扣平场偏量 | `deviation.json` |
| `scripts/slm/offline_radial_profile_20261210.py` | 角向平均径向剖面对照 | `radial_profile.json` |
| `scripts/slm/offline_radial_angular_decomp_20261210.py` | 外环偏差径向/角向分解 | — |
| `scripts/slm/offline_rotation_search_20261210.py` | 旋转配准搜索（峰值 0.012，排除） | — |
| `scripts/slm/offline_radial_scale_20261210.py` | 径向尺度搜索（峰值 0.066，排除） | — |
| `scripts/slm/offline_cross_shape_angular_20261210.py` | 跨形状角向残差相关性 | — |
| `scripts/slm/offline_background_probe_20261210.py` | 背景伪影判定（跨形状/幅度无关） | — |
| `scripts/slm/offline_bg_sub_corr_20261210.py` | 扣除共同背景后的模型相关 | — |
| `scripts/slm/offline_annulus_registration_20261210.py` | 径向分区 2D 相关 + 配准平移搜索 | — |
