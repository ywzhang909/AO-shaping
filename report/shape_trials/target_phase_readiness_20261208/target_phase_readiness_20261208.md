# 目标→相位离线建模的可验性审计（2026-12-08）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/audit_target_phase_readiness_20261208.py`](../../../scripts/slm/audit_target_phase_readiness_20261208.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/audit_target_phase_readiness_20261208.py`
> **数据/关联脚本**: [`scripts/slm/analyze_pilot_run_20261128.py`](../../../scripts/slm/analyze_pilot_run_20261128.py)
> **数据/关联脚本**: [`src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py`](../../../src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py)
> **数据/关联脚本**: [`src/ao_shaping/algorithm/signal_processing/multishape_objective.py`](../../../src/ao_shaping/algorithm/signal_processing/multishape_objective.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/transfer/capture.py`](../../../src/ao_shaping/tools/slm/transfer/capture.py)
> **运行环境**: 离线
> **说明**: 目标→相位离线建模的可验性审计：数据可用性、冻结前向保真度（8 组 pilot 实测对比）、相位路径核验与物理上限（实测 PSF 与目标掩膜理想卷积）。审计脚本只读data/debug/slm_transfer/pilot_multishape_20261128_4shapes，未修改原始数据；全程离线，未占用 SLM / CCD / 激光。
<!-- provenance:end -->

## 摘要

本报告回答“在现有实测数据与冻结前向模型下，能否离线训练一个**可上机验证**的目标→相位深度网络”这一问题。结论是：**不能**，且不是训练量或网络容量问题，而是三环结构性阻塞——数据不足、代理模型失真、验收阈值不可达。因此本阶段报告标记 **“机上验证未完成”**，并给出解锁所需的具体条件。

- **数据不足**：全仓库唯一带目标掩膜的真实数据只有 8 组 pilot 采集（4 形状 × 每形状 1 个相位）。`run8_e1e2e3_*`（86 样本）与 `ml.hwdataset`（1893 条）均为前向无目标数据。不存在任何“（帧, 目标）→ 相位”的训练对。
- **代理模型失真**：冻结前向对 8 组实测的窗口相关 0.595–0.822，总光强只预测到实测的 0.334–0.347，峰值只到 0.018–0.061；模型空间 EE_ROI 0.099–0.126（实测 0.260–0.324）、CV 0.098–0.225（实测 0.592–1.245）。模型对相位确实有响应，但把机上弥散焦斑预测成“完美”形状，属结构性错误而非参数偏差。
- **验收阈值不可达**：把实测 PSF（FWHM 35.2×28.6 µm）与目标掩膜作理想非相干卷积得到**物理上限**——EE_ROI 上限 square 0.694 / triangle 0.482 / circle 0.665 / star 0.451；目标 pearson 上限 0.922 / 0.842 / 0.918 / 0.806。草案验收线（pearson≥0.85、EE_ROI≥0.70、CV≤0.30）对 **EE_ROI 全部 4 形状不可达**，对 pearson 三角与星不可达，即**本台设备在当前目标尺度下无法由任何相位越过该线**。
- **相位路径已核验**：`panel_phase == repeat(repeat(model_phase,5),5)[:1200,:1920]` 最大绝对差 0.0 rad；`panel_gray` 为该相位在 2π=1024 灰度下的忠实量化（87% 在 ±1 内）。指令相位确实到达 SLM，机上失败是物理的，不是显示/编码缺陷。
- **曝光归一化**：整形 0.2 ms 相对平场 0.05 ms 归一化后，整形总通量仅为平场的 0.38–0.395，0 级未搬走的比例 +0.45…+0.57，符合“0 级占优”既有判定。

## 1. 任务与判据

目标：训练离线模型映射 `(当前SLM相位, CCD远场帧, 光路探测信息, 目标形状) → SLM相位`，泛化到未见目标形状；成功判据是**上机**验证预测相位在同等目标/曝光下达到或超过 transfer 整形基线（EE_ROI、核心 CV，口径见 `docs/slm/slm_mil_transfer_methodology.md`）。

草案验收线：`target_pearson ≥ 0.85` 且 `EE_ROI ≥ 0.70` 且 `CV ≤ 0.30`。

## 2. 数据可用性（阻塞一）

| 数据源 | 样本 | 目标掩膜 | 相位多样性 | 可作 (帧,目标)→相位 训练对 |
|---|---|---|---|---|
| `pilot_multishape_20261128_4shapes` | 8（4 形状 × seed/final） | **有**（`target` (221,221)） | 每形状 1 个最终相位 + 1 个 seed | 否（8 对不足以训练，且无法留出未见目标） |
| `run8_e1e2e3_*` | 86 | 无 | 27 个不同相位，窗口帧互相关系数中位数 0.9887（近固定探针） | 否 |
| `ml.hwdataset` | 1893 | 无 | 前向采集（`_phase` + `_img`） | 否 |

关键点：即使把 8 组 pilot 扩展为训练集，其目标形状与相位一一对应，无法构造**未见形状**的留出集；且 8 组远低于深度网络需要的样本量。任何“离线训练”都会在“训练分布外无验证数据”的意义上过拟合或无法证伪。

## 3. 冻结前向模型的保真度（阻塞二）

以 `data/slm_models/22030108/latest/frozen_parameters.json` 构建冻结前向，对 8 组 pilot 逐组预测窗口图，与实测窗口图比对（`image_metrics`）：

| 形状 | 臂 | 实测 EE/CV/pearson | 预测 EE/CV/pearson | 窗口相关 | 总光强比 | 峰值比 |
|---|---|---|---|---|---|---|
| square | seed | 0.315 / 1.245 / 0.563 | 0.126 / 0.202 / 0.944 | 0.608 | 0.343 | 0.0233 |
| square | final | 0.320 / 1.240 / 0.563 | 0.123 / 0.139 / 0.952 | 0.595 | 0.343 | 0.0179 |
| triangle | seed | 0.277 / 0.667 / 0.754 | 0.105 / 0.199 / 0.935 | 0.778 | 0.339 | 0.0548 |
| triangle | final | 0.281 / 0.674 / 0.748 | 0.103 / 0.098 / 0.943 | 0.822 | 0.337 | 0.0428 |
| circle | seed | 0.324 / 0.996 / 0.652 | 0.118 / 0.195 / 0.953 | 0.734 | 0.337 | 0.0303 |
| circle | final | 0.310 / 1.007 / 0.648 | 0.116 / 0.124 / 0.960 | 0.678 | 0.347 | 0.0238 |
| star | seed | 0.260 / 0.592 / 0.751 | 0.100 / 0.225 / 0.917 | 0.794 | 0.336 | 0.0608 |
| star | final | 0.261 / 0.624 / 0.735 | 0.099 / 0.153 / 0.916 | 0.798 | 0.334 | 0.0481 |

一致性排序（28 对）与实测一致的比例：`target_pearson` 9/28、`ee_roi` 23/28、`cv` 12/28。pearson 与 cv 的排序一致性均接近随机。

**结论**：模型不是“差一个参数”，而是结构性错误。补充实验表明：

- 把光束中心移到实测 (1050, 712.5) 并扫描宽度 120–424.8 px，只改变 EE_ROI 0.030–0.145，无法解释实测 0.26–0.32；
- 加实测硬光瞳（R=262 px，中心实测/模型两处）只改变 EE 到 0.049–0.089，仍差一个量级；
- 用实测 PSF 卷积（blur 1.0–3.0×）使窗口相关从 0.724 降到 0.418，方向相反。

即模型的远场是一个**无硬孔径限制的散斑**，而机上远场是受 PSF 低通的弥散焦斑。模型空间指标的“乐观”不是增益标定问题，是场结构问题。

![target / ceiling / prediction / measured 对比](figures/target_ceiling_prediction_measured.png)

![实测、预测与理想上限指标对比](figures/measured_predicted_ceiling_metrics.png)

## 4. 相位路径核验（排除显示/编码缺陷）

对 8 组 capture 逐一校验：

- `panel_phase` 与 `repeat(repeat(model_phase, 5, 0), 5, 1)[:1200, :1920]`：最大绝对差 **0.0 rad**（8/8）。
- `panel_gray` 为该相位在 `2π=1024` 灰度下的量化：87% 像素误差 ≤ ±1、最大 2（`create_phase_from_array` 默认按配置 `encoding_max_grayscale`，设备物理 2π=993 仅作诊断、不参与编码）。

因此“指令相位到达 SLM 无误”，机上失败为物理原因（光瞳内相位散到整块面板 + 0 级未抑制）。

## 5. 物理上限与验收阈值（阻塞三）

以实测平场 PSF（`star_flat_light_read_001.npy`，FWHM 16×13 CCD px = **35.2×28.6 µm**，CCD 像元 2.2 µm）与目标掩膜作理想非相干卷积，按 repo `image_metrics` 计分（理想场可视为本台设备在当前目标尺度下能达到的最高指标）：

| 形状 | 填充率 | EE_ROI 上限 | CV 上限 | pearson 上限 | 实测 EE/CV/pearson |
|---|---|---|---|---|---|
| square | 3.44% | 0.694 | 0.153 | 0.922 | 0.320 / 1.240 / 0.563 |
| triangle | 1.03% | 0.482 | 0.151 | 0.842 | 0.281 / 0.674 / 0.748 |
| circle | 2.57% | 0.665 | 0.156 | 0.918 | 0.310 / 1.007 / 0.648 |
| star | 1.02% | 0.451 | 0.161 | 0.806 | 0.261 / 0.624 / 0.735 |

草案验收线（pearson≥0.85 / EE_ROI≥0.70 / CV≤0.30）逐形状判定：

| 形状 | pearson≥0.85 | EE_ROI≥0.70 | CV≤0.30 | 结论 |
|---|---|---|---|---|
| square | 可达（0.922） | **不可达**（0.694） | 可达（0.153） | EE_ROI 阻塞 |
| triangle | **不可达**（0.842） | **不可达**（0.482） | 可达（0.151） | 双重阻塞 |
| circle | 可达（0.918） | **不可达**（0.665） | 可达（0.156） | EE_ROI 阻塞 |
| star | **不可达**（0.806） | **不可达**（0.451） | 可达（0.161） | 双重阻塞 |

即：在当前 80 µm 目标、2.3×PSF 尺度下，**没有任何相位**能同时满足草案三条件。EE_ROI 目标 0.70 在 square/circle 也仅比上限低 0.005–0.03，说明该阈值本身几乎贴着物理上限，留不出模型可区分余量。

## 6. 结论

1. 现有数据**不存在**可用于“未见形状”留出验证的 (帧, 目标)→相位 训练对；深度模型无法据此完成可证伪的训练。
2. 冻结前向模型对实测场的预测是结构性失真（散斑 vs 弥散焦斑），其模型空间 EE/CV 指标系统性乐观，**不能作为上机代理**。
3. 草案验收线在 EE_ROI（全部 4 形状）与 pearson（三角/星）上**物理不可达**，与模型好坏无关。
4. 相位路径无误，机上失败为物理性质。

因此本阶段结论：**目标→相位离线模型暂不能上机验证；验收线需重新规定**。

## 7. 解锁条件（按优先级）

1. **重标定前向模型的受照光瞳**：把冻结 `amplitude_width [424.77, 284.49] px` 换成实测硬孔径（R=262 px @ (1050, 712.5)，中心偏移已实测），并修正模型网格到面板的偏心映射；随后用实测平场 PSF 作低通项。目标：预测窗口相关 ≥0.9、EE/CV 数量级一致。
2. **重新规定验收阈值**：按本报告 §5 的上限把 EE_ROI 目标降到 0.42–0.67（按形状）、pearson 目标降到 0.79–0.91，并明确“达标”必须相对 transfer 基线有可测提升（ΔEE_ROI、ΔCV），而非绝对阈值。
3. **扩大目标尺度/填充率**：增大目标边（如 80→160 µm）或提高填充率，使 EE_ROI 上限与验收线之间留出模型可分余量；在此之前 EE_ROI 阈值 0.70 无意义。
4. **补充真实监督数据**：上机按新验收线采集多目标×多相位（含泛化留出）数据，才能构造可证伪训练集。

## 8. 复现

```bash
.venv\Scripts\python.exe scripts\slm\audit_target_phase_readiness_20261208.py
```

- 输出：`data/debug/target_phase_readiness_20261208/evidence.json`（全部指标）、`report/shape_trials/target_phase_readiness_20261208/figures/*.png`。
- 审计脚本只读 `data/debug/slm_transfer/pilot_multishape_20261128_4shapes`，不写回原始目录。
- 环境：Python 3.13.2、torch 2.14.0+cu132（CUDA 可用）、numpy 2.4.4、scipy、matplotlib。
- 设备：审计全程离线，未占用 SLM / CCD / 激光；基准设备状态见 `data/debug/optical_path_probe/deviceverify_optical_path_20261208/20261208_043450Z/optical_path_record.json`（SLM ReadSU=0，设备干净释放）。

## 9. 未决与建议

- 是否仍用 `ml/gsnet` 的 FourierGSNet 在**合成**目标→相位数据上训练以观察离线收敛：本报告不反对，但明确标注其为**不可上机验证**的离线实验，不能作为达标证据。
- 本报告不修改任何原始数据、不改变既有报告内容。
