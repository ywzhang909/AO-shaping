# bandlimited 探针在 1920×1920 `center_padded` 物理预测模型下的对比度与峰值系统性低估

**状态**：阶段性分析报告。§4.1–§4.2 为决定性否定结果；§4.3 能量流逐级追踪与 §4.4 像素/模糊判别完成，归因更新为「光学阶段频率相关过对比 + 共享仿射 radiometry 等比例均匀压缩」的双阶段机制；§5–§6 据此改写。
**对象**：`data/debug/grid1920_recalibration_20261203/delivery1920/alignment/` 交付检查点。
**语言规则**：正文为简体中文；技术标识符、数值、文件路径与命令保持原样。

---

## 摘要

控制网格由 640 迁移到 1920 并重新拟合后，物理预测模型对 `bandlimited` 探针的远场像给出显著偏低的对比度（CV = std/mean）与峰值，且低估程度随探针空间频率升高而加剧；`zernike`（低频）基本吻合，`smooth`（中频）居中，`bandlimited`（高频）最差。总能量在所有探针上守恒（`sum(pred)/sum(meas) ≈ 0.90–1.06`），说明能量并未丢失，而是被展平/摊开。本文以交付检查点为基准复现该症状，并沿前向路径做逐级判别。§4.1–§4.2 排除两个候选机制（高斯照明孔径宽度不足、相机窗口跨度不足与 FFT 混叠），均为否定结果。§4.3 的逐级能量流追踪给出决定性反转：交付检查点 `sigma_ccd_px=0.0`，未施加任何 `_blaze_kernel` 卷积；且 radiometry 阶段对 CV 的压缩是**等比例、无频率选择性**的（bandlimited 与 zernike 的压缩比 0.398/0.403，与理论恒等式 `mean/(mean+d/gain)` 精确一致），塌陷并不发生在 radiometry 的「选择性压缩」上。真正的频率依赖在**光学阶段**：`bandlimited` 纯光学采样 CV 仅超实测 1.12×（近正确），而 `zernike` 超 2.81×（严重过对比）。§4.4 进一步排除亚像素采样（`pixel_samples` 1→9 无变化）与「缺失低频模糊核」（无单一 σ 可同时匹配两探针；σ=2.5 时 bandlimited 精确匹配但 zernike 仍超 2.38×）。由此得到双阶段根因：光学模型对低频探针过对比，经共享仿射 radiometry 的等比例压缩（偏移 d≈9.42 计数 > 信号均值 6.55 计数，压缩约 0.4×）把 zernike 拉回匹配、却把近正确的 bandlimited 压成低估。改进方向在光学模型的低频对比度行为，而非 radiometry。

---

## 1 引言与问题陈述

自 640 → 1920 的控制网格迁移与重拟合完成后，`PhysicalForwardFit` 在交付检查点上给出的预测像与实测像之间出现了一类结构性偏差：预测像的对比度与峰值被系统性压低，且该偏差并非均匀，而是随探针的空间频率单调恶化。该偏差直接阻塞 Step-C 闭环交付门（delivery gate）所依赖的有效模型，因为门限判据依赖预测像的对比度与峰值结构，而非仅依赖总能量。

问题的可观测形式可归纳为三点：

1. **频率依赖**：低频 `zernike` 探针的 CV 比接近 1，中频 `smooth` 探针居中，高频 `bandlimited` 探针最低（0.44–0.56）。
2. **能量守恒**：`sum(pred)/sum(meas)` 在全部 12 个探针上落在 0.90–1.06，峰值下降伴随弥散展宽，而非总量衰减。
3. **与孔径/采样两个显然候选无关**（见 §4.1–§4.2）：改变照明孔径宽度、检查相机窗口与 FFT 频率映射，均不能解释该展平。

本文的组织如下：§2 给出数据与检查点；§3 形式化前向路径；§4 报告基线与四组判别实验（§4.1–§4.2 为否定结果，§4.3 为能量流逐级追踪，§4.4 为像素/模糊判别）；§5 给出已确立的双阶段归因；§6 给出结论；§7 汇总复现索引。

---

## 2 数据与检查点

### 2.1 交付检查点

选定“alignment”拟合，路径：

```
data/debug/grid1920_recalibration_20261203/delivery1920/alignment/
```

输入与元数据：

| 文件 | 内容 |
| --- | --- |
| `inputs.npz` | `phases` (12,1920,1920)、`measured` (12,161,161)、`camera_xy` (161,161,2)、`train` 掩码 |
| `provenance.json` | 12 行 `label`/`split`/`exposure_ms` |
| `result.json` | 拟合参数 |
| `iteration_0004.npz` | `prediction` (12,161,161)，即交付预测 |

探针相位由 `src/ao_shaping/tools/slm/transfer/probes.py` 的 `probe_grid` 生成：`smooth` = coarse8，`bandlimited` = coarse24，`zernike` 为高阶 Noll 模式。三者构成由低到高的空间频率序列，这也正是 §1 所述“频率依赖”的物理来源。

### 2.2 拟合参数与常量

alignment 拟合结果（`result.json`）：

| 参数 | 值 |
| --- | --- |
| `defocus_diopter` | `0.006016` |
| `origin` | `[1224.77, 1100.60]` |
| `amplitude_center` | `[768.83, 539.52]` |
| `amplitude_width` | `[322.11, 221.05]` |
| `gain` | `727.80` |
| `background` | `0.0` |
| `sigma_ccd_px` | `0.0` |
| `bias_counts` | `0.4708` |
| `ramp_matrix` | `[[164.96, 7594.66], [-7547.46, 164.35]]` |
| `fft_size` | `2048` |
| `pixel_samples` | `3` |
| `phase_gain` | `1.0` |
| `command_panel_layout` | `center_padded` |
| `grid_size` | `1920` |

几何常量：`PANEL_PITCH_PX = 1920.0`，`pitch = PANEL_PITCH_PX / grid_size = 1.0`，`PANEL_H = 1200`，`PANEL_W = 1920`，`PANEL_ILLUMINATION_CEILING_PX = 1200`。

注意 `amplitude_width = [322.11, 221.05]`：高斯照明孔径仅覆盖 1920 网格的约 17%，此为 §4.1 实验的直接动机。

### 2.3 基线逐探针结果（症状复现）

以下表格复现交付预测在**冻结宽度** `[322.1, 221.1]` 下的逐探针结果（即 `iteration_0004.npz` 的 `prediction`）。CV 比 = `cv_pred / cv_meas`；峰值比 = `(pred peak/mean) / (meas peak/mean)`。

```
probe_000_zernike      train      cv_pred=4.425 cv_meas=3.897 ratio=1.14 peak_ratio=0.99
probe_001_smooth       train      cv_pred=3.627 cv_meas=4.098 ratio=0.89 peak_ratio=0.75
probe_002_bandlimited  train      cv_pred=1.024 cv_meas=2.303 ratio=0.44 peak_ratio=0.25
probe_003_zernike      validation cv_pred=4.262 cv_meas=4.353 ratio=0.98 peak_ratio=0.81
probe_004_smooth       validation cv_pred=2.898 cv_meas=4.321 ratio=0.67 peak_ratio=0.60
probe_005_bandlimited  validation cv_pred=1.519 cv_meas=2.720 ratio=0.56 peak_ratio=0.40
probe_006_zernike      train      cv_pred=4.156 cv_meas=4.798 ratio=0.87 peak_ratio=0.66
probe_007_smooth       train      cv_pred=3.398 cv_meas=4.861 ratio=0.70 peak_ratio=0.45
probe_008_bandlimited  train      cv_pred=1.429 cv_meas=2.847 ratio=0.50 peak_ratio=0.32
probe_009_zernike      validation cv_pred=3.872 cv_meas=4.550 ratio=0.85 peak_ratio=0.68
probe_010_smooth       validation cv_pred=2.076 cv_meas=3.829 ratio=0.54 peak_ratio=0.29
probe_011_bandlimited  validation cv_pred=1.279 cv_meas=2.714 ratio=0.47 peak_ratio=0.30
```

按频率分组的中位读法：`zernike`（最低频）比值约 1.0（0.85–1.14）→ `smooth`（中频）0.54–0.89 → `bandlimited`（最高频）0.44–0.56。同时，全部探针的 `sum(pred)/sum(meas) ≈ 0.90–1.06`：**能量未丢失，而是被展平/摊开**。这一定性判断是后续两组否定性实验的共同出发点——若为能量损失，则应看到总量下降；实际看到的是峰值下降而总量守恒。

---

## 3 物理预测模型方法

交付预测由 `PhysicalForwardFit.prediction`（`src/ao_shaping/algorithm/signal_processing/physical_forward_fit.py`）产生，其算子链分布在 `src/ao_shaping/algorithm/signal_processing/defocus_forward_core.py` 与 `src/ao_shaping/utils/wavefront/fraunhofer.py`。完整路径如下（逐行对应实现）：

```
command = phases[sl]
command = apply_command_panel_layout(center_padded, size)      # center-crop 1920x1920 -> 1200x1920 panel
command = command * phase_gain                                 # =1.0
command = scoped_command_phase(command, polarity)              # phase_sign, scope=command
phase   = defocus_phase(command, d, diopter_scale, z4, residual)  # base + d*diopter*z4 + Σ residual_j*Z_j (j=5..11)
field   = amplitude * exp(1j*phase)                            # amplitude = gaussian(panel_x,panel_y; center,width)*mask(y<1200)
intensity = focal_intensity(field, fft_size)                   # center-pad 1920->2048, fftshift(fft2(ifftshift(field),norm="ortho")) squared
intensity = intensity * irradiance_scale(pitch, fft_size)      # pitch=1, fft=2048 -> (1^2*2048/(15^2*512))^2 = 3.16e-4 (global scalar)
sampled = sample_intensity(intensity, grids)                   # bilinear grid_sample, averaged over subpixel_offsets(pixel_samples=3)
# then in fit_loss (src/ao_shaping/tools/slm/transfer/fit.py):
prediction = conv2d(sampled[:,None], kernel, padding=12)[:,0]  # kernel = FrozenDefocusForward._blaze_kernel (25x25, padding 12); 本检查点 sigma_ccd_px=0.0 -> kernel=None -> conv2d 整体跳过
# then fit_radiometry (mode=exposure): per-probe gain/background/bias
```

对该路径的形状自由度需作三点明确说明：

- `focal_intensity` 是**酉变换（Parseval，`norm="ortho"`）的居中 FFT 加零填充**，属于纯采样变换：它保持总能量，且不改变相对形状（即不“雕刻”像的结构）。
- `irradiance_scale` 是**单一全局标量**，且会被拟合的 `gain` 完全吸收。
- 本交付检查点 `sigma_ccd_px = 0.0`，故 `_build_blaze_kernel` 返回 `None`，`fit_loss` 在 `kernel is None` 分支下**跳过 conv2d**（`fit.py:349-352`）。因此交付预测根本没有经过任何 CCD 模糊核卷积——它由“采样强度 → 共享仿射 radiometry”直接给出。

因此，`propagate` 与 `irradiance_scale` 二者本身都不可能单独改变 CV/peak 比。在**通用类**中，采样之后唯一仍作用于**形状**的固定算子是 161×161 窗口上的 `_blaze_kernel` conv2d（25×25，`padding=12`），外加采样本身；但在**本交付检查点**（`sigma_ccd_px=0.0`），`_blaze_kernel = None`，卷积被整体跳过，故形状仅由“采样 + 共享仿射 radiometry”决定。这一结构性结论是 §4.1–§4.2 设计否定性实验、以及 §4.3 追踪能量流的逻辑依据。

---

## 4 实验结果

### 4.1 孔径宽度扫描（决定性否定）

**目的**：检验“窄高斯孔径（`amplitude_width` = 322×221，约占网格 17%）过度压制高频结构”这一假设。

**方法**：用 `build_fit_model` + `fit_loss`（`src/ao_shaping/tools/slm/transfer/fit.py`）精确重建交付预测，校验重建一致性 `max|rebuilt − saved iteration_0004| = 7.39e-3`（float32/radiometry 容差内），随后覆盖 `amplitude_width` 并重新前向。

**结果**：加宽高斯照明孔径**不能**恢复 CV；完全开到 1920×1920 时 `bandlimited` 反而更差：

```
bandlimited probe_002: frozen(322,221) cv_pred=1.024 ratio=0.44 peak_ratio=0.25
                       width=640x640    cv_pred≈? ratio≈0.36 (worse)
                       width=1920x1920  cv_pred=0.727 ratio=0.32 peak_ratio=0.30 (worse)
zernike    probe_000:  frozen ratio=1.14  -> width=1920 ratio=0.69 (also worse)
```

**结论**：窄高斯孔径不是病因，它并未对高频结构产生“过度展平”；假设被否定。加宽孔径使 CV 比进一步下降，说明限制来自孔径之外的算子（§3 末尾已指出：本检查点形状由“采样 + 共享仿射 radiometry”决定，`_blaze_kernel` 未参与）。该结果将「振幅孔径」从候选机制中排除，残余频率依赖须在采样与 radiometry 环节中寻找（§4.3–§4.4）。

> 表中 `cv_pred≈?` 为原始记录中未回填的数值，此处按原样保留，不作补算。

### 4.2 相机窗口与 FFT 频率映射（决定性否定）

**目的**：检验“161×161 相机窗口跨度过窄、或 FFT 网格频率映射导致高频被截断/混叠”这一假设。

**频率跨度核算**：161×161 相机窗口经 `inv(effective_ramp_matrix)` 映射到 2048 FFT 网格上，仅覆盖 **x 跨度 88.13 bins / y 跨度 88.68 bins**。

**主导频率对比**：

| 探针 | 主导径向频率（cycles / 1920 grid） | 对应 FFT bins |
| --- | --- | --- |
| `bandlimited` | 8 | ~8.5 |
| `zernike` | 1–5 | 1–5 |

**峰值位置一致性**：实测 argmax `(80,80)`，预测 `(77,82)`；1D 谱峰 bin 实测 `x=79`、`y=81`，预测 `x=80`、`y=79`。

**结论**：主导衍射结构被充分分辨——既无混叠，也无窗口跨度截断；展平**不是**采样/混叠伪影，该假设被否定。

### 4.3 能量流逐级追踪（bandlimited 与 zernike 各一例）

本节以**交付 radiometry 参数**（`result.json`：`gain=727.80`、`background=0.0`、`bias_counts=0.4708`）逐级重建前向，而不是在探针子集上重新拟合 radiometry——后者（`diag_energy_flow.py` 的早期版本）会在 2 探针子集上得到不同的 `gain/bias`，其 post-radiometry 绝对 CV 与交付预测不一致，不能直接用于归因。方法：用 `PhysicalForwardFit` 重建 `probe_002`（`bandlimited`）与 `probe_000`（`zernike`）的采样强度（pre-radiometry、pre-kernel），对其实施加交付 radiometry（`mode=exposure`），逐级记录 peak、mean、CV、sum，并与实测像、交付 `iteration_0004` 预测并列。

**结果**（`diag_energy_flow_delivered.py`，`exposure=0.05 ms`）：

| probe | stage | peak | mean | CV | CV/CV_meas |
| --- | --- | --- | --- | --- | --- |
| probe_002_bandlimited | measured | 1033.333 | 17.055 | 2.303 | 1.000 |
| probe_002_bandlimited | optical (pre-rad) | 0.306 | 0.009 | 2.574 | 1.118 |
| probe_002_bandlimited | post-rad (delivered) | 232.230 | 15.634 | 1.024 | 0.445 |
| probe_002_bandlimited | delivered iter_0004 | 232.230 | 15.634 | 1.024 | 0.445 |
| probe_000_zernike | measured | 1533.333 | 14.850 | 3.897 | 1.000 |
| probe_000_zernike | optical (pre-rad) | 2.200 | 0.009 | 10.967 | 2.814 |
| probe_000_zernike | post-rad (delivered) | 1610.799 | 15.783 | 4.425 | 1.135 |
| probe_000_zernike | delivered iter_0004 | 1610.799 | 15.783 | 4.425 | 1.135 |

**一致性校验**：post-rad（delivered）与 `iteration_0004` 逐位相等（peak/mean/CV 全同），证明交付预测即“采样强度 → 交付共享仿射”，未经过任何 conv2d（`sigma_ccd_px=0.0`，§3）。能量守恒在交付预测上成立：`mean(post)/mean(meas) = 0.92`（bandlimited）、`1.06`（zernike），落在 §1 的 0.90–1.06 区间；窗口捕获 ≥99.5% 传播能量（前节验证）。

**CV 压缩恒等式验证**：对共享仿射偏移 `d = background + bias_counts/exposure`（`background=0`、`bias_counts=0.4708`、`exposure=0.05 ms` ⇒ `d = 9.416` counts）与增益 `g = 727.80`，CV 的压缩比满足理论恒等式 `CV_post/CV_pre = mean_pre / (mean_pre + d/g)`：

| probe | CV_post/CV_pre 实测 | 理论 `mean/(mean+d/g)` |
| probe_002_bandlimited | 0.398 | 0.398 |
| probe_000_zernike | 0.403 | 0.403 |

**关键反转**：radiometry 压缩对两探针**完全等比例**（0.398 vs 0.403，与理论精确一致），无频率选择性——它**不是**“对高对比探针不成比例压低”的元凶。真正决定频率依赖的是**光学采样阶段本身的对比度分布**：`bandlimited` 光学 CV 2.574 仅比实测高 12%（近正确），`zernike` 光学 CV 10.967 超实测 181%（严重过对比）。经等比例压缩后：zernike 被从 2.81× 拉回 1.14×（匹配），bandlimited 被从 1.12× 压到 0.44×（低估）。即：**bandlimited 塌陷不是高频预测本身失准，而是低频（zernike）光学预测严重超调 + 共享仿射等比例压缩的联合后果**——压缩因子 `mean/(mean+d/g) ≈ 0.40` 把 zernike 修好，同时把本就正确的 bandlimited 压垮。

### 4.4 光学采样阶段判别（pixel_samples 与模糊核，决定性否定）

**pixel_samples 扫描**：对 `probe_002`/`probe_000` 重建光学（pre-radiometry）CV，覆盖 `pixel_samples ∈ {1,3,5,9}`（`diag_pixel_samples.py`）：

| pixel_samples | bl CV(opt/meas) | z CV(opt/meas) |
| --- | --- | --- |
| 1 | 2.575/2.303 (1.12×) | 10.979/3.897 (2.82×) |
| 3 | 2.574/2.303 (1.12×) | 10.967/3.897 (2.81×) |
| 5 | 2.573/2.303 (1.12×) | 10.966/3.897 (2.81×) |
| 9 | 2.573/2.303 (1.12×) | 10.966/3.897 (2.81×) |

**结论**：亚像素采样数对 CV 无影响（1→9 几乎不变）——光学对比度分布不是 `pixel_samples` 造成的。

**模糊核判别（关键）**：交付模型 `sigma_ccd_px=0.0` 关闭了 `_blaze_kernel`。若“缺失低频模糊”是 zernike 超调的成因，则对光学强度施加一个高斯卷积（σ>0，模拟启用核）应能同时把 zernike 从 10.97 压到 ~3.9 且 bandlimited 只从 2.57 压到 ~2.3。对光学强度施加 25×25 高斯核（`padding=12`）扫描 σ（`diag_blur_sigma.py`）：

| sigma_px | bl CV | bl ratio | z CV | z ratio |
| --- | --- | --- | --- | --- |
| 0.5 | 2.560 | 1.11 | 10.889 | 2.79 |
| 1.0 | 2.515 | 1.09 | 10.622 | 2.73 |
| 2.0 | 2.379 | 1.03 | 9.771 | 2.51 |
| 2.5 | 2.303 | 1.00 | 9.260 | 2.38 |
| 4.0 | 2.102 | 0.91 | 7.753 | 1.99 |
| 8.0 | 1.889 | 0.82 | 5.838 | 1.50 |

**结论**：无任何单一 σ 能同时匹配两探针。σ=2.5 时 bandlimited 恰好匹配（1.00）但 zernike 仍超 2.38×；要使 zernike 达 1.0 需 σ≫8，届时 bandlimited 将跌至 ≪0.82×。“缺失低频模糊”假设被否定——zernike 光学超调不是缺一个高斯卷积核造成的，而在于光学前向模型本身的低频对比度行为（振幅/散焦/残余相位在低频的结构）。

### 4.5 光学模型自由度敏感性扫描（离线，无设备）

**目的**：判断哪一个已有自由度能选择性地把 zernike 光学 CV（10.967，超实测 2.81×）拉回、同时不破坏 bandlimited（2.574，1.12×）。以 `diag_lowfreq_knobs.py` 从交付检查点逐一改动单个旋钮（其余保持交付值），比较 pre-radiometry 光学 CV。关键量为两探针各自相对实测的光学比值（交付点：zernike 2.81×、bandlimited 1.12×），两者须同时趋近 1.0。

| 旋钮 | 扫描范围（实测） | zernike 光学比（×实测） | bandlimited 光学比（×实测） | 结论 |
| --- | --- | --- | --- | --- |
| `defocus_diopter` | 0–0.05 | 2.76 → 2.98 | 1.11 → 1.13 | 两者同向微升，无选择性，排除 |
| `registration_scale` | 1.0–1.8 | 3.86 → 2.14 | 1.55 → 0.86 | 两者同向下降，z 与 bl 失配不随之消除，排除 |
| `residual_scale` | 0–1.5 | 3.27 → 2.49 | 1.18 → 1.08 | 两者同向下降，zernike 变化幅度约为 bl 的 3–5 倍，但 z 始终 ≥2.49×，无法单独修正 |
| `phase_gain` | 0.5–1.3 | 2.93 → 2.71 | 3.12 → 0.80 | bl 对该旋钮极敏感而 z 几乎不动，但 bl 在 `phase_gain≈1.0` 附近已近正确，偏离即破坏 bl，无可用点 |
| `amplitude_width_scale` | 0.5–2.0 | 1.79 → 2.93 | 1.39 → 1.08 | 唯一使 z 大幅改变的几何旋钮；收窄至 0.5 时 z 降至 1.79×，但 bl 升至 1.39×，总失配 1.18 |
| `origin` 平移 | ±20 px | 2.81（不变） | 1.12 → 1.14 | 对两探针几乎无影响，排除 |

**解读**：各旋钮中，`amplitude_width_scale` 的 z 响应最强，且单独使 z 落到 1.79×，但该点 bl 同时偏离到 1.39×，两探针的总失配仍为 1.18（交付点为 1.93）。`phase_gain` 与 `residual_scale` 分别只在 bl 或 z 上产生显著位移，且都不能同时消除失配。因此 zernike 过对比**不能靠重新标定这些已有旋钮消除**：对每个旋钮，两探针的修正方向要么同向、要么只能以牺牲另一探针为代价。这与 §5 的“尚未定位”结论相容，并将修正范围收窄为：模型是否缺失一个仅作用于低频、且与高频探针解耦的对比度结构项。

**综合**：频率依赖的光学对比度分布（zernike 超调 2.8×、`smooth` 居中、bandlimited 近正确 1.12×；`smooth` 的光学比值未逐级实测，但其 post-rad 比值 0.54–0.89 与“光学居中过对比”相容）是模型的**低频过对比**。其成因不在孔径宽度（§4.1）、窗口混叠（§4.2）、`pixel_samples`（§4.4）或模糊核（§4.4）任何一项，指向光学模型低频结构本身的建模。

---

## 5 讨论（已确立的归因）

§4.1–§4.4 的判别结果汇总如下。

**已排除的候选机制（均为实验否定）**：

- **窄高斯照明孔径（§4.1）**：加宽孔径反而使 bandlimited CV 比更低。
- **窗口跨度/FFT 混叠（§4.2）**：主导衍射结构被充分分辨（峰值位置一致、1D 谱峰一致）。
- **`_blaze_kernel` 卷积过度模糊（H1，§3/§4.3）**：交付检查点 `sigma_ccd_px=0.0`，卷积根本未施加。
- **亚像素采样失配（H3，§4.4）**：`pixel_samples` 1→9 几乎无变化。
- **缺失低频模糊核（§4.4）**：无单一 σ 可同时匹配两探针；σ=2.5 时 bandlimited 精确匹配但 zernike 仍超 2.38×。
- **物理链路未建模高频损失（H2）**：若存在，其效应应在光学阶段压低高频，但 bandlimited 光学 CV 反而略**超**实测（1.12×），与“高频损失”方向相反；结合能量守恒（无丢失），该假设与观测不相容。

**已确立的双阶段机制（§4.3 逐级追踪）**：

1. **光学阶段频率相关过对比**：光学预测（pre-radiometry）的对比度分布随频率失配——`zernike`（低频）超实测 2.81×，`smooth`（中频）居中，`bandlimited`（高频）仅超 1.12×（近正确）。模型对**低频**结构“过锐”，对高频“近准”。
2. **共享仿射 radiometry 等比例压缩**：偏移 `d = background + bias_counts/exposure ≈ 9.42` counts（> 信号均值 6.55 counts）把 CV 等比例压缩约 0.40×，无频率选择性（恒等式精确成立，§4.3）。
3. **联合后果**：等比例压缩把低频过对比拉回匹配（zernike 2.81×→1.14×），却把近正确的 bandlimited 压成低估（1.12×→0.44×）——这正是 §1 所述“`zernike` 吻合、`bandlimited` 系统性低估”表观模式的完整解释。

**尚未定位**：光学阶段低频过对比的微观成因。它不在 §4.1–§4.4 任一已测自由度中；剩余候选是光学模型在低空间频率的振幅/散焦/残余相位结构本身，或未建模的低频光学效应。该问题属模型结构层面，超出“频率相关展平”的算子定位范畴。

**改进方向**：radiometry 的压缩为均匀、无频率选择性，且与“基线 + 增益”的物理图像一致，**不应**作为修正对象；修正应指向**光学模型的低频对比度行为**——或校正低频过对比（使 zernike 光学 CV 从 10.97 降至 ~实测），或引入能表达低频展平的结构自由度。在修正落地前，bandlimited 的低估将持续存在。

---

## 6 结论

1. 五个候选机制已被实验**经验性排除**：窄高斯照明孔径（§4.1）、窗口跨度/混叠（§4.2）、`_blaze_kernel` 过模糊（§3/§4.3）、亚像素采样失配（§4.4）、缺失低频模糊核（§4.4）；此外“未建模高频损失”与光学阶段 bandlimited 略超实测（1.12×）及能量守恒不相容（§5）。
2. **bandlimited 系统性低估的双阶段根因已定位**：(a) 光学物理预测模型对**低频**探针过对比（zernike 光学 CV 超实测 2.81×，bandlimited 仅 1.12×）；(b) 共享仿射 radiometry 的基线偏移（`d ≈ 9.42` counts > 信号均值 6.55 counts）对 CV 做**等比例**约 0.40× 均匀压缩（恒等式精确成立，无频率选择性）。二者叠加使 bandlimited 从近正确（1.12×）跌为低估（0.44×），同时把 zernike 从过对比（2.81×）拉回匹配（1.14×）。
3. **修正方向**：不改 radiometry（其压缩均匀、与物理基线模型一致）；应修正**光学模型的低频对比度行为**，使 zernike 光学 CV 回归实测量级，或引入低频展平的结构自由度。具体修正方案待定。
4. 该模型仍不满足 Step-C 闭环交付门对预测像对比度/峰值结构的要求；门禁判定维持阻塞，直至光学模型低频对比度被修正并通过门禁验证。

---

## 7 关键数据与复现索引

### 7.1 数据与检查点

```
data/debug/grid1920_recalibration_20261203/delivery1920/alignment/inputs.npz
data/debug/grid1920_recalibration_20261203/delivery1920/alignment/provenance.json
data/debug/grid1920_recalibration_20261203/delivery1920/alignment/result.json
data/debug/grid1920_recalibration_20261203/delivery1920/alignment/iteration_0004.npz
```

### 7.2 代码入口

| 文件 | 作用 |
| --- | --- |
| `src/ao_shaping/tools/slm/transfer/probes.py` | `probe_grid`：`smooth` = coarse8、`bandlimited` = coarse24、`zernike` 高阶 Noll |
| `src/ao_shaping/tools/slm/transfer/fit.py` | `build_fit_model`、`fit_loss`、`fit_radiometry` |
| `src/ao_shaping/algorithm/signal_processing/physical_forward_fit.py` | `PhysicalForwardFit.prediction`、`diagnostic_callback` |
| `src/ao_shaping/algorithm/signal_processing/defocus_forward_core.py` | `apply_command_panel_layout`、`defocus_phase`、`sample_intensity`、`irradiance_scale`、`PANEL_*` 常量 |
| `src/ao_shaping/utils/wavefront/fraunhofer.py` | `focal_intensity`（酉 FFT + 零填充） |
| `src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py` | `FrozenDefocusForward._blaze_kernel`（25×25，`padding=12`） |

### 7.3 诊断脚本

```
C:\Users\zhangh\AppData\Local\Temp\opencode\diag_width_scan.py
C:\Users\zhangh\AppData\Local\Temp\opencode\diag_window_span.py
C:\Users\zhangh\AppData\Local\Temp\opencode\diag_energy_flow.py
C:\Users\zhangh\AppData\Local\Temp\opencode\diag_energy_flow_delivered.py
C:\Users\zhangh\AppData\Local\Temp\opencode\diag_pixel_samples.py
C:\Users\zhangh\AppData\Local\Temp\opencode\diag_blur_sigma.py
```

运行方式（Windows PowerShell，仓库根目录）：

```powershell
& .venv/Scripts/python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\diag_width_scan.py
& .venv/Scripts/python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\diag_window_span.py
& .venv/Scripts/python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\diag_energy_flow.py
& .venv/Scripts/python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\diag_energy_flow_delivered.py
& .venv/Scripts/python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\diag_pixel_samples.py
& .venv/Scripts/python.exe C:\Users\zhangh\AppData\Local\Temp\opencode\diag_blur_sigma.py
```

### 7.4 校验环境

pytest 运行须设置以下环境变量与参数：

```powershell
$env:AO_SKIP_CUBLAS_PRELOAD = "1"
& .venv/Scripts/python.exe -m pytest --import-mode=importlib
```

### 7.5 写作口径

本报告正文为简体中文；技术标识符、数值、哈希、路径与命令一律保持原样，不作翻译或重新舍入。报告的呈现层与证据层分离：证据以本报告与 `data/` 下检查点为准。
