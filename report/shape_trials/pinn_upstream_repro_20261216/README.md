# PINN-shaper 远场整形上游复现与物理适配准备阶段报告（2026-12-16）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/pinn_upstream_repro_20261216.py`](../../../scripts/slm/pinn_upstream_repro_20261216.py)
> **复现命令**: `python scripts/slm/pinn_upstream_repro_20261216.py --target both --stage all`
> **数据/关联脚本**: [`scripts/slm/verify_pinn_upstream_repro_20261216.py`](../../../scripts/slm/verify_pinn_upstream_repro_20261216.py)
> **数据/关联脚本**: [`tests/ao_shaping/slm/test_pinn_upstream_repro_20261216.py`](../../../tests/ao_shaping/slm/test_pinn_upstream_repro_20261216.py)
> **运行环境**: 上游复现阶段离线；追加章节引用既有2f光路对比数据与离线回放，本阶段未占用SLM/CCD/激光
> **说明**: 固定上游fc0339866bbe3dac3ad537e3c2ead5230476296f，复算DT/星形作者权重远场、移植GS对照并独立重训；DT的RMS/效率与notebook保存输出按打印精度一致。追加2f光路三方法机上负结果、模型在环改进与光瞳门控离线计划；冻结判据未放宽，四方法对照与设备放行仍未执行，不宣告Goal完成。
<!-- provenance:end -->

> **页面**: <http://127.0.0.1:3425/a/3wp64k5wiocwm2xvvs6nsfiqky/>

## 1. 摘要

本报告在固定上游版本 `fc0339866bbe3dac3ad537e3c2ead5230476296f` 上，独立复现了 PINN-shaper 的 DT 字母与星形两个远场示例：加载作者权重并用 `diffractsim` 重新传播、独立重训网络、移植上游 Gerchberg–Saxton 基线，并按上游 notebook 的最小二乘重标定、相对 RMS 与目标支撑区效率口径评价。DT 例的作者权重远场 RMS、相对 RMS、标定系数、效率与 GS 全部数值均与 notebook 保存输出逐位一致到打印精度；GS 收敛曲线第 6 次与第 60 次迭代也分别为 `2.063361e+02` 与 `1.555297e+02`，与 notebook 一致。独立训练在固定随机种子后得到 DT 远场相对 RMS `0.01877441`、效率 `0.99994043`，与作者权重的远场 Pearson `0.99954620`；星形独立训练远场相对 RMS `0.03364991`、效率 `0.99952212`，与作者权重远场 Pearson `0.99907200`。

本阶段**未占用 SLM、CCD 或激光，未产生任何机上证据**，因此不构成目标完成判定。主仓库当前有效光瞳半径的冻结门仍未通过，12 月 16 日刀口 v3 重采判定为 `DESIGN_GATE_FAILED_V3`，G1/G6 失败且 V5 半径估计发散；在这一前置条件恢复前，不能把离线模型或失败半径当作硬件成功先验。

## 2. 复现对象、版本与环境

| 项目 | 固定值 |
|---|---|
| 上游版本 | `fc0339866bbe3dac3ad537e3c2ead5230476296f` |
| 本地上游目录 | `libs/pinn-shapre` |
| 上游来源说明 | 主仓库 `.gitmodules` 的 URL 指向 fork；复现只以该本地固定提交及其保存权重为准，不混用其他分支 |
| Python | 主环境 `.venv`，Python 3.13.2 |
| 关键依赖 | `torch 2.14.0+cu132`、`numpy 2.4.4`、`scipy 1.17.1`、`matplotlib 3.10.9`、`diffractsim 2.2.13`、`jax 0.12.1`、`jaxlib 0.12.1` |
| GPU | NVIDIA GeForce RTX 5080 Laptop GPU，torch CUDA 可用 |
| 设备状态 | 未开启 SLM / CCD / 激光；无设备锁获取、无光路占用、无设备释放动作 |

作者权重 SHA256：

| 目标 | 权重 | SHA256 |
|---|---|---|
| DT 字母 | `saved_models/DT_flat-top-farfield_model.pth` | `8861bf5ecfc3f2f039448d3a47a308de9108b4874b1f61d988d16f047985691a` |
| 星形 | `saved_models/star_flat-top-farfield_model.pth` | `ddd3fee364f46d8a55164205794410b5ef259701cd0411002f797683fcd282b8` |

独立训练权重与传播数组保存在数据目录，报告只引用其数值，不把数据目录当作可提交证据层。

## 3. 理论与方法

上游示例求解远场 Monge–Ampère 光束整形方程：在相位-only 孔径上寻找映射，使高斯入射场经标量远场衍射后形成给定目标辐照度。复现严格沿用 notebook 的物理量与离散化，而非另设“等效尺度”：

| 参数 | 值 |
|---|---|
| 源平面范围 | `extent_source = 1000 µm` |
| 入射超高斯束腰 | `w_I = 50.6/100 × 1000/2 = 253 µm` |
| 波长 | `1.0 µm` |
| 入射强度 | `I(x,y) = exp(-(r/w_I)^2)^2` |
| 目标 | 对 `DT.png` / `star.png` 做 `scipy_gaussian_filter(..., 10, mode="nearest", cval=0)`，float32，插值域 `[-1,1]²`、`align_corners=True` |
| 网络 | FCNN，`num_features=150`；DT 4 隐藏层，星形 3 隐藏层；硬约束 `x²+y²` 乘可学习标量；`symmetry=None` |
| 损失 | `residual_power=1.5`，`loss_weights=[100,1,1]`，Adam 阶段 `effective_noise=0` |
| 训练schedule | Adam 1000 步/1000 域点 lr `1e-3`；Adam 2000 步/15000 域点 lr `1e-4`；L-BFGS 22500 域点，噪声 `0.001` 后接 `0`，DT 上限 4000+2800，星形 1000+800 |
| 相位换算 | `Φ = net(x/M,y/M)·f_scale·(2π/λ)·M/phi_scale`，`phi_scale=8` |
| 远场传播 | `diffractsim.MonochromaticField(wavelength=1.0 µm, extent=1000 µm, Nx=Ny=2048)`，`get_farfield()` 原生 FFT 角网格 |

评价沿用 notebook：`[-1,1]²` 内最小二乘重标定后计算 RMS/相对 RMS；效率为目标支撑区（目标强度大于 `1e-3×max(target)`）通量除以入射通量。该效率是上游仿真口径，**不是**主仓库冻结的 `ee_roi`，两者分母与坐标域不同，不可互换。

## 4. 复现实现

复现脚本为 `scripts/slm/pinn_upstream_repro_20261216.py`，不修改上游包，三个阶段如下：

1. `pretrained`：校验上游 HEAD，加载作者权重，重建 `get_phi_spline(shape=(1000,1000))`，调用 `diffractsim` 重新传播，计算 RMS、效率并保存相位/远场/剖面图。
2. `gs`：把 DT notebook 第 24 单元的 GS 工具原样移植；DT 为 notebook 原路径，星形为同一工具在星形目标上的明确移植（上游星形 notebook 没有 GS 对照）。
3. `train`：显式固定 `torch`/`numpy`/CUDA 种子为 0，按 notebook 的四阶段训练，保存权重、训练日志、相位与远场，并与作者权重做包裹相位差和远场 Pearson 比较。

离线校验脚本 `scripts/slm/verify_pinn_upstream_repro_20261216.py` 检查提交哈希、DT notebook 保存数值、GS 收敛曲线与两目标指标块；自动化测试 `tests/ao_shaping/slm/test_pinn_upstream_repro_20261216.py` 覆盖版本常量、参数、纯函数与本地产物门。

## 5. 结果

### 5.1 DT 字母：作者权重与 GS 的 notebook 数值逐项一致

| 方法 | RMS | 相对 RMS | 标定系数 | 效率 | 目标区通量 |
|---|---:|---:|---:|---:|---:|
| 作者权重（本次复算） | `1894.85338163` | `0.02970031` | `0.99897713` | `0.99982228` | `100511.68841124` |
| 作者权重（notebook 保存输出） | `1.894853e+03` | `2.970030e-02` | `9.989771e-01` | `99.982228%` | `1.005117e+05` |
| GS（本次复算） | `14426.00732085` | `0.22611608` | `0.99318163` | `0.95898563` | `96406.39838536` |
| GS（notebook 保存输出） | `1.442601e+04` | `2.261161e-01` | `9.931816e-01` | `95.898563%` | `9.640640e+04` |

入射通量 `100529.6` 量级、目标支撑面积 `0.951069`、目标阈值 `340.55690625` 与 notebook 一致。GS 第 6/60 次迭代 RMS 分别为 `206.3361` / `155.5297`，本次曲线为 `2.063361e+02` / `1.555297e+02`，按打印精度完全一致。

![DT 作者权重与远场](figures/dt_pretrained_summary.png)

*图 1：DT 作者权重的包裹相位、远场预测与平滑目标；相位显示窗为 `[-0.2,0.2] mm`，远场显示窗为 `[-1,1]` 角域。*

![DT GS 对照](figures/dt_gs_summary.png)

*图 2：DT 的 GS 相位、远场与收敛；GS 使用 notebook 的 `num_iter=60`、`random_seed=1`。*

### 5.2 独立训练

| 目标 | 训练耗时 | 末次 test loss | 远场 RMS | 相对 RMS | 效率 | 对作者权重远场 Pearson |
|---|---:|---:|---:|---:|---:|---:|
| DT | `354.50 s` | `5.39e-6`（Interior `5e-8`） | `1197.79061870` | `0.01877441` | `0.99994043` | `0.99954620` |
| 星形 | `85.55 s` | 见训练日志 | `2969.45668780` | `0.03364991` | `0.99952212` | `0.99907200` |

DT 作者权重末次 test loss 在 notebook 中为 `3.68e-06`；本次独立训练为 `5.39e-06`，差异来自上游 notebook 未固定随机种子、域点采样与噪声阶段实现的随机性，远场指标仍高度一致。包裹相位差 RMS 为 DT `1.79438556 rad`、星形 `2.02257709 rad`，但远场 Pearson 分别达到 `0.99954620` 与 `0.99907200`：这符合相位-only 远场问题的非唯一性（整体 piston、符号/平移对称与相位卷绕均可不同），**不能用相位差大来否定远场复现**。

DT 独立训练权重 SHA256 为 `cd5cb47ab0cb78feaaccc6bb8647ed66f2d6f03caae9d3bfbe31c6537eb885c7`。

![DT 独立训练](figures/dt_independent_seed0_summary.png)

*图 3：固定种子 0 的 DT 独立训练结果与作者权重远场高度一致。*

### 5.3 星形示例

| 方法 | RMS | 相对 RMS | 标定系数 | 效率 | 目标区通量 |
|---|---:|---:|---:|---:|---:|
| 作者权重 | `2403.95204251` | `0.02724161` | `0.99667627` | `0.99955206` | `100484.52307657` |
| 移植 GS | `20092.48744158` | `0.22768826` | `0.99503010` | `0.95946433` | `96454.52142724` |
| 独立训练 | `2969.45668780` | `0.03364991` | `0.99470800` | `0.99952212` | `100481.51382814` |

星形 notebook 没有保存 GS 数值，因此这里只报告**明确移植**的 GS 结果，不把它称作“作者星形 GS 基线”。作者权重效率 `0.99955206`、独立训练 `0.99952212`，两者远场 Pearson `0.99907200`，说明星形同样被独立复现。

![星形作者权重](figures/star_pretrained_summary.png)

*图 4：星形作者权重的包裹相位、远场预测与平滑目标。*

![星形 GS 对照](figures/star_gs_summary.png)

*图 5：同一 GS 工具移植到星形目标的远场；非上游 notebook 原生基线。*

![星形独立训练](figures/star_independent_seed0_summary.png)

*图 6：固定种子 0 的星形独立训练结果。*

## 6. 偏差与不确定性

1. DT 作者权重与 GS 的 notebook 保存数值全部按打印精度一致；可判定为**严格复现**。独立训练的 loss 与作者 notebook 不同，但输入随机性未固定，且远场指标与相位非唯一性解释了差异。
2. 星形 notebook 不保存可对照的 RMS/效率数值，故星形结论是“同一脚本、同一物理口径下作者权重与独立训练相互印证”，不是与星形 notebook 数值逐位比对。
3. `.gitmodules` URL 指向 fork，主仓库当前提交已固定上游 HEAD 且权重哈希已记录；报告不宣称使用官方仓库同名目录。
4. 本阶段全部为离线标量远场仿真与训练，**没有**把仿真效率 `eta` 冒充主仓库冻结的 CCD `ee_roi`，也没有把 GS 或 blaze 当作 transfer shaping。

## 7. 物理适配依据与优化方向（尚未上机）

既有主仓库证据给出以下硬约束：

- 冻结三指标定义只认 `src/ao_shaping/algorithm/signal_processing/multishape_objective.py` 的 `ee_roi`、`core_cv`、`target_pearson`；EE 分母为平场全帧总能量，CV 分母为逐形状平场核心掩膜均值，Pearson 在整窗上计算；扣台基、扣零级仅作诊断，不能翻案。
- 当前 600 px 目标的冻结几何为 CCD `(1944,2592)`、中心 `(1654.8,1107.1)`、边长 `600 px`、采样窗 `800 px`；软件测量窗与零级盘不得重叠。
- 实测平场 FWHM `16×13 CCD px = 35.2×28.6 µm`，600 px 目标约为 PSF 宽度的 37 倍，几何可达；但这不代替受照光瞳与相位盘映射验证。
- 历史有效光瞳先验 `R=262 px @ (1050,712.5)` 属于旋转前坐标；旋转后中心先验 `(1320,824.5)` 的半径未通过门控。`r*=700 px` 是面板边缘裁切伪影，r1 刀口不可辨识，v3 重采 G1/G6 与 V5 均失败。
- 真正的 transfer shaping 是 `DifferentiableUniformityOptimizer` 60 步，从 `gs_seed` 出发并带 RMS cap / 去 piston / 去 tilt；12 月 9 日 blaze 盘只是几何对照，不能充当算法基线。
- 12 月 16 日零级配对结果 `ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED`：零级比 `0.780254 < 0.90`，`core_cv` 未过；该结论保留，不因后续选优翻案。

据此，优化版 PINN 的候选方向是：在训练损失中加入光瞳内门控、面板坐标映射、PSF/曝光感知前向与零级泄漏惩罚，并只在通过冻结门的有效光瞳参数上训练；在门控恢复前，这些只作为**待验证假设**，不宣告优于原版 PINN、GS 或 transfer。

## 8. 四方法设备对照预注册（待人工放行）

目标集合为上游 DT 字母、上游星形、主仓库十字与星形。四方法固定为：原版 PINN（作者权重或同配置独立权重，二者择一并在采集前锁定）、优化版 PINN、GS（同目标同网格）、真正 transfer shaping（`DifferentiableUniformityOptimizer` 60 步）。每个目标必须同入射、同光路、同曝光、同相位盘编码、同位置、同评价窗与同分母；重复次数、冻结窗口和判定规则在采集前写入独立计划并绑定 issue #269。判定只使用未扣减的 `ee_roi` 更高、`core_cv` 更低、`target_pearson` 更高，且优化版 PINN 对每个目标同时严格优于 GS 与 transfer；逐次联合胜数与中位数一并报告。

当前**不启动**采集，原因见第 9 节。设备纪律要求：任何 SLM/CCD/激光占用在开始与结束时明确报告设备、操作、释放时间，异常立即安全停止。

## 9. 阻塞证据与本阶段结论

- `data/capture/pupil_knife_v3_20261216_retry/pupil_knife_v3_device_result.json`：`verdict=DESIGN_GATE_FAILED_V3`、`passed=false`、`criteria_judged=false`；G1=false、G2–G5=true、G6=false；V5 失败，`corr(R,s)=-0.982997`、`se_R=18.55 px`、`R_shared=233.78 px`、`s=132.25 px`、`cx=(1015.80,717.83)`、`W_x=253.39 px`、`W_y=255.03 px`。该半径不可采纳。
- 12 月 15 日 r1 刀口与 12 月 16 日另一轮采集同样未通过冻结门；不存在可替代的已验证当前半径。
- 12 月 16 日设备窗口预检在未打开 SLM/CCD/激光的情况下安全停止：锁文件不存在；SLM 的 FTDI FT601 桥接器在首次 present-only 枚举中可见，随后 present-only 枚举中不可见而仅余状态 `Unknown` 的旧实例；USB3.0 Camera 仍可见。按硬件纪律未对缺失设备重试 `open()`，也没有可加载的冻结相位盘或曝光下发。预检记录见 `data/debug/pinn_shaper_preflight_20261216.json`。
- 因此本阶段结论仅为：**上游 PINN-shaper 两个远场示例已在固定版本上完整离线复现，GS 对照与独立训练一致；物理适配优化方向与四方法预注册已建立，但设备对照与最终 Goal 判定仍未开始，不能宣称完成。**

## 10. 复现命令

```powershell
cd D:\Projects\TIFO\AO-shaping
.\.venv\Scripts\python.exe scripts\slm\pinn_upstream_repro_20261216.py --target both --stage all
.\.venv\Scripts\python.exe scripts\slm\verify_pinn_upstream_repro_20261216.py
.\.venv\Scripts\python.exe -m pytest tests/ao_shaping/slm/test_pinn_upstream_repro_20261216.py -q
.\.venv\Scripts\python.exe scripts\sync_report_provenance.py --check
```

对应 issue：<https://github.com/ywzhang909/AO-shaping/issues/269>。

---

## 11. 追加（2026-12-17）：当前 2f 光路上算法的机上复现效果

> 范围声明：§1–§10 记录上游复现阶段，该阶段未占用设备。本节追加的是**其后**在主仓库 2f 光路上独立完成的算法对比（采集于 2026-12-14，判定口径于 2026-12-15 裁决），不是上游复现自身的设备证据，也不改变 §7–§9 的门控结论。本节未新增设备会话；三次原有会话均正常收尾并释放占用。

### 11.1 采集与判定口径

- 按六步探测确认光路有效后，以实测平场曝光 `0.022 ms` 重采无目标校准探针，完成 400 步八参数 nuisance 拟合，导出 `net` 与 `net_tto` 各 450 步相位盘；`transfer` 相位盘沿用既有冻结盘。
- 六盘共用曝光阶梯 `1.1/1.2/1.3/1.4 ms` 全部通过峰值与饱和检查，选定 `1.2 ms`；平场三帧门峰值中位数 `3058`、帧间漂移 `5.72%`、饱和像素 `0`。采集前冻结配置 SHA 为 `199af199027bd7fa0081d7e2e919f59085b5dabe1cc4c70e2dd94b00b4ee35fc`。
- 正式采集共 `33` 帧（3 帧平场＋30 帧成形），逐帧 SHA 复核 `33/33` 一致；判定复用冻结分母实现，三项指标只取未扣减的 `ee_roi`、`core_cv`、`target_pearson`，扣台基值仅作诊断。分子曝光 `1.2 ms`、分母由 `0.022 ms` 平场线性外推 `×54.5455`，三种方法共用同一分母，故方法间相对比较不受外推系数影响。

### 11.2 远场光斑实测变化

（远场五帧对比 GIF：`data/debug/target_phase_net_machine_20261214/comparison_v4/figures/farfield_v4_comparison.gif` 未入库）

*图 7：当前 2f 光路上的机上实测远场，十字与星形各三盘、每盘 5 帧；红线为目标轮廓，青圈为零级盘（`r=40 px`）。图中光斑为 CCD 原始帧，不是仿真渲染。*

组中位数与逐例判定如下（`net_tto` 为模型在环更新后的相位盘）：

| 形状 | 方法 | `ee_roi` | `core_cv` | `target_pearson` |
|---|---|---:|---:|---:|
| 十字 | `net` | 0.00022 | 0.16812 | 0.2708 |
| 十字 | `net_tto` | 0.00036 | 0.19509 | 0.5260 |
| 十字 | `transfer` | 0.00004 | 0.00294 | -0.0271 |
| 星形 | `net` | 0.00066 | 0.13556 | 0.4692 |
| 星形 | `net_tto` | 0.00068 | 0.11155 | 0.5459 |
| 星形 | `transfer` | 0.00011 | 0.00273 | -0.0510 |
| 两组 | `net` | 0.00042 | 0.14548 | 0.3677 |
| 两组 | `net_tto` | 0.00051 | 0.14476 | 0.5348 |
| 两组 | `transfer` | 0.00007 | 0.00277 | -0.0384 |

按冻结的三指标联胜规则（`ee_roi` 更高且 `core_cv` 更低且 `target_pearson` 更高）：`net` 为 `0/10`，`net_tto` 为 `0/10`，组级均为 `false`。因此机上结论是**负结果**：网络盘在 `ee_roi` 与 `target_pearson` 上明确优于迁移基线，但迁移盘的 `core_cv≈0.0028` 已接近均匀场下界，任何真实成形的网络盘都不可能满足 `core_cv` 下降，该项在本次对比中结构性不可达。这是判据分辨力问题，不作为放宽或改判实测结论的理由；冻结规则保持不变。完整证据见 `data/debug/target_phase_net_machine_20261214/comparison_v4/REPORT_v4.md` 与 `formal_capture/analysis_v4.json`。

## 12. 追加：改进计划与改进后效果

### 12.1 算法侧：模型在环的目标一致性改进

- 计划：对 `net` 导出的相位继续做 450 步模型在环更新，使预测远场更贴近目标；只在模型可微指标上迭代，机上使用同一套冻结三指标判定，不以模型分数代替 CCD 裁定。
- 改进后实测效果：相对 `net`，`net_tto` 两组中位 `ee_roi` 由 `0.00042` 升至 `0.00051`、`target_pearson` 由 `0.3677` 升至 `0.5348`，`core_cv` 由 `0.14548` 微降至 `0.14476`；星形的 `core_cv` 由 `0.13556` 降至 `0.11155`。但逐例与组级联胜仍为 `0/10`、`false/false`，并未通过冻结门。
- 逐迭代相位与预测远场回放如下，用于展示更新方向与收敛过程；**逐帧为离线模型预测，不是机上采集**，图内指标为模型空间可微损失项，不是冻结的机上裁定口径。

（十字逐迭代回放 GIF：`data/debug/target_phase_net_machine_20261214/comparison_v4/net_tto_replay/gifs/net_tto_cross_iterations_small.gif` 未入库）

*图 8：十字目标迭代 `0–450` 的相位与预测远场（每 5 步抽 1 帧，离线模型预测，非实测）。*

（星形逐迭代回放 GIF：`data/debug/target_phase_net_machine_20261214/comparison_v4/net_tto_replay/gifs/net_tto_star_iterations_small.gif` 未入库）

*图 9：星形目标同一回放（离线模型预测，非实测）。回放末步相位与 v4 导出的 `net_tto` 相位数值一致：十字 RMS `4.42e-4 rad`、星形 RMS `2.59e-4 rad`，GPU 浮点非确定性导致非逐位相等。*

### 12.2 光路侧：光瞳中心门控的恢复计划与离线验证效果

- 计划：对 2026-12-16 刀口复测中失败的原始平台判据，先用冻结剖面做平台增益模型化并重构为可测的几何覆盖＋平台残差判据；再把扫描起点内移到光瞳近侧边缘外 `250–500 px`、保留尾部平台，并以更宽窗口半宽与多帧平均压低噪声。阈值与样本量须在独立预注册中冻结并经人工批准后才可用于新采集；未获放行不得上机。
- 改进后离线效果：平台增益模型把六窗平台残差压到接近噪声底（x `0.0117–0.0127`、y `0.0323–0.0338`），重构后的几何覆盖与平台残差判据六窗全部通过；但可分离性仍不满足（`corr(R,s)=-0.9736`、`s=129.96 px`），**不能据此推翻 v3 门失败**。在含实测噪声与经验平台起伏的合成中，扫描起点内移 `250–500 px` 后三组场景的半径与模糊宽度估计均通过可分离性判据，这只是采集设计依据，不是新的机上证据；多帧平均目标为噪声／跨窗跨度比 `<0.005`，亦待现场验证。
- 依据：`../../../report/beam-shaping/logs/plans/pupil_knife_v4_b2_plateau_model_note_20261217.md` 与 `scripts/slm/hwverify_pupil_knife_v4_plateau_b2_20261217.py`；原始冻结数据 `data/capture/pupil_knife_v3_20261216_retry/` 未改动。预注册与设备放行状态以 `../../../../../../docs/dev/plans/` 的最新文件为准。

### 12.3 仍未解除的边界

- 四方法设备对照（issue #269）仍未执行；本节的机上数据是此前三方法对比，不能替代其判定。
- 冻结三指标规则、v3 刀口门失败与 12 月 16 日零级抑制负结果均保留；离线模型与合成结果不构成翻案。
- 未新增设备占用；任何后续上机须先完成预注册批准与人工放行，并在 `data/debug/` 留存全部设备数据。
