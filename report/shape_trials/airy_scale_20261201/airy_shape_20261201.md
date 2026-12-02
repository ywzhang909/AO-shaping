# 理想衍射极限光斑（Airy）：形状入库、尺度换算与实验系统自动标定（2026-12-01）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/airy_scale_probe_20261201.py`](../../../scripts/slm/airy_scale_probe_20261201.py)
> **数据/关联脚本**: [`scripts/slm/direction_abba_capture_20261201.py`](../../../scripts/slm/direction_abba_capture_20261201.py)
> **运行环境**: 纯离线判读（复用 r2 采集目录；不占 SLM / CCD / 激光）
> **说明**: `airy` 形状注册与栅格化、衍射极限尺度公式、由斜坡与零相位参考斑反解焦距/口径，以及该形状在本实验系统闭环目标函数中的可用边界。
<!-- provenance:end -->

## 摘要

本轮给「迁移学习闭环整形」的形状库加入了 **`airy`（艾里斑 / 理想衍射极限光斑）**，并把衍射极限公式与实验系统自动标定落地成库函数 + 一个可离线复算的探针脚本。全部数字来自 `direction_abba_20261201_r2` 采集目录里已有的 9 个标定探针（零相位参考帧 + 周期 64/128 的 ±1 斜坡），**本轮未新开设备**。

四点结论：

1. **形状已可用**：`airy` 进入形状词表与 transfer 校验闸，栅格器按 `I = (2·J1(v)/v)²`、`v = 3.8317·r/r0`；语义钉死为 **`side` = 第一零点直径**（`r0 = radius = side/2`），与既有 `target_at` 的 `radius_ratio = side/size` 天然一致，不需要改目标的 extent。
2. **焦距自检成立**：斜坡探针反解 `Kx = 7550.95`、`Ky = 7574.97`（理论 `λf/(p_slm p_ccd) = 7556.82`），相对偏差 0.078% / 0.240%；反解 `f_mean = 0.12510 m`，与标称 **0.125 m** 差 **0.081%**。与历史 `slm_geometry_calib_20261111.npz` 的 `Kx` 差 0.061%，`Ky` 差 0.708%。
3. **光斑尺寸自洽但异于历史标定**：零相位参考斑 `FWHM = 14.293 px`（x 14.678 / y 13.908 的平均），由它反解 `r0 = 16.94 px`、`D_eff = 4.35 mm`、建议目标边长 `side = 33.89 px`。与 npz 的 `fwhm0 = 15.404 px` 差 **7.21%**。
4. **必须知道的三条物理边界**：本实验系统**无硬光阑** ⇒ 实测光斑没有零点、没有环，`EE90 = 57.25 px` 比同 `r0` 的合成艾里（29.54 px）大 **93.8%**；`D_eff` 只对这一份采集成立；把 1 倍衍射极限尺寸（`side ≈ 15.4 px`）直接当闭环目标会让目标函数退化到 **9 px 核心**。

## 1. 当前现状与最优路线

| 项目 | 本轮结果 | 裁定 |
|---|---|---|
| `airy` 形状注册 | 词表 12 个形状之一；transfer 校验闸、GUI 两处选项表同步 | 达标 |
| 栅格化正确性 | 中心 1.0、`r0` 处 ≈1.6e-12、第一环峰在 `r = 1.34 r0`（采样下 42 vs 42.88） | 达标 |
| ROI / 掩膜口径 | `target_shape_roi` 与 GS-refine 掩膜均取主瓣 `r <= r0`（不是整幅方框） | 已修，见 §2.2 |
| 焦距自检 | `Kx` 偏理论 0.078%、`Ky` 0.240%；`f_mean` 偏标称 0.081% | 达标 |
| 光斑尺寸 | `FWHM 14.293 px`、`D_eff 4.35 mm`、`side 33.89 px` | 自洽，异于历史 7.21% |
| 是否真是艾里斑 | 无零点、`EE90` 偏合成艾里 +93.8% | **不是**，是高斯包络长尾斑 |
| 闭环可用性 | 1 倍尺寸下目标核心 9 px；`side ≈ 34 px` 核心 89 px | **1 倍尺寸不可用** |

**最优路线**：保留「形状 + 衍射公式」这套参考口径（它给出的是**判读基线**，不是可造目标），但闭环目标不要取 `side = 2·r0`。可实现的下一步是取 **`side = k·2r0`（k ≈ 2–4）的主瓣** 作为形状约束——即要求光斑比衍射极限大 2–4 倍的圆盘状光斑（该尺寸在本实验系统可实现），同时把实测 `r0`/`FWHM`/`EE90` 作为「离衍射极限还有多远」的量化基线。若要真出艾里环，物理上必须先有硬光阑（刀口/针孔/相位掩膜），这不是靠优化相位能补的。

## 2. 形状语义与代码落点

### 2.1 语义

- 唯一栅格化工厂：`utils/image/target/patterns.py::create_target_shape`，新增 `_pat_airy`，`I = (2·J1(v)/v)²`，`v = 3.8317·r/r0`，`|v| < 1e-6` 取极限 1；`radius <= 0` 直接 `ValueError`。
- `radius`（即 `radius_ratio·min(h,w)/2`）**就是第一零点半径 r0**；因此 `side`（由 `radius_ratio = side/size` 派生）= **第一零点直径 2·r0**。这一条写进了 `create_target_shape` 的 Args 与模块 docstring。
- 词表：`TARGET_SHAPE_CHOICES` 与 `TRANSFER_SHAPE_CHOICES` 含 `airy`，`POLYGON_SHAPE_CHOICES` 与 `DIFFERENTIABLE_SHAPE_CHOICES` **不含**（前者是面积归一化多边形族，后者是 `create_target_mask` 的合法集——把 airy 放进去会落进 `else` 被静默当成 Gaussian，比拒绝更糟）。
- `SHAPE_PARAMETER_FIELDS["airy"] = ()`：airy 没有专属配置旋钮，尺寸完全由 `target_side` 派生（与 `circle` / `spot` / `pentagon` 同列）。
- `tools/slm/transfer/workflow.py` 的校验闸由 `POLYGON_SHAPE_CHOICES` 改为 `TRANSFER_SHAPE_CHOICES`，airy 与 circle 才能通过 `TransferSession.validate()`。

### 2.2 两处会静默算错的地方（已修）

| 位置 | 原行为（收下 airy 但算错） | 现行为 |
|---|---|---|
| `utils/image/target/metrics.py::target_shape_roi` | 词表合法性检查放行 airy，但支撑域判据是 `template > 0`；艾里斑在像素网格上处处 >0 ⇒ 返回**整个方形 ROI** | `radius_ratio = 1.0`（`size` = 第一零点直径）+ 支撑域 `r <= r0`；`size=20` 时 ROI 是直径 20 的圆盘，框角 `(23,23)` 为 False |
| `optimizer/wfless/slm_gs_refine.py::_rasterise_target` / `_target_shape_mask` | airy 落进通用分支 ⇒ 忽略 `side`（`r0 = 0.3·min/2`），掩膜 `>0` ⇒ **整幅画布当目标** | 并入 `circle/spot/pentagon` 分支（`r0 = side/2`）；掩膜取主瓣 `r <= side/2`。`side=100` 时掩膜占比 12.0%，与同尺寸圆盘同口径 |

这两处都不是「airy 能不能通过校验」的问题，而是**通过校验之后给出错误掩膜**。修完后 `test_gs_refine_target_shapes.py` 58 passed（含 2 条新增 airy 用例）、5 个形状词汇表文件 260 passed。

## 3. 公式与换算（唯一实现：`tools/slm/panel/target_size.py::OpticalLimits`）

| 量 | 公式 | 代码成员 | 数值（标称几何） |
|---|---|---:|---:|
| 角→像素 | `f / p_ccd` | `ccd_px_per_rad` | 56 818.2 px/rad |
| 斜坡增益 | `λ f / (p_slm · p_ccd)` | `ramp_gain_px` | 7 556.82 |
| 周期 → 一级位移 | `ramp_gain_px / Λ` | `ramp_period_to_shift_px` | Λ=64 → 118.06 px |
| 反解焦距 | `f = K · p_slm · p_ccd / λ` | `focal_from_ramp_gain` | — |
| 艾里第一零点 | `r0 = 1.21967·λf/D` | `airy_first_zero_radius_m/_px` | — |
| 艾里 FWHM（直径） | `0.8436·r0 = 1.0289·λf/D` | `airy_fwhm_diameter_px` | — |
| 反解口径 | `D = 1.0289·λf/(FWHM_px · p_ccd)` | `aperture_from_fwhm_px` | — |

推导（写进 `ramp_gain_px` 的 docstring）：相位坡度 `g`（rad / SLM px）使光偏转 `θ = λg/(2π p_slm)`，相机位移 `= fθ/p_ccd = [λf/(2π p_slm p_ccd)]·g`；本属性给 2π 倍的系数，故 `K = 2π·C` 与 `ramp_gain_px` 是同一个量。这条恒等式就是「用斜坡量相机位移 ⇒ 反解焦距」的自检依据，`--self-test` 的 `aperture_fwhm_r0_closure` 往返误差 2.15e-16。

## 4. 实测结果（`airy_scale.json`，离线读 r2 目录）

### 4.1 斜坡 → K → 焦距

| 轴 | 探针 | `C` (px per rad/SLM px) | `K = 2πC` | 残差 RMS | `f_est` (m) | 偏理论 `ramp_gain_px` |
|---|---:|---:|---:|---:|---:|---:|
| x | 4（Λ=64/128 × ±1） | 1201.7716 | 7550.95 | 0.487 px | 0.124903 | 0.078% |
| y | 4（同上） | 1205.5943 | 7574.97 | 0.096 px | 0.125300 | 0.240% |
| 合并 | 8 | — | — | — | **0.125102** | **0.081%**（vs 标称 0.125 m） |

逐点相对理论位移的残差：Λ=64 的 ±1 为 0.40/0.82 px，Λ=128 的 ±1 为 1.45/0.15 px。**Λ=128 的两点带系统性偏差**（+1 级只离零级约 59 px，落在零级长尾的射程内，掩膜半径 28.6 px 挡不住包络），Λ=64 的档位更干净；这也是 `Ky` 与历史 npz 差 0.71% 的直接嫌疑。

### 4.2 零相位参考斑 → FWHM → r0 / D_eff

| 量 | 值 | 口径 |
|---|---:|---|
| `FWHM_x` / `FWHM_y` | 14.678 / 13.908 px | 过质心的行带/列带均值剖面，半高线性插值 |
| `FWHM`（直径，取两轴平均） | **14.293 px** | 光斑略椭圆（两轴差 5.5%） |
| `EE90` 直径 | **57.25 px** | 窗口内 90% 环绕能量直径（**不是**二阶矩） |
| 质心 | (1228.196, 1103.647)，帧间 std 0.020 / 0.111 px | 5 帧，曝光 0.066 ms |
| 峰值 / 窗口底噪 | 33 524 counts/ms / 233.33 counts/ms | 已按 `counts/ms` 归一 |
| `r0` | **16.94 px**（= FWHM/0.8436） | 等效量，见 §5 |
| `D_eff` | **4.35 mm** | 由 FWHM 反解 |
| 建议目标 `side` | **33.89 px**（= 2·r0） | 若把 1 倍衍射极限当目标 |

### 4.3 与历史标定对照

| 对照项 | 本轮 | 历史 | 偏差 |
|---|---:|---:|---:|
| `Kx` | 7550.95 | 7555.52（npz） | 0.061% |
| `Ky` | 7574.97 | 7628.99（npz） | **0.708%** |
| `FWHM` | 14.293 px | 15.404 px（npz `fwhm0`） | **7.21%** |
| `f`（由 npz K 反解） | 0.125102 | 0.124979 (Kx) / 0.126194 (Ky) | 0.10% / 0.87% |

焦距这一环是稳的（两代数据都在 0.125 m ±0.1%）；`Ky` 与 `FWHM` 的偏差落在「同一实验系统不同日/不同曝光」的正常范围，不能当成故障，但也不能当成已知常数——报告里所有 `D_eff` 类数字都必须带目录名。

## 5. 物理边界判读

1. **本实验系统造不出艾里斑**。`sim2f/optics.py` 与 `sim_vs_hw_20261023.md` 已记录：照明是高斯包络、**无硬光阑**，焦面斑没有可测的零点与环。本轮 `EE90/FWHM = 4.01`，同 `r0` 的合成艾里只有 `2.07`（29.54 px）——实测比理想多 **93.8%** 的环绕能量直径，形态上是「主瓣 + 长尾光晕」，不是 `J1` 斑。所以 `r0 = 16.94 px` 是**由 FWHM 反推的等效第一零点**，不是几何零点。
2. **`D_eff = 4.35 mm` 只对本目录成立**。仓库里此前只有三个相差 2–3 倍的 `D` 代理（`beam_w0_px = 120`、`forward_fit amplitude_width = 260`、FWHM 反推 170–400 px 对应口径），没有一个可当常数。要真 `D`，得做刀口/孔径扫描或按实际光阑尺寸算。
3. **曝光不同**：参考帧 0.066 ms、斜坡探针 0.124 ms（r2 采集当时的自适应曝光）。全部按 `counts/ms` 归一，线性假设已过自检（`--self-test` 的合成斜坡在同一曝光下反解误差 <0.5%），但「同一曝光重采一次」才能把这层不确定性关掉。

## 6. 闭环可用性：1 倍尺寸不能用

`ShapeObjective` 的支撑域是 `box = target > .5`，再 `binary_erosion(2)` 得 `core`；`airy` 的 `target > .5` 恰好是 **FWHM 盘（直径 0.42·side）**。在 512×512 网格上实测：

| 目标 `side` | `r0` | `box` 像素 | `core` 像素 | 4×4 分区单元 |
|---:|---:|---:|---:|---:|
| 15.40（1 倍衍射极限） | 7.70 | 37 | **9** | 1.8 px |
| 33.89（2 倍） | 16.94 | 161 | 89 | 3.8 px |
| 60.0（3.9 倍） | 30.0 | 505 | 373 | 6.2 px |

- 1 倍尺寸下核心只有 9 px，`_build_partitions()` 的 4×4 分区落在 1–2 px 的格子上，CV / 分区 / 边界项全在噪声量级——这类目标即使 `core` 非空也不该拿去闭环。
- 2 倍尺寸可用但偏薄；3–4 倍（`side ≈ 60–120 px`）才是这个目标函数正常工作了几轮的数量级（历史 `side=1200` 是另一套放大口径，不可直接类比）。
- 另外 `target_extent_px` 对 airy 取 `side`（主瓣包围盒），而解析艾里的环可延到 `≈1.9·side`；本实验系统环不可达、目标权重也只在主瓣内，因此可接受；若将来真出环，须把 extent 放到 `≈2·side` 并接受能量分散。

## 7. 改进两栏

| 本轮已做 | 下一轮建议 |
|---|---|
| `airy` 进词表、transfer 闸、GUI 选项表；栅格器与 `side` 语义钉死 | 保持；不再往 `POLYGON` / `DIFFERENTIABLE` 视图里塞 airy（前者是归一化多边形族，后者会静默退化成 Gaussian） |
| 修掉 `target_shape_roi` 与 GS-refine 掩膜「收下但返回整幅方框」的两处 | 给 `ShapeObjective` 加一条**目标核心像素数下限**（例如 `core >= 32 px` 或 `box >= 5×5`），低于即报错并提示「该目标尺寸在本实验系统不可闭环」——比现在静默退化到 9 px 好 |
| 衍射公式落到 `OpticalLimits`（唯一实现），`--self-test` 合成闭环 1e-16 | 把 `D_eff` 与 `r0` 的**来源目录**写成 JSON 必填字段（当前在 `run_dir` 里，但报告引用时容易丢） |
| 用 r2 已落盘探针完成 K/f/FWHM/r0 标定（未占设备） | 选一个明确目标：**(a)** 同一曝光重采 reference+ramp 复核 `Ky`/`FWHM` 偏差（约 4 min 占机）；**(b)** 直接进闭环，目标取 `side = 2–4 倍衍射极限` 的主瓣 |
| 报告写清「无硬光阑 ⇒ 无环、EE90 偏大 93.8%」 | 若确实要艾里环：先上硬光阑（针孔/刀口/相位掩膜），再谈形状；否则把 airy 只当**判读基线**（理想尺寸 + EE 曲线），不当可造目标 |

## 8. 复现命令

```powershell
# 合成自检（无设备）
.\.venv\Scripts\python.exe scripts\slm\airy_scale_probe_20261201.py --self-test

# 离线判读 r2（读 manifest + sample_*.npz，不占设备）
.\.venv\Scripts\python.exe scripts\slm\airy_scale_probe_20261201.py `
  --run data\debug\slm_transfer\direction_abba_20261201_r2

# 形状与掩膜
.\.venv\Scripts\python.exe -m pytest tests\ao_shaping\utils\test_targets.py `
  tests\ao_shaping\optimizer\wfless\test_gs_refine_target_shapes.py `
  tests\ao_shaping\tools\slm\test_target_size.py -q
```

产物：`report/shape_trials/airy_scale_20261201/airy_scale.json`（9 探针、6 条 warnings、无 NaN/Inf）与同名 `.md`（脚本自动生成）。
