# 阶段3对照实验报告：反演相位盘 vs 迁移优化器终盘（同曝光）

- 生成时间：2026-12-23
- 实验性质：真实光路实测（Santec SLM-200 + 大恒 MER2-507-23GM CCD）
- 本报告目录：`data/debug/inv_vs_transfer_stage3_20261223/`
- 原始采集目录：`acq_20261223T084816Z/`（另保留首跑失败证据 `acq_20261223T083731Z/`）

## 摘要

在工程近似工作光瞳（硬边门控，r=229.7619 px @ (1146.8725, 712.5)）下，以同一曝光 0.095 ms
对 cross/star 两形状分别上板反演相位盘与迁移优化器终盘（每盘 3 帧全幅采集），复算冻结三指标。
结果：两形状均判**反演盘未胜**（三指标联合同向不成立），且两盘与零相位参考的差异均在
10⁻³量级以下（Δ EE_ROI ≈ 7×10⁻⁶~1×10⁻⁵）；与 2026-12-11 未门控历史批次
（transfer 目标 Pearson≈0.63）相比，本批次门控后两盘的窗口内光场与零相位几乎无差别，
提示硬边门控本身可能消除了两盘的有效整形调制，或门控范围与实际照光区域不匹配。
**冻结判定保持 `PUPIL_RADIUS_HARD_FAIL` 不变；冻结前置（光瞳门）未裁决，工作光瞳为工程近似，
本实验结论仅在工程近似光瞳口径下成立，不构成对任何冻结判定的翻案。**

## 实验条件

| 项 | 值 |
|---|---|
| 冻结判定 | `PUPIL_RADIUS_HARD_FAIL`（未改、未重跑、未翻案） |
| 工作光瞳（工程近似） | 中心 (1146.8725, 712.5) px，硬边半径 229.7619 px（x 轴两遍一致二次拟合；y 轴沿用既有估计） |
| 光瞳门占比 | 0.071985（占整块 1200×1920 面板） |
| 相位盘 | `cross/star` × `inverted/final`，1200×1920 rad，两侧施加同一硬边门（盘外归零） |
| 曝光 | 0.095 ms（搜索 4 档收敛，平场全帧峰 2543，饱和 0） |
| 帧数 | 每变体 3 帧，共 18 帧 + 1 帧平场，全幅 2592×1944 uint16 |
| 设备 | SLM 序列号 22030108（波长 1064 nm，2π 灰度 993）；CCD 序列号 FJB24112232（12 bit） |
| git head | 63575d248755fbb734573b9ba90705a75fafe362 |

## 执行与核验证据

| 命令 | 退出码 | 结果 |
|---|---|---|
| `python data\debug\inv_vs_transfer_stage3_20261223\collect_compare_20261223.py --wait-until-idle 3600 --post-acquire-delay-s 210` | 0 | `ACQ_OK`，36 事件，`errors=[]`，`stopped_on_minus_10002=false`，SLM 归零、相机/SLM 关闭、锁释放 |
| `python data\debug\inv_vs_transfer_stage3_20261223\analyze_compare_20261223.py --acq ...\acq_20261223T084816Z` | 0 | `ANALYSIS_OK`，18 帧逐一哈希复验通过 |
| `python data\debug\inv_vs_transfer_stage3_20261223\plot_compare_20261223.py` | 0 | 5 张图生成 |
| `git diff --exit-code HEAD -- <三个冻结脚本>` | 0 | 冻结脚本零改动 |

- 采集时段：2026-12-23 08:48:16Z–08:54:03Z（UTC），持锁冷却 210 s，全程 SLM 一次 open，开关间隔满足 ≥200 s 纪律。
- 原始帧全部为完整 2592×1944 uint16 独立 npy，未裁剪、未重量化；19 帧饱和像素均为 0，逐帧峰 2336–2590（zero）与 1043–1114（整形盘）。
- 相位盘文件哈希（上板前复验，与 manifest 一致）：
  - cross transfer：`f71877104bd55a3c8d1b2ef068cc2d2239f7b4d02fa71de9ce6d78a3eb522aa0`
  - cross inversion：`fae5dc2e79472ea1178c3b6f7b29dc4b5e3151d8b096d1d3805f681fbbda8c9b`
  - star transfer：`9ccb92dba992ecd57e4491d20bf1ffc5e4a3ec88a3dbaa99de20894863843a5c`
  - star inversion：`04ff4dfceaf2a8f5b71e8e4ee9dd16279ba64cf9343d1f4b04a2fa79e272acb9`
- 冻结分母：全帧总能量 76532272.0；平场核心均值 cross 15.09857 / star 15.10451；逐盘门控后哈希与逐帧 `phase_gated_sha256` 见 `compare_record.json`。

## 结果（未扣减口径 = 唯一判定，逐帧中位数）

| 形状 | 变体 | EE_ROI | 核心区 CV | 目标 Pearson |
|---|---|---|---|---|
| cross | zero | 0.001770 | 0.051565 | -0.008332 |
| cross | transfer | 0.001796 | 0.080663 | -0.010661 |
| cross | inversion | 0.001803 | 0.081782 | -0.009684 |
| star | zero | 0.005540 | 0.051755 | -0.015505 |
| star | transfer | 0.005555 | 0.053849 | -0.024677 |
| star | inversion | 0.005565 | 0.054683 | -0.024688 |

反演相对迁移终盘的差值（Δ = inversion − transfer；CV 为 transfer − inversion，越小越好方向）：

| 形状 | ΔEE_ROI | ΔCV（tr−iv） | ΔPearson | 联合判定 |
|---|---|---|---|---|
| cross | +7.32×10⁻⁶ | -1.12×10⁻³ | +9.76×10⁻⁴ | 反演未胜（CV 反向） |
| star | +1.04×10⁻⁵ | -8.34×10⁻⁴ | -1.10×10⁻⁵ | 反演未胜（CV、Pearson 反向） |

## 诊断口径（仅并列，不参与判定，不构成翻案）

| 形状 | 变体 | EE_ROI（扣台基） | CV（扣台基） | Pearson（扣台基） | 零级占比 |
|---|---|---|---|---|---|
| cross | transfer | 0.003995 | 0.072237 | -0.011038 | 0.0010 |
| cross | inversion | 0.005159 | 0.085067 | -0.009251 | 0.0010 |
| star | transfer | 0.009073 | 0.053003 | -0.024677 | 0.0010 |
| star | inversion | 0.009909 | 0.054683 | -0.024881 | 0.0010 |

## 讨论与结论

1. **判定**：cross/star 两形状下，反演盘与迁移终盘在冻结三指标上无实质差异
   （全部 Δ 在 10⁻⁵~10⁻³量级），三指标联合同向不成立，反演盘未胜。
   与 2026-12-11 未门控历史批次方向一致（该批次同样判反演未胜）。
2. **门控效应**：历史批次未门控上板时 transfer 目标 Pearson 达 0.632（cross），
   本批次门控后 transfer/inversion 的目标 Pearson 均降至 ≈-0.01~-0.02，
   与零相位参考同级，且窗口内 EE_ROI 仅 10⁻³量级。这说明本批次的硬边门
   （r=229.7619 px 工程近似光瞳）在物理上抹掉了两盘的整形调制效果——
   门控区域与实际照光/调制区域的偏差、或门控本身与设计假设不符的可能性最大。
   该现象与既有"光瞳内门控与光斑尺寸可行性未验证"结论一致。
3. **结论边界**：本实验不改变冻结判定 `PUPIL_RADIUS_HARD_FAIL`；
   工作光瞳为工程近似，上述"门控抹除调制"的解释属离线推断，需后续在
   光瞳门禁裁决通过后复测验证。
4. **过程偏差记录**：首跑（`acq_20261223T083731Z`）因脚本内哈希口径混用
   （数组字节哈希 vs manifest 文件哈希）在 cross/transfer 复验处停止，设备正常释放；
   修正为文件哈希后重跑成功。失败目录保留为证据。

## 复现

```powershell
$env:PYTHONPATH='src;libs;.'
# 采集（需设备锁，排队参数同本报告）
.venv\Scripts\python.exe -X utf8 data\debug\inv_vs_transfer_stage3_20261223\collect_compare_20261223.py --wait-until-idle 3600 --post-acquire-delay-s 210
# 离线复算
.venv\Scripts\python.exe -X utf8 data\debug\inv_vs_transfer_stage3_20261223\analyze_compare_20261223.py --acq data\debug\inv_vs_transfer_stage3_20261223\acq_20261223T084816Z
# 图表
.venv\Scripts\python.exe -X utf8 data\debug\inv_vs_transfer_stage3_20261223\plot_compare_20261223.py
```

- 采集脚本 SHA-256：`be7591b89fb5e378e57b7bcbe4331360da8a2f1ffcffb53ca112884fdbd56412`
- 完整事件时间线、逐帧哈希与逐帧指标：`acq_20261223T084816Z/compare_record.json`、`acq_20261223T084816Z/analysis.json`
- 图表：`fig_cross_windows.png`、`fig_cross_metrics.png`、`fig_star_windows.png`、`fig_star_metrics.png`、`fig_vs_history.png`
