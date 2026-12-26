---
类型: 过程日志
领域: adaptive-optics
日期: 2026-12-26
状态: 已完成
---

# SLM 面型闭环整平（大口径复测）

## 背景

在 2026-12-24 最佳轮（Zernike 半径 300 px、WFS 瞳径 ×1.15，闭环 RMS 0.8508→0.2559λ）基础上放大口径重测：SLM 侧把 Zernike 半径放大到面板允许的 500 px，WFS 侧把 pupil scale 提到 1.3、缺光掩码阈值降到 0.1。设备为 Santec SLM 与 Thorlabs WFS（1064 nm），激光保持原位。

## 设备甄别与第一轮失败根因

- 本机同时连接两台 Santec SLM。只读身份探针确认 `slm_number=2` 为新器件（2π=951，`LCOS-SLM`），`slm_number=1` 为旧器件（2π=993，`LCOS-SLM-001`）。12-24 旧/新器件调制 A/B 探针记录旧器件 modulate 未通过（峰峰值 6.95%）。
- 第一轮放大口径（16:22–16:34，`--radii 300,400,450,500 --slm-max-radius 500 --amps 2,5,10,20 --pupil-scale 1.3 --mask-threshold 0.1 --coverage-tol 3`，未指定 `--slm-number`，默认 1）打开了旧器件。阶段 1 平场参考创建成功（RMS 0.0354λ），但 shift_scan 全为噪声级（0.001–0.015λ，收敛 shift=(-180,20)）；224 点扫描响应随幅度 ∝1/amp 并饱和在约 0.017λ，线性度 0/56 通过，矩阵有效列 0/14、条件数 NaN，闭环三组增益均在 iter0 因“反解系数全为 0”停止，before/after RMS 均约 0.93λ。证据：`data/debug/zernike_correction_20261226/report_20261226_162237.json` 与 `raw_scan_20261226_162237.json`。
- 第一轮正常关闭（16:34:01 WFS 关闭、16:34:01 SLM #1 关闭）。副作用：WFS 用户参考重写为 0.0354λ 平场（旧参考已备份到该轮 debug 目录 `refs/`），WFS pupil 配置保存 2.670/3.122 mm，SLM #1 shift 配置保存 (-180, 20)。

## 第二轮（成功）：`--slm-number 2` + 大口径

第二轮于 16:56:25–17:06:27 运行（持设备锁 `bench`，单进程）。命令参数：

```bash
uv run python -m ao_shaping.tools.wfs.zernike_correction --stage all --slm-number 2 \
  --slm-wavelength 1064 --radii 300,400,450,500 --slm-max-radius 500 --amps 2,5,10 \
  --coverage-tol 3 --mask-threshold 0.1 --edge-clip 1 --pupil-scale 1.3 \
  --n-max 4 --n-avg 3 --n-iter 3 --gain-grid 0.5,0.8,1.0 --flat-rms-tol 0.12 \
  --save-phase --export-correction \
  -o data/debug/zernike_correction_20261226_r2 \
  --export-dir data/debug/zernike_correction_20261226_r2/corrections
```

设备：SLM #2 新器件（2π=951，1064 nm，温度 42.1/57.4°C）；WFS 曝光 3.99 ms，MLA150M-5C 23×23。

| 项目 | 2026-12-24 最佳轮 | 2026-12-26 本轮 |
|---|---|---|
| SLM | 新器件（2π=951，`slm_number=1`） | 新器件（2π=951，`slm_number=2`） |
| SLM Zernike 半径 | 300 px | 500 px（半径扫描 `pass_count`: 300→14、400→14、450→13、500→12；按覆盖度容差取最大 500） |
| WFS pupil 写回 | 2.467/2.431 mm（×1.15） | 2.744/3.007 mm（×1.3；优化值 2.110/2.313） |
| WFS 有效子孔径 | 未单列（12-24 R240 轮为 57/529） | 97/529（18.3%，阈值 0.1，`edge_clip=1`） |
| 位移标定 | (35, 95) | (95, -75)（x 扫描最小 0.47λ@95，y 扫描最小 0.025λ@-75） |
| 平场参考 RMS/PV | 0.0911/0.8161λ（容差 0.1） | 0.0625/0.6949λ（容差 0.12，`flat_ok=true`） |
| 响应矩阵 | 14/14 列，cond 10.9 | 12/14 列，cond 118.1（模式 [11] (4,-4) 在 R450/500、[15] 在 R500 因 `cos_min` < 0.9 被拒，列置零） |
| 响应量级（µm，模式 2，A=5） | — | R300 1.72、R400 1.25、R450 1.14、R500 1.01；R500 通过 12/14（`cv` ≤0.07、`cos_min` ≥0.97） |
| 闭环最佳 | `gain=0.8`、`leak=1.0`、iter 4 | `gain=0.8`、`leak=1.0`、iter 3 |
| RMS | 0.8508 → 0.2559λ（-69.9%） | 0.9426 → 0.1590λ（-83.1%） |
| PV | 4.0117 → 2.4205λ | 4.3864 → 1.0029λ |
| Zernike 残差范数 | 0.9527 → 0.0705λ | 1.1151 → 0.0593λ |
| 模型自检比 | 0.926 | 0.535（iter3 预测 0.0506λ vs 实测 0.0947λ） |

同轮其他增益：`gain=0.5` → 0.2851λ（-69.5%），`gain=1.0` → 0.1847λ（-80.4%）；该轮 iter1/iter2/iter3 RMS 依次为 0.4513/0.1984/0.1718λ，报告复测 after RMS 0.1590λ。

## 第三轮复测（n_max=5、n_iter=5，未超越）

第三轮于 17:14:36–17:26:53 运行（`--slm-number 2`，其余口径同上，仅改为 `--n-max 5 --n-avg 3 --n-iter 5`，输出 `data/debug/zernike_correction_20261226_r3`，持 `bench` 锁单进程）。

- 设备：SLM #2 新器件（2π=951，1064 nm）；WFS 曝光 3.99 ms。两轮间 WFS 状态发生漂移：pupil 优化值 d=(2.012,2.257) mm，×1.3 写回 2.616/2.934 mm；缺光掩码有效子孔径 85/529（16.1%）。
- 位移标定 shift=(90, -70)（x 扫描最小 0.894λ@90，y 最小 0.0264λ@-70）；平场参考 RMS 0.0530λ / PV 0.5425λ / z_norm 0.0205λ（容差 0.12λ，`flat_ok=true`）。
- 响应矩阵：n_max=5 展开 20 项，新增 6 个高阶模式（dll_index 16–21，(5,±n) 等）在 R300/400/450/500 全部因 `cos_min` 不达标被拒，列置零；有效列 13/20（前 14 项口径同第二轮，500 半径 13/14），`cond_eff=155.02`。
- 半径扫描 `pass_count`：300→14、400→14、450→13、500→13，按 `--coverage-tol 3` 取 `matrix_radius=500`。
- 闭环：`gain=0.5` → 0.2587λ（-72.6%，iter5）、`gain=0.8` → **0.1635λ（-82.5%，iter3）**、`gain=1.0` → 0.2066λ（-78.1%，iter3）。最佳轮 before/after：RMS 0.9322→0.1635λ，PV 4.2578→1.1059λ，z_norm 1.0153→0.0686λ，model_ratio 0.526；g0.8 逐迭代 RMS 0.9322/0.4244/0.1951/0.1632/0.2257/0.1902λ（iter4/iter5 回弹）。
- 结论：增加高阶模式与迭代次数未带来增益（0.1635λ 略高于第二轮 0.1590λ），新增高阶模式在 R500 下不可用；两轮均高于 0.12λ 容差，**均未达标**，不翻案。

## 判据与口径说明

- 冻结判据不变：整平判据 = WFS 内部参考 RMS < `flat_rms_tol`（本轮 0.12λ，未调参）。第二轮复测 0.1590λ、第三轮 0.1635λ 均高于容差，**未达标**；口径放大后的改善不得改写冻结判据。
- 新旧口径并列仅作实测记录：本轮 SLM 半径、WFS pupil 与掩码阈值均不同，闭环残差同时受位移标定漂移与 WFS 重复性影响，不能把单轮最低值当成可精确横向比较的定值。
- 副作用与配置：第二轮后 WFS 用户参考重写为平场 0.0625λ（旧参考备份 `data/debug/zernike_correction_20261226_r2/debug_20261226_165625/refs/`），WFS pupil 配置保存 2.744/3.007 mm，SLM #2 shift 配置保存 (95, -75)；第三轮后 WFS 用户参考重写为平场 0.0530λ（旧参考备份 `data/debug/zernike_correction_20261226_r3/debug_20261226_171436/refs/`），WFS pupil 配置保存 2.616/2.934 mm，SLM #2 shift 配置保存 (90, -70)。
- 关闭状态：第二轮 17:06:27 WFS 配置保存后关闭，17:06:27.599 SLM #2 配置保存后关闭；第三轮 17:26:53.361 WFS 关闭，17:26:53.581 SLM #2 关闭，设备锁随后释放。两轮均因已导出矫正相位，流程按设计让 SLM 停留在本轮最佳矫正相位（未归零）。

## 产物

- 第二轮报告：`data/debug/zernike_correction_20261226_r2/report_20261226_165625.json`
- 第二轮原始扫描：`data/debug/zernike_correction_20261226_r2/raw_scan_20261226_165625.json`（336 点：14 模式 × 4 半径 × 3 幅度 × ±）
- 第二轮 debug 目录：`data/debug/zernike_correction_20261226_r2/debug_20261226_165625/`（`matrix.json`、`closed_loop/g0.8_l1/iter1..3`、`scan_points.json`、`manifest.json` 等 58 个文件）
- 第二轮矫正相位 CSV（弧度）与元数据 sidecar：`data/debug/zernike_correction_20261226_r2/corrections/slm_corr_22030090_1064nm_shift95_-75_R500_20261226_170626.csv/.json`
- 第三轮报告：`data/debug/zernike_correction_20261226_r3/report_20261226_171436.json`
- 第三轮原始扫描：`data/debug/zernike_correction_20261226_r3/raw_scan_20261226_171436.json`（480 点：20 模式 × 4 半径 × 3 幅度 × ±）
- 第三轮 debug 目录：`data/debug/zernike_correction_20261226_r3/debug_20261226_171436/`（`matrix.json`、`closed_loop/g0.8_l1/iter1..5`、`manifest.json` 等 89 个文件）
- 第三轮矫正相位 CSV（弧度）与元数据 sidecar：`data/debug/zernike_correction_20261226_r3/corrections/slm_corr_22030090_1064nm_shift90_-70_R500_20261226_172652.csv/.json`
- 控制台日志：`data/debug/zernike_correction_20261226_r2_console.log`（第二轮）、`data/debug/zernike_correction_20261226_r3_console.log`（第三轮）、`data/debug/zernike_correction_20261226_console.log`（第一轮）
- 身份探针：`data/debug/zernike_correction_20261226_probe/slm2_identity_probe.json`
