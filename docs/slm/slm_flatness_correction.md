---
类型: 操作手册
领域: adaptive-optics
状态: 现行
适用范围: Thorlabs WFS20-5C（内部参考）+ Santec SLM #1（1064 nm，面板 1920×1200）在 2f 光路上的 SLM 面型闭环整平与相位复原
最后验证日期: 2026-12-24
验证依据: report/adaptive-optics/slm_flatness_20261224/README.md（实测，结论未达标）；report/adaptive-optics/logs/daily/20261224_slm_flatness_loop.md
替代文档: 无
---

# SLM 面型闭环整平与一键复原

> **一句话**：用 WFS 当波前尺，按 Zernike 模式法把 SLM + 光路的静态面型压平，把最佳相位导出成可复原的 CSV + sidecar，之后随时一键回灌。
> **不是**远场整形判据，也**不是**衍射极限验收：本文所有 RMS/PV 都是 WFS 内部参考口径。

## 1. 能做什么、不能做什么

| 能做 | 不能做 |
|---|---|
| 测当前 SLM + 光路的静态面型（Zernike 系数、RMS/PV） | 测量远场光斑能量、Strehl 或 EE；本链路无相机能量判据 |
| 用模式法闭环把可矫正模式压下去，逐轮留证 | 矫正 WFS 自身参考面误差；piston 行被剔除，平移不进解 |
| 导出最佳相位（弧度 CSV + sidecar），一键复原并复测 | 保证不同日期、不同对准状态下残差可复现；位移/半径每次都要重标 |
| 做增益/泄漏择优（`--gain-grid`） | 用本文残差直接宣称"达到 1/4λ"；判据是 WFS 噪声容差，见 §4 |

## 2. 入口与前置

```powershell
# 主入口：三阶段（纯平参考 → 响应矩阵 → 闭环）
python -m ao_shaping.tools.wfs.zernike_correction --stage all --slm-wavelength 1064

# 闭环轮数与增益择优（一次 all 里跑完矩阵 + 多组 gain）
python -m ao_shaping.tools.wfs.zernike_correction --stage all --n-iter 4 --gain-grid 0.5,0.8,1.0

# 从导出物复原（跳过标定与闭环）
python -m ao_shaping.tools.wfs.zernike_correction --restore-from data/slm_corrections/<sidecar>.json --restore-ref data/debug/.../refs/<ref>.ref
```

- `--stage closed` 单独跑**不会**复用上一轮矩阵（矩阵只活在当前进程内），会打印「无矩阵, 跳过闭环矫正」后结束；要复用就得把矩阵与闭环放在同一条 `--stage all` 里。

- ⚠️ `ao-shaping closed-loop` 是**另一条**命令（回放已存矩阵，见 [`wfs/closed_loop.md`](../wfs/closed_loop.md)），不跑本闭环，别混用。
- 设备：SLM 用 `Santec(video_mode=0)`，WFS 用 `ThorlabWFS(use_custom_ref=False)`；开设备前拿 `DeviceLock.default("bench")`，背对背间隔 > 200 s，结束按「SLM 归零 → 关 SLM → 关 WFS → 释放锁」收尾（[`dev/hardware_discipline.md`](../dev/hardware_discipline.md)）。
- WFS 曝光默认 4.0 ms，硬上限 7.0 ms（超限直接 `BadParameter`）；曝光越大噪声越低，但受安全上限约束。
- 阶段 1 会**重写 WFS 用户参考**（SLM 纯 0 相位 → `create_default_user_ref`），并把旧参考备份到本轮 `debug_*/refs/`；这一步改变参考面，务必确认当前没有别人在用 WFS。

## 3. 参数契约（默认值即 2026-12-24 实测配置）

| 参数 | 默认 | 含义与取舍 |
|---|---|---|
| `--stage` | `all` | `all`=参考+矩阵+闭环；`auto`=自动标定+参考（不跑矩阵）；`matrix`/`closed` 分段 |
| `--n-max` | 4 | SLM 可矫正模式最大阶数；4 阶 → 14 个非 piston 模式（m = 2..15），矩阵行数与模式数相同；10 阶 → 65 行（debug manifest 里的 0..65） |
| `--n-avg` | 3 | WFS 多帧平均；掩码判定至少取 3 |
| `--amps` | `2,5,10` | 推拉幅度（rad），各测 ±；`--quick` 只取第一档 |
| `--radius-factor` | `1.5,2.0` | 扫描半径 = 光束半径 × 系数；**避开 1.0×**（R≈光束半径时大振幅击穿拟合） |
| `--coverage-tol` | 1 | 覆盖度容差内取最小半径；实测 R=300 的条件数比 R=400 好约 5× |
| `--pupil-scale` | 1.15 | WFS 光瞳直径写回放大系数（SDK 直径限 0.1–10.0 mm） |
| `--mask-threshold` / `--edge-clip` | 0.3 / 1 | 缺光子孔径掩码：强度阈值比例 + 边缘裁行列；`0` 关闭掩码 |
| `--slm-max-radius` | 600 | 矩阵半径自动探测上限（px） |
| `--n-iter` | 3 | 闭环迭代轮数；最佳轮在 iter2–iter4 之间出现 |
| `--gain` / `--leak` | 0.8 / 1.0 | 积分式 `c ← leak·c − gain·pinv(M)·w`；收敛需 `leak=1` 且 `0<gain<2` |
| `--gain-grid` | `0.5,0.8,1.0` | 逐组跑闭环并按 `after_rms` 择优；`--leak-grid` 留空则只用单个 leak |
| `--flat-rms-tol` | 0.12 | 纯平参考 RMS 容差（λ）；须高于 4 ms 曝光的 WFS 噪声底 |
| `--export-correction` | 开 | 导出可复原 CSV + sidecar 到 `--export-dir`（默认 `data/slm_corrections`） |
| `-o/--output-dir` | `data/zernike_correction` | 报告 / 原始扫描 / debug 目录根 |

## 4. 流程与判据

1. **设备与光瞳**：打开设备 → 读 SLM 波长与 2π 灰度 → `optimize_pupil()` 后按 `pupil_scale` 写回 → 建立缺光子孔径掩码（有效子孔径比例打印出来）。
2. **阶段 1（半径与位移 + 纯平参考）**：扫描半径诊断取光束半径 → 标定 SLM 位移 `shift=(sx,sy)` 并 `save_config()` → 纯 0 相位建用户参考 → 测纯平波前，`RMS < flat_rms_tol` 记为 OK。
3. **阶段 2（响应矩阵）**：每个模式 ± 推拉、逐点剔除异常（`--outlier-factor`）→ 统一矩阵半径（**矩阵与矫正相位必须同半径**，否则 Zernike 归一化不匹配）→ 落 `matrix.h5/json` 与逐点诊断。
4. **阶段 3（闭环）**：恢复 WFS 内部参考 → 测基线 w₀（piston 置零）→ 迭代 `c ← leak·c − gain·pinv(M)·w`（c 以 λ 为单位，先按 ±3 裁剪再 ×2π 转弧度上屏）→ 逐轮测残余 RMS、记录模型自检比值 → 按 `after_rms` 择优 → 把最佳系数留在屏上并导出。

判据只有两条，且分开判定：

- **闭环有效**：同一轮内 before→after RMS 有实质下降，且逐轮模型自检比值落在 0.87–1.17（模型预测与实际增量一致）。
- **绝对整平**：残余 RMS < `0.12λ`。注意 0.12λ 是「高于 WFS 质心噪声底（4 ms 曝光下 0.058–0.102λ）」的容差，不是光学质量指标；不可拿它当 λ/4 验收。

## 5. 产物在哪

| 产物 | 位置 | 用途 |
|---|---|---|
| 本轮报告 | `<output-dir>/report_<ts>.json` | 设备快照、半径、位移、矩阵指标、闭环网格、导出路径 |
| 原始扫描 | `<output-dir>/raw_scan_<ts>.json` | 逐点推拉原始响应 |
| debug | `<output-dir>/debug_<ts>/` | `matrix.h5/json`、`scan_points.json`、`closed_loop/iterN/{w_lam,wavefront,coeffs_lam,metrics}.npy/json`、`manifest.json`、`refs/` 参考备份 |
| 可复原相位 | `<export-dir>/...csv` + sidecar `.json` | 弧度相位盘（1200×1920）+ shift/半径/系数/矩阵路径，`--restore-from` 的输入 |
| 复原校验 | `<output-dir>/restore_check_<ts>.json` | WFS 内部参考复测 RMS/PV，证明回灌链路可用 |

## 6. 复原（换日/重启后）

```powershell
python -m ao_shaping.tools.wfs.zernike_correction `
  --restore-from data/slm_corrections/slm_corr_<...>.json `
  --restore-ref  data/zernike_correction/debug_<ts>/refs/<...>.ref
```

- 顺序固定：读 sidecar → `slm.set_shift(sx,sy)` → `slm.display_phase(rad)` → `save_config()`；漏掉 shift 会让光斑整体错位。
- sidecar 里的 CSV 是**弧度**，必须走 `display_phase`；`load_gray_from_csv` / `csv_to_phase` 只接受灰度，拿它读会在单位上翻车。
- 带 `--restore-ref` 时同时加载 `.ref` 平场参考并复测，结果写 `restore_check_*.json`；不带则只回灌、不复测。

## 7. 2026-12-24 实测基线（引用时必须带口径）

| 轮次 | 条件 | 校正前 RMS/PV (λ) | 复测 RMS/PV (λ) | 改善 | 判定 |
|---|---|---|---|---|---|
| 最佳轮 | `shift=(35,95)`、R=300 px、gain 0.8、leak 1.0 | 0.8508 / 4.0117 | 0.2559 / 2.4205 | −69.9% | 闭环有效；绝对整平**未达标** |
| 验证轮 | `shift=(35,100)`、R=240 px、有效子孔径 57/529、条件数 4.58 | 0.9076 / 4.194 | 0.4112 / 2.517 | −54.7% | 功能验证，不替换最佳轮 |
| 增益对比 | gain 0.5 / 1.0 | — | 0.2874 / 0.3040 | −66.1% / −64.8% | 均劣于 0.8 |

- 同一面型的三个数不要混用：iter4 逐轮测 0.2811λ、回灌最佳相位后官方复测 0.2559λ、独立复原校验 0.3092λ；它们是不同测量时刻/流程。
- 逐轮 RMS 抖动与位移/半径自动标定漂移、WFS 重复性同量级，**不做跨轮 before/after 的精细横向比较**。
- 完整报告与图：[`report/adaptive-optics/slm_flatness_20261224/README.md`](../../report/adaptive-optics/slm_flatness_20261224/README.md)。

## 8. 已知限制与待核实

1. **绝对平整未达成**：最佳残差 0.2559λ 仍是 0.12λ 容差的 2 倍多；要往下压需换更大采样密度、更高阶模式或更好的 WFS 信噪比，不能靠调 `flat_rms_tol`。
2. 本链路只测 WFS 内部参考，不含远场能量；与[整形测量统一口径](../beam_shaping/unified_measurement_standard.md) 的阶段 A/B/C 不可互换。
3. 2π 灰度本轮设备快照记为 951，与[统一口径](../beam_shaping/unified_measurement_standard.md) §2 的 993 不一致，本轮未核实；加载相位以 SLM 自报 `get_wavelength_info()` 为准，跨轮引用前先复核。
4. 阶段 1 会覆盖 WFS 用户参考（旧参考备份在 `refs/`）；多人共用 WFS 时须先确认没有他人正在用同一参考。
5. 远场光斑（RayCi）未采集，故本文不能回答「整平后整形质量提升多少」。

## 9. 相关文档

- 波前反馈闭环的另一条路（回放矩阵）：[`wfs/closed_loop.md`](../wfs/closed_loop.md)
- 设备自检与故障定位：[`slm/slm_diagnose.md`](slm_diagnose.md)、[`slm/pre_run_characterization.md`](pre_run_characterization.md)
- 统一口径：[`beam_shaping/unified_measurement_standard.md`](../beam_shaping/unified_measurement_standard.md)
- 报告生成与可视化：`scripts/slm/generate_slm_flatness_report_20261224.py`（离线渲染，不占设备）
