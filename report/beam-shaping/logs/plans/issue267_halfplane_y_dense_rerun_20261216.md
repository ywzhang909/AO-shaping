# #267 补记：y 轴半平面下降沿加密重跑（冻结配置，门限不变）

GitHub issue: [#267](https://github.com/ywzhang909/AO-shaping/issues/267)（半平面遮挡×blaze 测旋转后受照光瞳边缘）
冻结日期: 2026-12-16
上位计划: [`issue267_halfplane_pupil_edge_20261214.md`](issue267_halfplane_pupil_edge_20261214.md)（原文与门限一律不改）
诊断依据: [`report/shape_trials/target_phase_existing_analysis_20261215/README.md`](../../../../report/shape_trials/target_phase_existing_analysis_20261215/README.md) §7 第 1、2 条

> 本补记**只加密 y 轴扫描网格**，不放宽任何门限、不改判序、不改 C5b、不改两遍
> 一致性容差、不改中心先验与曝光上限。既有 `data/capture/halfplane_boundary_20261215_y/`
> 的 `PUPIL_RADIUS_HARD_FAIL` 结论原样保留，本次重跑写入全新目录，不覆盖、不翻案。

## 1. 为什么加密（离线诊断结论）

既有 y 轴采集（104 帧，步进 15 px）失败项为 `y.C5b_fit_stability`：

| 量 | pass1 | pass2 | 冻结门限 |
|---|---:|---:|---|
| R (px) | 226.8885 | 222.4213 | 两遍差 ≤4.0 px（实测 4.467237，不过） |
| d* (px) | 996.2087 | 995.3005 | 两遍差 ≤4.0 px（实测 0.908230，通过） |
| 二次项/线性半径相对差 | 11.33% | 3.99% | ≤10%（pass1 不过） |

成因：15 px 步进下高电平平台仅 2–3 点，平台→半高过渡区点数不足，二次项与线性
拟合对采样敏感。故按 §7.1 加密下降沿（含平台到半高过渡区）采样后重测，先验证
拟合模型敏感性是否消失，再判定两遍一致性。

## 2. 冻结网格（本次唯一变更项）

| 项 | 既有冻结值 | 本次冻结值 |
|---|---|---|
| `SWEEP_Y` | `(420.0, 1190.0, 15.0)` | `(420.0, 1190.0, 3.0)` |
| 每遍边缘点数 | 52 | 257 |
| 轴 | 仅 y | 仅 y（不变） |
| 每轴遍数 | 2 | 2（不变） |
| 曝光 | 0.02 ms | 0.02 ms（不变，上限 0.1 ms 不变） |

网格仍均匀、覆盖原区间 `[420, 1190]`，只把步进从 15 px 加密到 3 px
（沿用原脚本 `np.arange(lo, hi + 1e-9, step)` 语义，末点 1188；原网格末点 1185）；过渡区
（约 y∈[824.5, 1050]，按既有 R≈225 px 估计）点数由约 15 点增至约 75 点，
高电平平台（y≲700）点数由约 19 点增至约 94 点。

## 3. 不变的冻结项（逐项确认）

- 两遍半径差 ≤4.0 px、两遍 d* 差 ≤4.0 px；`two_pass_ok` 与判序原样。
- C1 饱和、C2 分离、C3 信号量程、C4 单调下降、C5 拟合收敛、C5b 拟合稳定性
  （二次项 vs 线性半径相对差 ≤10%）全部原样，不放宽、不跳过。
- 中心先验 `PUPIL_CENTRE_PANEL=(1320.0, 824.5)`、`PERIOD=32`、
  `EXPECTED_SHIFT_CAM=231.25`、`FIRST_ORDER_HALF=64`、`EXPOSURE_CAP_MS=0.1` 不变。
- 禁 blaze 盘冒充；相位仍为半平面倾斜斜坡（边界处相位连续、梯度有折点）。
- 设备纪律：`wait_until_idle`、`bench.lock`、`--post-acquire-delay-s 210`、
  `-10002` 即停、释放后 `device_release.json` 三项 true，全部不变。

## 4. 采集前记录项（§7.2）

采集前在输出目录记录：冻结网格与各区点数估计、曲率项记录位、两遍半径差记录位；
采集后由包装脚本把两遍 R / d* / C5b 判定与拟合中心写入
`dense_rerun_provenance.json`，与 `halfplane_manifest.json` 一并留存。

## 5. 冻结命令（采前冻结，逐字执行）

```powershell
.venv\Scripts\python.exe scripts/slm/hwverify_halfplane_y_dense_20261216.py --out data/capture/halfplane_boundary_20261216_y_dense1 --exposure-ms 0.02 --wait-until-idle 900 --post-acquire-delay-s 210 --precheck-manifest data/capture/modulation_precheck_postrotation_20261215/manifest.json
```

- 输出目录 `data/capture/halfplane_boundary_20261216_y_dense1/` 必须为新目录；
  包装脚本拒绝写入已存在且非空的目录。
- 前置门不变：`modulation_precheck_postrotation_20261215/manifest.json` 必须 PASS。
- 出口判定：`PUPIL_RADIUS_CONVERGED` → EXIT 0，方允许进入刀口复测 r2；
  其他任何 verdict / 饱和 / 设备异常 → 立即停止并回报数值与释放证据。

## 6. 失败处理（不放宽）

- 加密后仍 `C5b` 不过或两遍 R 差 >4.0 px：记为新的 hard_fail，**不再自动加密、
  不自动重采**，回到离线诊断，另行提交补记。
- 出现饱和、曝光超上限、`-10002` 或任何设备异常：立即停采集、释放设备并回报。
