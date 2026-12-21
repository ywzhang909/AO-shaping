# issue #238 串扰核探针：理想前向离线对照（2026-11-28）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/crosstalk_analysis_20261128.py`](../../../scripts/slm/crosstalk_analysis_20261128.py)
> **复现命令**: `python scripts/slm/crosstalk_analysis_20261128.py`
> **数据/关联脚本**: [`scripts/slm/capture_issue247_238_probes_20261128.py`](../../../scripts/slm/capture_issue247_238_probes_20261128.py)
> **数据/关联脚本**: [`scripts/slm/capture_missing_data_unified_20261127.py`](../../../scripts/slm/capture_missing_data_unified_20261127.py)
> **运行环境**: 离线（AO_CPU_THREADS=4；只读 stage X 冻结帧，无硬件窗口）
> **说明**: issue #238 §6.3 串扰核离线对照：flat 理想前向残差 7.27 counts RMS（平均噪声 0.95 counts 的 7.7 倍），single_pi/block3_pi 理想远场变化峰值0.122/1.097 counts ⇒ not_assessable；不给耦合数值、不据此要求引入串扰核。
<!-- provenance:end -->

## 1. 裁定

**not_assessable** —— 「耦合 ≤1% 峰值 → 3×3/5×5 串扰核可省」在现有输入下**不可评估**，既不判通过也不判需要核。

- 理想模型来源：`src/ao_shaping/drivers/sim/slm_pib_sim.py`（`SimPibSystem._compute_far_field_raw`），参数取自 `report/shape_trials/sim_vs_hw/artifacts/sim_twin_params_20261023.json`：`beam_w0=120`、`far_field_padding=(4,4)`；面板相差、零级分量、离焦、噪声全关。
- flat 定标只放开全局强度标度与 0 级位置：标度 `3.114e-07`、位移 `(-0.25, 1.25)` px；残差 `7.27 counts RMS`，是两帧平均噪声 `0.95` 的 `7.7×`（>3× 判为模型失配）。
- 理想凸起本身的远场变化峰值：single_pi `0.122`、block3_pi `1.097` counts，与平均噪声 `0.95` counts 同量级或更低；实测与理想差分的空间相关性仅 -0.023 / +0.036，α 拟合不具耦合含义。

## 2. 门控复核（重算，全部与 meta 一致：True）

- 饱和帧 0；`has_signal=false` 帧 0；灰度 SHA 三探针全部复现一致（True）。
- 暗场中位 `15` counts、逐像元 std `0.9864`、峰值 `36` counts；所有帧已按中位 `15` 扣除。
- 探针帧峰值 2861–2909 counts，远低于 4095 满量程；曝光 0.087 ms。

## 3. 可观测量（均按模型角标度 `[1.5743, 0.9840]` 相机 px / 模型 px）

| 可观测量 | flat | single_pi | block3_pi |
|---|---:|---:|---:|
| 实测 PSF σ 行 / 列 (px, >1% 峰值) | 10.114 / 8.337 | 10.102 / 8.329 | 10.092 / 8.324 |
| 理想 PSF σ 行 / 列 (px) | 6.966 / 6.940 | 6.966 / 6.940 | 6.965 / 6.939 |
| 展宽差（实测 − flat，行 / 列 px） | — | -0.0121 / -0.0084 | -0.0226 / -0.0134 |

| 能量比 | 实测 | 理想 |
|---|---:|---:|
| single_pi / flat | 1.000833 | 0.999913 |
| block3_pi / flat | 0.998086 | 0.999215 |
| block3_pi / single_pi | 0.997255 | 0.999302 |

| 差分 | 实测 L1 (counts) | 理想 L1 (counts) | 理想峰值 (counts) | 相关 | α ± σ（形式拟合） |
|---|---:|---:|---:|---:|---:|
| single_pi − flat | 487920 | 72 | 0.122 | -0.023 | -11.4 ± 0.5 |
| block3_pi − flat | 490922 | 699 | 1.097 | +0.036 | 2.1 ± 0.1 |

灵敏度场景（**不是**耦合测量值）：中心凸起 4 邻域各加 0.01× 凸起灰度，同一理想前向给出 `coupled − ideal` 峰值 `0.0001` counts，远低于噪声 `0.95` counts。

## 4. 缺口清单（为什么不能给耦合数字）

1. flat 帧理想前向残差 7.27 counts RMS，是两帧平均噪声 0.95 counts 的 7.7×；仅放开全局标度与 0 级位置无法解释平场 PSF：实测 σ=(10.11, 8.34) px，理想 σ=(6.97, 6.94) px。
2. 实测与理想差分的空间相关性仅 single_pi=-0.023, block3_pi=+0.036；α 拟合不具耦合含义，不能换算成相邻像元耦合百分比。
3. 9 个探针中心中只有 (600,960) 落在 beam_w0=120 px 的高斯照明内；其余 8 个距中心 >=300 px，幅度 exp(-r²/(2w0²)) <= 3.7e-6，不足以标定 3×3/5×5 串扰核的空间范围。
4. 本窗口缺少与本曝光同批的面板相差 / 零级分量 / 离焦标定（sim_twin_params_20261023.json 属于另一会话）；不得把该参数当本窗口实测值。
5. 每探针仅 2 帧；重复帧差分 L1 与探针差分同量级，统计样本不足以分离漂移。

## 5. 范围声明与下一步

- 本报告**不是算法收益**：没有增益、没有效率提升，只是把已采帧与仓库既有理想前向做离线对照。
- **不改判冻结判据**：#238 的「有效、收益未证明、仍不可定标」状态沿用 `../../../docs/dev/issue_validity_verdict_20261127.md`；本报告不给串扰核放行或否决。
- 溯源登记：`scripts/_common/provenance.py::REPORTS` 已登记本报告，主生成脚本为 `scripts/slm/crosstalk_analysis_20261128.py`；溯源块与 `report/README.md` 由 `sync_report_provenance.py` 统一生成。
- 若要恢复可评估性，需补：同窗口面板相差 / 零级 / 离焦标定；每探针 ≥8 帧以压低差分噪声；在照明束内布置带已知邻居距离的多组单像元探针（现有 8/9 探针在束外）。

复跑：

```powershell
$env:AO_CPU_THREADS='4'
& .venv\Scripts\python.exe scripts/slm/crosstalk_analysis_20261128.py
```
