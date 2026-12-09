# C2 vs run8 同口径离线差异归因（2026-12-08）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/nuisance_c2_vs_run8_attribution_20261208.py`](../../../scripts/slm/nuisance_c2_vs_run8_attribution_20261208.py)
> **复现命令**: `python scripts/slm/nuisance_c2_vs_run8_attribution_20261208.py`
> **数据/关联脚本**: [`scripts/slm/nuisance_c2_vs_run8_paired_20261208.py`](../../../scripts/slm/nuisance_c2_vs_run8_paired_20261208.py)
> **数据/关联脚本**: [`scripts/slm/nuisance_c1_stable_adjudication_20261208.py`](../../../scripts/slm/nuisance_c1_stable_adjudication_20261208.py)
> **数据/关联脚本**: [`scripts/slm/direction_amplitude_abba_analysis_20261201.py`](../../../scripts/slm/direction_amplitude_abba_analysis_20261201.py)
> **运行环境**: 离线，不占 SLM / CCD / 激光；数据源 C2 采集、run8 采集与 C1 平坦参考
> **说明**: C2 vs run8 同口径（64@[582,520]、模板降采样 2×/mean）离线差异归因。C2 冻结门禁判负保持：漂移 0.3483 设计 px、饱和 0、两块一致、diff_snr 7.3-23.5 通过，三方向 cosine 全部 FAIL（E1 .815/.793/.758、E2 .667/.692/.679、E3 .116/.060/.267），E1/E2/E3 gradient_usable=false，C3/C4 未启动。可排除相位编码（86/86 一致）、尺度、曝光处理路径；背景仅在 ABBA 代数条件下部分抵消，真实非零/时间变化背景未排除；观测到能量分布/峰值变化但光路变化原因未定。验证 COMPILE_EXIT=0、RUFF_EXIT=0、ATTR_EXIT=0。报告页面: http://127.0.0.1:3425/a/neaov33a5uea76jjab4dxwp5ye/
<!-- provenance:end -->

**结论先行**：C2 冻结门禁判负保持，本文件不改变 `raw_frozen` 结论、不放宽门槛、不重启硬件。差异归因只能排除若干候选并标出未知项，不能把 C2 改判为通过。

## 1. 交付产物与绝对路径

| 产物 | 绝对路径 | SHA256 |
|---|---|---|
| C2 冻结判据（唯一验收依据 raw_frozen） | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\c2_frozen_analysis.json` | `43c24a02d2ad3da65e0a9251f9e77e0e1fad255e8810d51d684f681099388871` |
| run8 同口径重算（分析字段与冻结参考一致） | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\run8_frozen_analysis_same_scale.json` | `0a5541090d4ecfae898ed4cbe68b817cac34b47b87d6018c9582921b90ad33b0` |
| run8 binned_mean 冻结参考（合法口径） | `D:\Projects\TIFO\AO-shaping\report\shape_trials\run8_e1e2e3_20261207\binned_mean\amplitude_abba_analysis.json` | `6b1efdbd16d35ee347a093d9ea9842e2e84181a9eb01879e03229a9b0adea2e7` |
| C2 vs run8 配对表 | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\c2_vs_run8_paired.json` | `dafe3700d42fdc3120efb566e332282eb1f564ad75a0dab61e3e815098b68db5` |
| C1 两行 stable=false 判读 | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\c1_stable_adjudication.json` | `b4a03cd51ddc7929a09ea0540d32043741eec68cd908f71e5786e22cd57426ee` |
| C2 全零暗场机械对照 | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\c2_frozen_analysis_darkzero.json` | `5000fa7851ab56494bfdb46164e327e3b8ef79b13860984ecc6b158659111203` |
| run8 全零暗场机械对照 | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\run8_frozen_analysis_same_scale_darkzero.json` | `4cafcf7b71d83776fa1fa288804311795ba492c216d29c890cf084791136756b` |
| C2 错误尺度敏感性 | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\c2_analysis_scalemismatch.json` | `977be01bc317d2911a3b6bfce9e75108f1b7a5dce4ce3519f2809cab728f8efc` |
| run8 错误尺度敏感性 | `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\run8_analysis_scalemismatch.json` | `8ca5691cc5c46f5de72f0db2588fa1758b89be537c2d0c64b840ef3543ec0ccf` |
| C1 采集清单 | `D:\Projects\TIFO\AO-shaping\data\capture\nuisance_c1_flat_20261208T070500Z\manifest.json` | `93916ef1682248afe60e897c28484a337a0d8e433d8ef0943506927974f4ab6d` |
| C2 采集清单 | `D:\Projects\TIFO\AO-shaping\data\capture\nuisance_c2_direction_20261208T081809Z\manifest.json` | `a51546ee60f1144416fd95fb0bb3a1a08114b4401cb41f3113d907352c2abb14` |
| run8 采集清单 | `D:\Projects\TIFO\AO-shaping\data\capture\run8_e1e2e3_20261207T130948Z\manifest.json` | `0b9bc74e7e6e220a62bf82e834be93afea1d1472ca9bf249b4ea4deda10a0037` |
| C1 释放记录 | `D:\Projects\TIFO\AO-shaping\data\capture\nuisance_c1_flat_20261208T070500Z\device_lock.json` | `f97c566a35fd6e3216e4d4e41f448350db9eea37d3954de9271b8796717241c0` |
| C2 释放记录 | `D:\Projects\TIFO\AO-shaping\data\capture\nuisance_c2_direction_20261208T081809Z\device_lock.json` | `859035d62f800b7ab3f62828e0fec9b2a012caf9aad63744f1aa922226f55aac` |
| 预注册冻结规格 | `D:\Projects\TIFO\AO-shaping\docs\dev\nuisance_prereg_20261208.md` | `0872acd863c83a2b2422bb33c5f452a3a4e47c312a2dbffc90189e2684613fa1` |
| 脚本：冻结判据分析器（只读 import/调用，未改） | `D:\Projects\TIFO\AO-shaping\scripts\slm\direction_amplitude_abba_analysis_20261201.py` | `5800d2c63c1c7d7de409159871340d44c1c8905401a37b2eb7799692b2013faf` |
| 脚本：冻结采集脚本（C2 经编排脚本 patched make_probes） | `D:\Projects\TIFO\AO-shaping\scripts\slm\direction_amplitude_abba_capture_20261201.py` | `e56f1ae4011fd4ef1beca6e2c1717a8fe52c5b7634a95ad74569f7724fcff792` |
| 脚本：本轮编排脚本 | `D:\Projects\TIFO\AO-shaping\scripts\slm\nuisance_recapture_c1_c4_20261208.py` | `9549f92f507bb6e02660de0a10e98f5fb8b4310c4ef08097f82c57a88e9be722` |
| 脚本：C1 判读脚本 | `D:\Projects\TIFO\AO-shaping\scripts\slm\nuisance_c1_stable_adjudication_20261208.py` | `1e6bc0d84016d3b5fc048a0cd89f55859961fc00bbdf997bde87713af5d2ab9b` |
| 脚本：配对脚本 | `D:\Projects\TIFO\AO-shaping\scripts\slm\nuisance_c2_vs_run8_paired_20261208.py` | `e0d45a20ed320d93adf30d493edb79a767ecb285d467dd68ee2f1bd11f4557d6` |
| 脚本：本归因脚本 | `D:\Projects\TIFO\AO-shaping\scripts\slm\nuisance_c2_vs_run8_attribution_20261208.py` | `227714e87317776e056318c7cee5453abc4b6019915fc85037b4c770b959385d` |

- 正式报告（本文件）：`D:\Projects\TIFO\AO-shaping\report\shape_trials\nuisance_recapture_20261208\c2_vs_run8_diff_attribution.md`；机器 JSON：`D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\c2_vs_run8_diff_attribution.json`。报告自身哈希由 §8 的外部 `Get-FileHash` 命令核验，不在正文自写。
- 溯源状态：正式报告已落在 `report/`；`scripts/_common/provenance.py` 登记、报告内溯源块与 `report/README.md` 索引由 lead 统一处理，本脚本不代改。

## 2. 预注册原文（§6/§7，逐行）

| 行 | 角色 | 原文 |
|---|---|---|
| 86 | §6 标题 | ## 6. 仍需设备放行的采集规格（未执行） |
| 92 | C1 规格 | | C1 | 平坦参考（无相位 + 平坦相位两态） | 标定基准方向响应与背景 | 与 run8/run7 同窗口、同曝光、同 SLM 物理 2π 灰度（994/993 按 manifest 真值） | |
| 93 | C2 规格 | | C2 | 单方向已知注入（E1/E2/E3 各自固定幅值） | 用**正确模板**核验方向响应，避免缺陷模板既拟合又验证 | 幅值沿用 0.03/0.06/0.09 三档；每档 ABBA 四探针、至少 2 块 | |
| 94 | C3 规格 | | C3 | 低阶像差锚定（Z5–Z11 逐个注入） | 让 Z5–Z11 在非平坦参考下可辨识 | 注入幅度以相位 RMS 分级，先小后大；每级重复 2 块 | |
| 95 | C4 规格 | | C4 | 漂移参考序列 | 支撑 G3 留一参考门槛（`rms/range ≤ 0.3`） | 固定相位、长序列，覆盖一次完整 ABBA 周期 | |
| 97 | §6 采集约束（先跑 raw_frozen） | **采集约束**：C1–C4 的窗口/曝光/灰度须与既有 run8/run7 可比；不得在采集中途改判据；采集后一律先跑冻结判据（`raw_frozen`），补偿只作诊断。 |
| 99 | §7 标题 | ## 7. 禁止项 |
| 101 | §7 禁止事后放宽/补偿替代 | 1. 不得事后放宽任一阈值，或用补偿值替代冻结判据做历史改判。 |
| 102 | §7 禁止混用余弦 | 2. 不得把本原型的余弦与冻结余弦混用比大小。 |
| 103 | §7 禁止未过 G3 宣称覆盖率 | 3. 不得在未通过 G3 的情况下宣称补偿后 CI 的覆盖率。 |
| 104 | §7 生产接入须登记 | 4. 任何将补偿读法接入生产判读的改动，须先在 `scripts/_common/provenance.py` 登记，并由 lead 统一提交。 |

## 3. C2 冻结判据：逐档/逐块更正读数

门限：`cos≥0.8`、`β∈[0.75,1.25]`、`diff_snr≥6`、两块一致（`cos≥0.8` 且 RMS 比∈[0.7,1.4]）。

| 方向 | 幅值 rad | cos 中值 | 逐块 cos | β 中值 | 逐块 β | SNR 中值 | 两块 cos | RMS 比 | 该档通过 |
|---|---|---|---|---|---|---|---|---|---|
| E1 | 0.030 | 0.8149 | 0.7987, 0.8311 | 1.4172 | 1.3846, 1.4498 | 17.15 | 0.9934 | 1.0063 | 否 |
| E1 | 0.060 | 0.7931 | 0.8109, 0.7754 | 1.5359 | 1.5584, 1.5133 | 10.29 | 0.9926 | 1.0155 | 否 |
| E1 | 0.090 | 0.7575 | 0.7566, 0.7584 | 1.1313 | 1.1098, 1.1528 | 8.16 | 0.9906 | 1.0362 | 否 |
| E2 | 0.030 | 0.6675 | 0.6529, 0.6821 | 0.8019 | 0.8018, 0.8021 | 13.84 | 0.9924 | 0.9576 | 否 |
| E2 | 0.060 | 0.6915 | 0.6970, 0.6860 | 0.9754 | 1.0356, 0.9152 | 12.62 | 0.9950 | 0.8979 | 否 |
| E2 | 0.090 | 0.6788 | 0.7030, 0.6546 | 0.6993 | 0.8049, 0.5937 | 15.64 | 0.9927 | 0.7921 | 否 |
| E3 | 0.030 | 0.1164 | 0.1106, 0.1222 | 0.1003 | 0.1008, 0.0997 | 9.63 | 0.9740 | 0.8953 | 否 |
| E3 | 0.060 | 0.0599 | 0.0746, 0.0452 | 0.0689 | 0.0900, 0.0478 | 9.77 | 0.9609 | 0.8748 | 否 |
| E3 | 0.090 | 0.2666 | 0.2377, 0.2955 | 0.2553 | 0.2368, 0.2739 | 11.77 | 0.9926 | 0.9304 | 否 |

**摘要更正**：
- E1 0.03 rad 的 block1 余弦 0.8311 ≥0.8，不能笼统称「所有 cos<0.8」；该档 block2 0.7987 <0.8，且 β 1.3846/1.4498 均在 [0.75,1.25] 外，故该档最终仍失败。
- E1 三档余弦中值 0.8149/0.7931/0.7575，逐块 0.7566–0.8311；方向级失败由「逐块余弦门槛 + β 1.38–1.56 越界」共同决定，不是单一句「全低于 0.8」。
- E3 统一表述：三档余弦中值 0.1164/0.0599/0.2666，逐块 0.0452–0.2955；不再使用「0.12–0.27」这类混合口径。
- 漂移 0.3483 px 是冻结设计口径（= 采集原生 0.1741 px × 2），不是 972×1296 半幅帧的原生像元数。

**漂移单位**：`worst_shift_px`=0.3483 design px（= 采集原生 0.1741 px × 2）；门限 1.00 design px，`drift_ok=True`。冻结门限以设计 px 判定：design px = 采集帧原生 px × template_downsample(2)。C2/run8 采集帧为 972×1296（run7 1944×2592 的半幅），故 1 design px = 0.5 原生 px；两批用同一换算，可互比，但与 run7 全分辨率原生 px 不可直接互换。

**run8 冻结参考口径核对**：
- 合法参考：`D:\Projects\TIFO\AO-shaping\report\shape_trials\run8_e1e2e3_20261207\binned_mean\amplitude_abba_analysis.json`，SHA256 `6b1efdbd16d35ee347a093d9ea9842e2e84181a9eb01879e03229a9b0adea2e7`；同口径重算：`D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\run8_frozen_analysis_same_scale.json`，SHA256 `0a5541090d4ecfae898ed4cbe68b817cac34b47b87d6018c9582921b90ad33b0`。
- 逐字段对比：忽略 `/generated_at_utc, /run` 后差异字段=无；`all_analysis_fields_equal=True`，文件字节完全相同=False。被忽略的只是生成时间与绝对/相对 `run` 路径表示，不是判读字段。
- 口径：`origin_xy=[582, 520]`、`crop=64`、`template_downsample=2/mean`。历史 `report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.json` 与 `binned_mean/` 同内容；`scale_mismatch_baseline/` 是已判无效的 128@[550,487] 备份。
- 指定路径核对：`D:\Projects\TIFO\AO-shaping\data\capture\run8_e1e2e3_20261207T130948Z\amplitude_abba_analysis.json` 存在=False。data/capture/run8_e1e2e3_20261207T130948Z/amplitude_abba_analysis.json 不存在；不得把缺失/历史路径当冻结参考。合法参考是 report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.json。

## 4. 释放事实

- **C1**：`data/capture/nuisance_c1_flat_20261208T070500Z/device_lock.json`，lock held=True，acquired=2026-12-08T07:05:09.969746+00:00，released=True，released_utc=2026-12-08T07:11:33.123884+00:00，slm_released=False，residual count=1，processes=[{'image': 'python.exe', 'pid': 22716}]。
- **C2**：`data/capture/nuisance_c2_direction_20261208T081809Z/device_lock.json`，lock held=True，acquired=2026-12-08T08:18:12.551632+00:00，released=True，released_utc=2026-12-08T08:30:41.364884+00:00，slm_released=True，residual count=0，processes=[]。
- **C1 判定**：当时失败（slm_released=false，residual pid=22716），事后复查干净；22716 非本进程，当时成因未定；不得解释为自身 teardown 瞬态，也不得仅凭事后消失推断无缺陷。
- **C2 判定**：独立核验通过：slm_released=true、residual_processes.count=0。

## 5. C1 两条 `stable=false` 判读

- 标记行：c1_flatphase_b01_p2, c1_nophase_b02_p0。
- `n_stable` 语义：settle gate 参数的回显，恒等于配置值 n_stable=3；源码 src/ao_shaping/tools/kernels/bench_kernels.py:469-479 把 ``n_stable=n_stable`` 原样写进 SettleReport，与本次实际凑齐了几次互相同意的读数无关。
- `settled=False`：src/ao_shaping/tools/kernels/bench_kernels.py:456-466 的判据是连续 3 次读数在 (peak, centroid_x, centroid_y, fwhm) 四项上互相同意（peak/fwhm 相对 tol、centroid 绝对 tol=0.02）；settled=False 表示max_wait_s=15.0 s 预算内从未凑齐这 3 次。
- **主诊断**：主诊断保留 C1 全部 10 行原始记录及两条 settle 超时标记，不删行、不改标记。
- **剔除角色**：剔除两条标记行只用于敏感性分析，不能覆盖 settle 失败，也不能把两条探针改判为稳定通过。
- **预注册依据**：docs/dev/nuisance_prereg_20261208.md §6 行 92-97 只要求窗口/曝光/灰度可比、采集后先跑 raw_frozen，未规定可因 G3 通过而排除 stable=false 行；§7 行 101 禁止事后放宽阈值或以补偿值做历史改判。
- **G3 敏感性**：纳入 0.1616 / 剔除 0.1346 均 ≤0.3 只证明 G3 该项对两行不敏感，不是放行依据；本次不批准作为放行参考。
- 数值：纳入 0.1616 / 剔除 0.1346（门槛 ≤0.3）。
- **本轮不批准作为放行参考。**

## 6. 受控重算矩阵

### 6.1 窗口/模板尺度

- 正确口径：64@[582,520] + template_downsample=2 + mean

| 方向 | 幅值 | C2 cos | run8 cos | Δ(run8−C2) | C2 β | run8 β |
|---|---|---|---|---|---|---|
| E1 | 0.030 | 0.8149 | 0.9577 | +0.1429 | 1.4172 | 2.0182 |
| E1 | 0.060 | 0.7931 | 0.9347 | +0.1416 | 1.5359 | 1.2633 |
| E1 | 0.090 | 0.7575 | 0.9419 | +0.1844 | 1.1313 | 1.4102 |
| E2 | 0.030 | 0.6675 | 0.7349 | +0.0674 | 0.8019 | 0.7911 |
| E2 | 0.060 | 0.6915 | 0.6154 | -0.0761 | 0.9754 | 0.8170 |
| E2 | 0.090 | 0.6788 | 0.7180 | +0.0392 | 0.6993 | 0.6806 |
| E3 | 0.030 | 0.1164 | 0.2805 | +0.1641 | 0.1003 | 0.2232 |
| E3 | 0.060 | 0.0599 | 0.3682 | +0.3083 | 0.0689 | 0.3985 |
| E3 | 0.090 | 0.2666 | 0.4752 | +0.2086 | 0.2553 | 0.3688 |

- 错误尺度敏感性：128@[551,489] + template_downsample=1（两批相同）
- 判定：错误尺度同时压低两批余弦（C2 E1 0.5499–0.5843、run8 0.5852–0.6450），正确尺度下 C2/run8 余弦差为 0.0392–0.3083，错误尺度下为 0.0204–0.1373：错误尺度压缩了两批差距，不能解释 C2 相对 run8 的更大落差。

### 6.2 曝光

- C2 曝光直方图：{'0.080': 86}
- run8 曝光直方图：{'0.080': 1, '0.193': 8, '0.087': 77}
- 判读器归一：load_probe: box = raw / exposure_ms；mean/var 均以 counts/ms 计
- 判定：仅验证处理路径：判读器逐探针除以 exposure_ms，run8 的 0.193 ms 探针只改变噪声/量化口径；run8 曝光更高但 SNR 反而更低（配对表 C2 8.16–17.15、run8 4.37–10.39）。相机响应非线性/曝光-增益关系未独立验证，不作外推。

### 6.3 背景（C1 使用/不使用）

- 全零暗场对照：C2 逐位不变=True，run8 逐位不变=True；暗场只让 `net_energy.available` 变 true。
- 判读器暗场作用域：load_probe 只在 window_sum_rate/full_sum_rate 里减暗场；mean/var_of_mean/cosine/beta/snr 全部来自未减暗场的 box。
- ABBA 权重核对：实际位次符号 `{'0': 1, '1': -1, '2': -1, '3': 1}`，差分 `diff = (P0 + P3 - P1 - P2) / 2`；`Σsign=0`、`Σstep·sign=0`、`Σstep²·sign=4`。常值背景抵消=True、步次线性背景抵消=True、二次背景抵消=False。
- 抵消成立条件：仅当背景可写成 b(x)·(α+β·step)（各探针共享同一空间图案、幅度随步次常值或线性变化）时，ABBA 差分代数抵消；空间图案随步次改变、二次及以上时间项或与探针相关的背景不抵消，未被本轮排除。
- 代码来源：scripts/slm/direction_amplitude_abba_analysis_20261201.py: SIGN_PATTERN=(1,-1,-1,1)，diff=plus.mean-minus.mean；`box=raw/exposure_ms` 后才取 `mean`，暗场只进能量标量。
- C1 性质：C1 是平坦照明参考（零相位/平坦相位），不是遮挡暗场；把 C1 当背景扣除会扣掉真实光束能量。
- C1→C2 时间间隔：4248 s；C1 与 C2 的 monotonic 时间窗不重叠，间隔约 4248 s；把 C1 当 C2 的慢变参考属于外推，违反 docs/dev/nuisance_prereg_20261208.md §3 第 1 条「禁止外推」。
- 判定：边界收窄：本次未使用 C1 作暗场，减零路径一致（余弦/β 逐位不变）；ABBA 差分仅对块内常值/步次线性且空间形状一致的背景代数抵消（Σsign=0、Σstep·sign=0），二次及以上或探针相关背景不抵消。C1 是有光平场参考、与 C2 时间不重叠，不能当暗场或参考链；真实非零/时间变化背景未排除。

### 6.4 相位编码 / two_pi / 受照光瞳

- 86/86 label 相同=True；`panel_gray` 不匹配 0 个；`model_phase` 不匹配 0 个；每探针帧数不匹配 0 个。
- 判定：86/86 探针 panel_gray 与 model_phase 逐位相同 → 相位编码不是差异来源。
- 受照光瞳：既有采集没有光瞳面成像，无法离线验证 R=262px 门控在该批的实际作用，记为**未知**。

### 6.5 光路状态

| 参考（零相位 `reference_start`） | 曝光 ms | 窗口峰值 counts/ms | 整帧总 counts | 半高面积 px | 面积等效 FWHM px |
|---|---|---|---|---|---|
| c1_reference_start | 0.080 | 37081.2 | 18400948 | 45 | 7.57 |
| c2_reference_start | 0.080 | 40412.5 | 18471010 | 46 | 7.65 |
| run8_reference_start | 0.080 | 21237.5 | 18365288 | 50 | 7.98 |

- 窗口峰值比 C2/run8=1.9029；整帧总计数比=1.0058（接近但非严格相等，两批参考曝光均为 0.08 ms）；C1/run8 窗口峰值比=1.7460。
- 漂移：C2 0.3483 design px（原生 0.1741），run8 1.9502 design px（原生 0.9751）。
- 判定：观测到能量空间分布/峰值变化：同曝光零相位参考的窗口峰值 C2 约为 run8 的 1.90 倍，整帧总计数比值约 1.006（接近但非严格相等）；C1/run8 峰值比 ≈1.75，run8 漂移 1.95 design px 而 C2 0.35。原因未定，光路/焦斑状态变化是候选之一，该观测不足以单独定性光路变化，也无法定量归因到余弦差异。

## 7. 归因结论

**已排除（仅限本轮验证的处理路径与机械对照；不外推到未测条件）**：
- 尺度错配：可由同参数两批重算排除（错误尺度同时压低两批，不专属 C2）。
- 曝光处理路径：判读器已按 exposure_ms 归一；run8 曝光更高但 SNR 更低，方向相反。相机非线性未独立验证，不列入已排除。
- 相位编码/two_pi/设计/窗口/每探针帧数：86/86 逐位相同。
- 减零路径：本次未使用 C1 作暗场；全零暗场使余弦/β 逐位不变。真实非零/时间变化背景未排除（ABBA 仅抵消块内常值与线性漂移）。

**观察到但不能定量归因**：
- 能量空间分布/峰值变化：C2 窗口峰值约为 run8 的 1.90 倍、整帧总计数比约 1.006、run8 漂移 1.95 design px；原因未定，光路/焦斑状态变化仅为候选。

**未知**：
- 真实背景是否非零/随时间变化，以及二次及以上背景分量对 ABBA 差分的影响。
- SLM 受照光瞳内的实际相位-场映射（既有数据无光瞳面成像，无法验证 R=262px 门控在该批的实际作用）。
- 22716 当时是否持有 SLM #1 打开句柄（当时原因未定，事后无法证明）。
- C2 判负中「光路状态」与「设备/编码-场耦合」各自的份额。

## 8. 复现命令与退出码

- C2 冻结判据（同口径：64@[582,520] + 模板降采样 2 mean）（exit=0）

```powershell
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py --run data\capture\nuisance_c2_direction_20261208T081809Z --design report\shape_trials\direction_abba_20261201\direction_design.json --origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean --out data\analysis\nuisance_recapture_c1_c4_20261208\c2_frozen_analysis.json
```

  关键输出：drift worst_shift_px=0.3483 PASS；三方向逐块 cos 0.7566–0.9950、β 1.1098–1.5584；E1/E2/E3 gradient_usable=false。

- run8 同口径重算（与合法冻结参考逐字段一致）（exit=0）

```powershell
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py --run data\capture\run8_e1e2e3_20261207T130948Z --design report\shape_trials\direction_abba_20261201\direction_design.json --origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean --out data\analysis\nuisance_recapture_c1_c4_20261208\run8_frozen_analysis_same_scale.json
```

  关键输出：与 report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.json 对比：除 generated_at_utc 与 run 路径外全部分析字段一致（差异字段=[]，byte_identical=False）；参考 SHA256=6b1efdbd16d35ee347a093d9ea9842e2e84181a9eb01879e03229a9b0adea2e7；E1 cos 0.9577/0.9347/0.9419；drift worst_shift_px=1.9502 FAIL。

- 全零暗场机械对照（两批各一次）（exit=0）

```powershell
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py --run data\capture\nuisance_c2_direction_20261208T081809Z --design report\shape_trials\direction_abba_20261201\direction_design.json --origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean --dark data\analysis\nuisance_recapture_c1_c4_20261208\dark_zero_972x1296.npy --out data\analysis\nuisance_recapture_c1_c4_20261208\c2_frozen_analysis_darkzero.json
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py --run data\capture\run8_e1e2e3_20261207T130948Z --design report\shape_trials\direction_abba_20261201\direction_design.json --origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean --dark data\analysis\nuisance_recapture_c1_c4_20261208\dark_zero_972x1296.npy --out data\analysis\nuisance_recapture_c1_c4_20261208\run8_frozen_analysis_same_scale_darkzero.json
```

  关键输出：dark-zero bit-identical: C2=True, run8=True（cos/beta 逐位不变）；仅 net_energy.available 变 true。

- 错误尺度敏感性（两批同参数：128@[551,489]、无降采样）（exit=0）

```powershell
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py --run data\capture\nuisance_c2_direction_20261208T081809Z --design report\shape_trials\direction_abba_20261201\direction_design.json --origin 551 489 --crop 128 --out data\analysis\nuisance_recapture_c1_c4_20261208\c2_analysis_scalemismatch.json
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py --run data\capture\run8_e1e2e3_20261207T130948Z --design report\shape_trials\direction_abba_20261201\direction_design.json --origin 551 489 --crop 128 --out data\analysis\nuisance_recapture_c1_c4_20261208\run8_analysis_scalemismatch.json
```

  关键输出：drift C2=0.1798 PASS、run8=1.0748 FAIL；C2 E1 cos 0.5499–0.5843、run8 E1 cos 0.5852–0.6450；两批同向退化。

- C1 两条 stable=false 判读（exit=0）

```powershell
.venv\Scripts\python.exe scripts\slm\nuisance_c1_stable_adjudication_20261208.py
```

  关键输出：C1 探针 10 行、标记 stable=false 2 行；G3 LOO rms/range 纳入 0.1616 / 剔除 0.1346；release verdict=当时原因未定。

- 配对表与归因（exit=0）

```powershell
.venv\Scripts\python.exe scripts\slm\nuisance_c2_vs_run8_paired_20261208.py
.venv\Scripts\python.exe scripts\slm\nuisance_c2_vs_run8_attribution_20261208.py
```

  关键输出：dark-zero bit-identical True True；phase encoding identical True；run8 frozen recheck all_analysis_fields_equal=True、differing=[]；window peak ratio C2/run8=1.9029、frame sum ratio=1.0058；drift design px C2/run8=0.3483/1.9502。

- 语法与 lint 定向验证（exit=0）

```powershell
.venv\Scripts\python.exe -m py_compile scripts\slm\nuisance_c2_vs_run8_attribution_20261208.py
.venv\Scripts\python.exe -m ruff check scripts\slm\nuisance_c1_stable_adjudication_20261208.py scripts\slm\nuisance_c2_vs_run8_attribution_20261208.py
```

  关键输出：COMPILE_EXIT=0；All checks passed!；RUFF_EXIT=0。

- 交付物哈希核验（报告自身不自写哈希）（exit=0）

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'report\shape_trials\nuisance_recapture_20261208\c2_vs_run8_diff_attribution.md','data\analysis\nuisance_recapture_c1_c4_20261208\c2_vs_run8_diff_attribution.json','report\shape_trials\run8_e1e2e3_20261207\binned_mean\amplitude_abba_analysis.json' | Select-Object Path,Hash | Format-List
```

  关键输出：命令仅回显 SHA256；具体值以本轮执行输出为准。

## 9. 边界声明

- 本轮未开 SLM/CCD/激光，未改 `scripts/_common/provenance.py`，未 commit，未改历史采集文件与冻结判据。
- 正式报告位于 `D:\Projects\TIFO\AO-shaping\report\shape_trials\nuisance_recapture_20261208\c2_vs_run8_diff_attribution.md`，机器 JSON 位于 `D:\Projects\TIFO\AO-shaping\data\analysis\nuisance_recapture_c1_c4_20261208\c2_vs_run8_diff_attribution.json`；报告已按 `report/` 规范落位且未占用其他车道文件，`scripts/_common/provenance.py::REPORTS` 登记与报告内溯源块由 lead 统一完成，本脚本不代改。
- `raw_frozen` 仍是唯一验收依据；补偿/归因读法一律 `diagnostic_only`。
- 需 lead 登记：报告 `report/shape_trials/nuisance_recapture_20261208/c2_vs_run8_diff_attribution.md`；主生成脚本 `scripts/slm/nuisance_c2_vs_run8_attribution_20261208.py`；输入脚本 `scripts/slm/nuisance_c2_vs_run8_paired_20261208.py`、`scripts/slm/nuisance_c1_stable_adjudication_20261208.py`、`scripts/slm/direction_amplitude_abba_analysis_20261201.py`。
