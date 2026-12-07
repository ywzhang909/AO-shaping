# run8 E1/E2/E3 方向幅值 ABBA 的 binning 尺度合法重跑判读报告（2026-12-07）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/direction_amplitude_abba_analysis_20261201.py`](../../../scripts/slm/direction_amplitude_abba_analysis_20261201.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/direction_amplitude_abba_analysis_20261201.py --run data/capture/run8_e1e2e3_20261207T130948Z --design report/shape_trials/direction_abba_20261201/direction_design.json --origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean --out report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.json`
> **数据/关联脚本**: [`scripts/slm/run8_e1e2e3_capture_20261208.py`](../../../scripts/slm/run8_e1e2e3_capture_20261208.py)
> **运行环境**: 离线判读已落盘采集；不占 SLM / CCD / 激光
> **说明**: run8 完整重采的 binning 尺度合法重跑（用户裁定方案 i）：run8 帧 972×1296 为 run7 1944×2592 的精确 1/2，模板按整数因子 2 降采样 (4,128,128)→(4,64,64)，窗口取冻结设计 [1164,1040]/128 的精确半幅 crop=64@[582,520]；不插值、不改判据与阈值。结论 E1/E2/E3 仍全 gradient_usable=false，无方向由 fail 变 pass：E1 余弦恢复到 0.917–0.968，但 0.030/0.090 rad 的 β 95% CI 整体落在 [0.75,1.25] 外、0.060 rad 两块 diff_snr 3.94/4.81<6；E2/E3 余弦在正确尺度下仍 <0.8。参考漂移原生 0.975 px×2=设计等效 1.9502 px>1；18 块饱和全 0。
<!-- provenance:end -->

## 摘要

run8 首次判读发现整帧线性尺度为 run7 的 1/2，而判读脚本的模板固定为全分辨率尺度、窗口尺寸也被直接套用，导致余弦全线落在该工具失配造成的低值区，不能据此判断物理体制。按用户裁定，本次只做一件事：把设计模板按整数因子 2 降到与观测帧相同的尺度（模板栈 `(4,128,128) → (4,64,64)`，逐方向 `(128,128) → (64,64)`），窗口改用冻结设计窗口的精确半幅 `crop=64 @ [582,520]`，在原始半分辨率像素上判读；不插值、不改判据、不调阈值、不改模板内容、不改历史报告。

重跑结论：**E1 / E2 / E3 均仍为 `gradient_usable=false`，没有任何方向由 fail 变 pass**。平均降采样下，E1 的模板余弦已恢复到 0.917–0.968（两块余弦 0.919–0.988，两块 RMS 比 0.743–1.026，饱和 0），但 0.060 rad 两块的 `diff_snr` 分别为 3.94 / 4.81，低于冻结门限 6；0.030 与 0.090 rad 的 β 点估计 1.36–2.30，其 95% 置信区间整体落在 `[0.75,1.25]` 外。E2 的逐块余弦为 0.460–0.771、E3 为 0.224–0.588，普遍低于 0.8，触发模板失配；E3 在 0.060 rad 的两块 RMS 比为 2.158，超出 `[0.7,1.4]`。参考漂移换算为冻结设计像素后最坏 1.950 px（原生半分辨率 0.975 px ×2），仍超 1 px。抽点降采样给出的结论完全相同（E1 余弦 0.902–0.977、E2 0.458–0.799、E3 0.267–0.634，fail 集合不变），说明上述判负不是降采样方式造成的假象。

判负项无法通过放宽阈值消除：E1 的 0.060 rad 需要每探针 14 / 8 帧才能达到信噪比门限（现为 6 / 5 帧），E2 / E3 是模板一致性问题，参考漂移也已超门限。维持冻结判据的前提下，处置需上级决策（见第 9 节）。

## 1. binning 证据链与工具失配定位

| 环节 | 证据 | 判读 |
|---|---|---|
| 帧尺寸 | run8 采集帧 972×1296；run7 帧 1944×2592 | 两维均精确 1/2 |
| 光斑坐标 | run8 光斑 `[613.8, 551.0]`；run7 `[1228.3, 1102.2]` | 逐坐标除 2 一致，符合均匀降采样而非视场裁切 |
| 采集配置 | `config.json` 无 `binning` / `roi` / `skip_sampling` 字段；编排脚本 `scripts/slm/run8_e1e2e3_capture_20261208.py` → 冻结 `capture.capture` → `create_camera` 未传 `skip_sampling` | 半化来源未在可见代码路径中确认，本报告不臆断其实现位置，只按实测尺度适配判读 |
| 模板使用 | `direction_amplitude_abba_analysis_20261201.py::block_metric` 对模板只做 `pred.reshape(diff.shape)`，无任何 resize；设计 `predicted_diff` 固定 `(4,128,128)` 全分辨率尺度 | 模板与观测不同尺度时 reshape 只是报错；同尺寸时会把全分辨率模板当作半分辨率模板，余弦失真 |
| 窗口使用 | 原脚本 CLI 只有 `--origin` / `--crop`，没有 `--scale` / `--binning`；原报告窗口 `[550,487]` @ 128 | 首次判读把 128 模板套在半分辨率帧的 128 窗口上，覆盖 2× 物理区域，余弦 0.075–0.647 属工具失配 |
| 可行性验证 | 冻结脚本直接以 `crop=64 @ [582,520]` 重跑，报「`predicted_diff` 形状 (128,128) 与窗口 (64,64) 不符」，退出码 2 | 必须扩展脚本的尺度参数，否则无法合法重跑 |

## 2. 重跑方法与不变量

- 新增可选参数 `--template-downsample N`、`--downsample-mode mean|decimate`，缺省 `N=1` / `mean` 时行为与冻结版本逐字节一致；本次 `N=2` 仅影响预测模板的尺度，观测仍为原始半分辨率像素。
- `mean` 为 N×N 盒平均，对应“每个输出像素代表 N×N 像素均值”的 binning 口径；`decimate` 为 `[::N, ::N]` 抽点，丢失 3/4 像素，物理上不等价于 binning，仅作尺度敏感性对照。β 对模板归一化敏感，故两种结果全部如实列出，不择优。
- 窗口来自冻结设计 `crop_origin_xy=[1164,1040]` 与 `crop=128` 的精确半幅：`[582,520]` 与 `64`。这不是为过判据挑窗；原报告的 `[550,487]` 是另一套 spot-centered 原点，本报告不沿用也不混用。
- 冻结判据原样：`diff_snr≥6`、`cosine≥0.8`、`β∈[0.75,1.25]`、两块一致（余弦≥0.8 且 RMS 比∈[0.7,1.4]）、`saturated_fraction=0`、参考漂移≤1 px。阈值表在两次产物 JSON 中与冻结版本一致。
- 漂移单位：门限以冻结设计单位（全分辨率 px）为准；半分辨率原生 px 测得的值乘 2 换算为设计等效 px 后再过门。产物同时保留 `shift_px_native`（原生）与 `shift_px`（设计等效），并在 `unit_note` 中写明换算依据。

## 3. 冻结判据逐项结果（平均降采样，正式结果）

判据日期：`2026-12-07T15:49:33.197092+00:00`；机器可读文件 `binned_mean/amplitude_abba_analysis.json`。三方向全部 fail。

| 方向 | 幅值 (rad) | 逐块 cosine | 逐块 diff_snr | 逐块 β（CI 状态） | 两块余弦 / RMS 比 | 饱和 | 该档结论 |
|---|---|---|---|---|---|---|---|
| E1 | 0.030 | 0.948 / 0.968 | 7.94 / 12.84 | 2.296（outside）/ 1.741（outside） | 0.988 / 0.743 | 0 | fail：β 区间整体超上界 |
| E1 | 0.060 | 0.923 / 0.947 | **3.94 / 4.81** | 1.231 / 1.296（均 low_confidence） | 0.938 / 1.026 | 0 | fail：diff_snr<6，β 低置信 |
| E1 | 0.090 | 0.966 / 0.917 | 8.70 / 6.85 | 1.457（outside）/ 1.363（outside） | 0.919 / 0.986 | 0 | fail：β 区间整体超上界 |
| E2 | 0.030 | 0.724 / 0.746 | 7.40 / 8.12 | 0.761 / 0.821（均 template_mismatch） | 0.913 / 1.048 | 0 | fail：cosine<0.8，模板失配 |
| E2 | 0.060 | 0.771 / **0.460** | 5.74 / 8.08 | 1.054 / 0.580（均 template_mismatch） | **0.526** / 0.923 | 0 | fail：cosine<0.8、两块余弦<0.8 |
| E2 | 0.090 | 0.743 / 0.693 | 12.35 / 5.22 | 0.766 / 0.596（均 template_mismatch） | 0.983 / 0.835 | 0 | fail：cosine<0.8，模板失配 |
| E3 | 0.030 | 0.337 / **0.224** | 5.74 / 6.70 | 0.233 / 0.214（均 template_mismatch） | 0.917 / 1.380 | 0 | fail：cosine<0.8 |
| E3 | 0.060 | 0.470 / 0.267 | 4.37 / 8.99 | 0.358 / 0.439（均 template_mismatch） | 0.497 / **2.158** | 0 | fail：cosine<0.8、两块 RMS 比超上界 |
| E3 | 0.090 | 0.588 / 0.362 | 7.11 / 5.76 | 0.449 / 0.289（均 template_mismatch） | 0.916 / 1.044 | 0 | fail：cosine<0.8 |

逐项汇总：

- `diff_snr`：7 / 18 块低于 6（E1 0.060 两块 3.94 / 4.81；E2 0.060 块 1 5.74、E2 0.090 块 2 5.22；E3 0.030 块 1 5.74、E3 0.060 块 1 4.37、E3 0.090 块 2 5.76）。这些块同时被标为 `low_confidence`，没有用 β 点值直接判负。
- `cosine`：E1 全部 6 块 ≥0.8；E2 的 6 块均 <0.8；E3 的 6 块均 <0.8。E2 / E3 触发模板门，`beta_state=template_mismatch`，其 β 只作探针数据，不作尺度结论。
- `β`：E1 在 0.030 / 0.090 的 4 块 CI 整体落在 `[0.75,1.25]` 上界外（0.030 两块为 2.286–2.305 与 1.736–1.745）；0.060 两块因 SNR<6 记低置信，未用点值直接判负。E1 的 `beta_state` 随幅值变化而抬升，属于本次数据事实，不在本报告下“β 非线性成立”的结论（口径边界见脚本说明）。
- 两块一致：E1 三档全过；E2 在 0.060 档两块余弦 0.526 不过；E3 在 0.060 档两块余弦 0.497、RMS 比 2.158 均不过。
- 饱和：18 块全部 `saturated_fraction=0`；满量程按运行元数据 `bit_depth=12` 取 4095。
- 参考漂移：不过（见第 5 节）。
- 结论：E1 / E2 / E3 的 `gradient_usable` 全部为 `false`，失败原因条数分别为 12 / 19 / 21，未做任何放宽。

## 4. 两种降采样的敏感性

| 方向 | 平均降采样 cosine 范围 | 抽点降采样 cosine 范围 | 平均 β 范围 | 抽点 β 范围 | 判定是否变化 |
|---|---|---|---|---|---|
| E1 | 0.917–0.968 | 0.902–0.977 | 1.231–2.296 | 1.245–2.200 | 不变（fail） |
| E2 | 0.460–0.771 | 0.458–0.799 | 0.580–1.054 | 0.569–1.075 | 不变（fail） |
| E3 | 0.224–0.588 | 0.267–0.634 | 0.214–0.449 | 0.253–0.481 | 不变（fail） |

`diff_snr`、两块一致指标、饱和与参考漂移在两种模式下完全相同，因为降采样只作用于预测模板，不改变观测窗口。抽点模式在 E2 / E3 的余弦略高（最大差约 0.05），原因是抽点保留了模板的高频相位结构，而盒平均把 2×2 的相位细节抹平；这属于方法敏感性，不是物理判据的改善。两次模式均未出现任何块由 fail 变 pass，说明第 3 节的判负不是“选错降采样方式”造成的。

## 5. 参考漂移：原生值与冻结设计等效值

判定门限始终为冻结设计单位的 1 px；下表“设计等效”列为原生半分辨率值乘 2。两次降采样模式共用同一组参考窗口，数值相同。

| 参考标签 | 原生半分辨率 px | 设计等效 px（×2） | ≤1 设计 px |
|---|---|---|---|
| reference_end | 0.8115 | 1.6229 | 否 |
| reference_mid01 | 0.5789 | 1.1578 | 否 |
| reference_mid02 | 0.9751 | 1.9502 | 否 |
| reference_mid03 | 0.8764 | 1.7528 | 否 |
| reference_mid04 | 0.4979 | 0.9958 | 是 |
| 最坏值 | 0.9751 | **1.9502** | 否 |

作为历史对照，原尺度失配产物（`scale_mismatch_baseline/`，窗口 `[550,487]` @ 128）记 mid02 = 1.1123 px、mid03 = 1.0245 px；那是在 128 窗口内以原生半分辨率 px 测得的质心位移，窗口尺寸不同导致质心加权基线不同，不能与本次 64 窗口的原生值直接逐位比较，但两版都超过 1 px，方向一致。本次换算只用于单位对齐，没有放宽或加严门限。

## 6. 与 run7 的可比性说明

- run7 的 0.957–0.985 出自 `frame_judgement_20261203.json` 的 `two-block cos_point`；run7 的 0.491–0.905 出自 `direction_amplitude_abba_analysis` 的 18 块逐块 cosine。二者是两个不同指标，**不可混用**，也不可与本报告表 3 的逐块 cosine 直接相减比较。
- 另有 run7_e1 事后分析（`report/shape_trials/run7_e1_analysis_20261207/run7_e1_analysis_20261207.md`）记录 18 块 cosine ∈ [0.1373, 0.9430]、参考漂移 1.07 px，属不同数据集，仅作趋势旁证。
- 在各自指标口径内，本次 E1 的逐块 cosine 0.917–0.968 与两块余弦 0.919–0.988 恢复到了 run7 同量级；E2 / E3 的逐块余弦 0.224–0.799 仍落在 run7 的低值区间。本次没有把 run7 的两块指标当作 run8 的逐块指标来宣称“恢复”。

## 7. 采集门禁与 settle 统计

数据来自原始只读采集目录的 `run8_capture_stats.json`，本次未重算：

| 项 | 值 |
|---|---|
| 状态数 / 参考数 | 86 / 6（其中 ramp 8 个状态） |
| 总帧数 | 1096；主体探针逐块预算 3–37 帧，参考与 ramp 各 20 帧 |
| 曝光 | 锁定 0.08 ms；位深 12（满量程 4095） |
| 设备物理 2π 灰度 | 993 @1064 nm（来源 `manifest.json::slm_physical_two_pi_gray`），面板双读通过，设备已释放 |
| settle 配置 | `n_stable=3`、`stable_tol=0.02`、`max_wait_s=15`、`n_discard=3`、`min_wait_s=0.3` |
| settle 结果 | 86 行中 77 行 settled、9 行 timeout；settled 等待中位数 4.246 s、最大 15.564 s；timeout 等待最大 16.463 s；超时原因全部为 `timeout` |

## 8. 验证记录（命令、退出码、关键输出）

| 命令 | 退出码 | 关键输出 |
|---|---|---|
| `.venv\Scripts\python.exe -m py_compile scripts/slm/direction_amplitude_abba_analysis_20261201.py` | 0 | 无输出，语法通过 |
| `.venv\Scripts\python.exe scripts/slm/direction_amplitude_abba_analysis_20261201.py --self-test` | 0 | `self-test 全部通过`；6 条 PASS 含 β=1 / 参考漂移 / 产物写出 |
| `.venv\Scripts\python.exe -m ruff check scripts/slm/direction_amplitude_abba_analysis_20261201.py tests/ao_shaping/scripts/test_direction_amplitude_abba_20261201.py` | 0 | `All checks passed!` |
| `.venv\Scripts\python.exe -m pytest tests/ao_shaping/scripts/test_direction_amplitude_abba_20261201.py -q --tb=short` | 0 | `24 passed in 3.20s`（含本次新增 3 项：降采样函数、漂移单位换算、半分辨率与全分辨率一致性 + CLI 传参） |
| 默认路径等价性（从 `git show HEAD:` 载入冻结版本逐字段比对，剔除时间戳） | 0 | `default-path identical to HEAD: True` |
| 平均降采样 CLI（第 provenance 块命令） | 0 | 写出 `binned_mean/amplitude_abba_analysis.json/.md`；`E1/E2/E3: gradient_usable=False` |
| 抽点降采样 CLI（第 provenance 块命令） | 0 | 写出 `binned_decimate/amplitude_abba_analysis.json/.md`；`E1/E2/E3: gradient_usable=False` |

定向测试执行时 conftest 后台线程打印了一条 `Windows fatal exception: code 0xc0000139`（本机 cuBLAS DLL 预加载告警，属既有环境问题，不影响 pytest 主进程）；pytest 退出码仍为 0，24 项全过。

## 9. 结论与 needs-decision

重跑消除了工具尺度失配：E1 的模板余弦已回到可用量级，E2 / E3 的模板失配依旧。冻结判据下 E1 / E2 / E3 全部判负，且**不存在通过放宽阈值就能翻盘的路径**：

1. E1 @ 0.060 rad 的 `diff_snr` 为 3.94 / 4.81，低于 6；按 SNR∝√n 预算，每探针需从 6 / 5 帧增至 14 / 8 帧，必须补采。
2. E1 @ 0.030 / 0.090 rad 的 β 点估计与 CI 均超上界，属于编码外推与实际响应不一致的范畴；本报告不修改编码模型、不改模板、不挑幅值。
3. E2 / E3 的逐块余弦普遍 <0.8，是模板一致性问题；阈值放宽到 0.46 之类才能过线，属禁止操作。
4. 参考漂移设计等效最坏 1.950 px > 1 px，两种窗口口径下都超门限，需重新确认光路稳定性。

**needs-decision**：请选择维持冻结判负，或批准一次新的采集（补足帧数并先复核光路/参考稳定性）；在本报告范围内不放宽任何阈值、不改模板、不重选窗口，也不把 fail 写成 pass。

## 10. 产物与工作树状态

| 路径 | 内容 |
|---|---|
| `binned_mean/amplitude_abba_analysis.json/.md` | 平均降采样原始产物（正式口径） |
| `binned_decimate/amplitude_abba_analysis.json/.md` | 抽点降采样敏感性产物 |
| `scale_mismatch_baseline/amplitude_abba_analysis.json/.md` | 首轮尺度失配判读的备份（未修改内容） |
| `amplitude_abba_analysis.json/.md`（目录根部） | 已同步为平均降采样正式结果 |
| `run8_e1e2e3_判读报告.md` | 首轮报告，保持原样未动 |
| 本报告 | 合法重跑的正式结论 |

工作树：未 commit；本次只改 `scripts/slm/direction_amplitude_abba_analysis_20261201.py`、`tests/ao_shaping/scripts/test_direction_amplitude_abba_20261201.py` 与上述 run8 报告目录。工作树中另有其他车道既有的未提交修改（`scripts/_common/provenance.py`、`scripts/slm/fit.py`、`src/ao_shaping/tools/slm/transfer/capture.py` 等），本次一律未触碰。
