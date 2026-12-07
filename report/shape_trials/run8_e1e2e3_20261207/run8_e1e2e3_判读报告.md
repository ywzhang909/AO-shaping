# run8 E1/E2/E3 方向幅值 ABBA 最小复采离线判读（2026-12-07）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/direction_amplitude_abba_analysis_20261201.py`](../../../scripts/slm/direction_amplitude_abba_analysis_20261201.py)
> **复现命令**: `python scripts/slm/direction_amplitude_abba_analysis_20261201.py --run data/capture/run8_e1e2e3_20261207T130948Z --design report/shape_trials/direction_abba_20261201/direction_design.json --origin 550 487 --out report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.json`
> **数据/关联脚本**: [`scripts/slm/run8_e1e2e3_capture_20261208.py`](../../../scripts/slm/run8_e1e2e3_capture_20261208.py)
> **运行环境**: 离线判读已落盘采集；不占 SLM / CCD / 激光
> **说明**: run8 首轮尺度失配判读（crop=128@[550,487]）：半分辨率帧配全分辨率 128×128 模板，crop=128 覆盖 2× 物理区域致余弦全线 <0.8，已判无效、不作 E2/E3 放行依据；保留作尺度失配证据链，合法重跑见 run8_e1e2e3_判读报告_bin尺度重跑.md。
<!-- provenance:end -->

- 采集目录：`data/capture/run8_e1e2e3_20261207T130948Z`
- 机器可读判读产物：`amplitude_abba_analysis.json` / `amplitude_abba_analysis.md`（同目录）
- 设计：`report/shape_trials/direction_abba_20261201/direction_design.json`
- 判据版本：`direction_amplitude_abba_analysis/2`；阈值 `diff_snr≥6`、`cosine≥0.8`、`β∈[0.75,1.25]`、两块一致（余弦≥0.8 且 RMS 比∈[0.7,1.4]）、`saturated_fraction=0`、参考漂移≤1 px — **全部沿用冻结值，本次未改任何阈值**
- 生成时间：见 `amplitude_abba_analysis.json::generated_at_utc`

## 摘要

按最小复采规格完成 E1/E2/E3 三个方向的 ABBA 重采（86 状态 / 1096 帧，2π 灰度实测 993 @1064 nm，settle 上限放宽到 15 s），硬件门禁与设备释放全部通过。离线判读结果：**E1 / E2 / E3 三个方向 `gradient_usable` 仍为 `false`，没有任何方向由 fail 变 pass**。噪声门 `diff_snr` 在逐块加帧后大幅改善（多数块从 run7 的 1–2.7 升到 5–13），但 cosine 从 run7 的 0.49–0.91 掉到 0.08–0.65，18 个块全部触发模板失配，β 因此判为无效；参考漂移最坏 1.112 px 仍略超 1 px 容限；饱和全程为 0。结论是：**加帧解决了独立噪声下限，但没有解决模板一致性问题**；run8 的失败从「噪声不足」转成了「模板失配 + 残余漂移」。本次不加帧、不改判据、不把 fail 报成 pass。

## 1. 采集配置与冻结门禁

| 项 | 值 | 证据 |
|---|---|---|
| 方向 / 幅值 / 块 | E1/E2/E3 × 0.030/0.060/0.090 rad × block1/2 = 18 格；每格 ABBA 4 探针 = 72 方向状态 | `probe_plan.json`、`frames_budget.json` |
| 参考 | start + mid×4 + end = 6 状态，各 20 帧 | `manifest.json`、`run8_capture_stats.json` |
| ramp | 8 状态，各 20 帧；取 20 帧为本次编排选择，**无判据依据**（ramp 不进任何冻结判据） | `frames_budget.json::ramp_frames_rationale` |
| 逐块帧数 | 3–37 帧/探针（取 `blocks.csv::frames_per_probe_required_snr6` 格值，`int(float(...))`），未对需求 3–6 帧的块过度采集 | `frames_budget.json::cell_frames` |
| 总帧数 | 1096（方向 816 + 参考 120 + ramp 160） | `run8_capture_stats.json::frames_actual.total` |
| 曝光 | 种子 0.08 ms；自动适配后方向/参考 0.087 ms，ramp 0.193 ms | `manifest.json::exposure_ms`、`config.json::exposure_seed_policy` |
| 物理 2π 灰度 | **993.00 @ 1064 nm**，设备动态读值（`Santec.get_wavelength_info()[1]`），已入 manifest/config/log | `manifest.json::slm_physical_two_pi_gray`、`panel_gate` 日志 |
| settle 门禁 | n_stable=3、tol=0.02、discard=3 不动；`--settle-max-wait-s 15.0`（相对冻结上限 6.0 s 只延长、未关闭） | `config.json`、采集日志第 5 行 |
| 面板双读门 | **通过**：readout_1/2 的 `core_ok=true`、寻址指纹与冻结基线逐位一致（`c1a9…1512`）、间隔 5.0 s、`exit_code=0` | `panel_gate.json` |
| 相机身份 | 唯一枚举、逐字比对、`open_device_by_sn`；`device_count=1`、`unique=true`、`indexed_sn_match=true`、`sn_match=true`、`forbidden_ip_present=false`（未连 169.254.32.101）；`cam_id=0` 仅用于取 SN 下标 | `camera_serial_preverify.json` |
| 饱和 | 全 86 行 `saturation_pixels` 合计 0；逐块 `saturated_fraction_max=0.0000` | `manifest.json`、判读 json |

> 已知非致命项：面板双读两次均有 `identity.display_info` / `state.displayed_memory_number` 读取失败，但 `core_ok` 与指纹一致，按冻结面板门 policy 判通过；bit_depth 回读为 None（非致命）。

## 2. settle 统计与 2π 灰度的影响

`run8_capture_stats.json::settle_summary`：86 行中 77 行 settled、**9 行 timeout**（`timeout_waited_s_max=16.46 s`，settled 等待中位数 4.25 s、最大 15.56 s）。timeout 的具体探针：

| 探针 | 帧数 | 等待(s) |
|---|---|---|
| ramp_x_64_-1 | 20 | 15.80 |
| reference_end | 20 | 15.76 |
| aE2_amp0.090_b02_p1_- | 13 | 15.69 |
| aE1_amp0.060_b01_p0_+ | 6 | 15.67 |
| aE1_amp0.060_b01_p2_- | 6 | 15.49 |
| aE2_amp0.060_b01_p0_+ | 5 | 15.77 |
| aE2_amp0.060_b01_p3_+ | 5 | 15.83 |
| aE1_amp0.030_b01_p1_- | 3 | 15.71 |
| aE1_amp0.030_b01_p2_- | 3 | 16.46 |

这些样本已正常落盘、标记 `stable=false`（`settle` 证据在 manifest 逐行保留），未被删改。timeout 集中在前段 ramp/参考与少量小帧数探针，和后面的 cosine 模板失配没有一一对应关系，不能把失败简单归因于 settle。

2π 灰度 993 是设备真值并已入账，判读据此计算编码压缩因子（`slm_encoding::physical_two_pi_gray=993.0`，来源 `manifest.json:slm_physical_two_pi_gray`）；各方向 `rms_z≈0.889`，余弦判据不受正标量影响。**993 本身不是 fail 的原因**：run7 也用 993（当时是 fallback），run8 把来源升级为设备实测，编码口径更严谨而非更差。

参考原始单帧峰值 DN：start 中位 1703.5（范围 1419–1885）、mid01 中位 2394.5（1953–2687）、mid02 中位 2456（2069–2697）；背景 p10 全程 14 DN；未见饱和。

## 3. 逐方向冻结判读结果

裁剪窗口：128 @ `[550, 487]`（spot-centered，见头部说明）；满量程 4095（12 bit）。

| 方向 | diff_snr 范围 | cosine 范围 | β 范围 | 两块余弦 | 两块 RMS 比 | 饱和 | 漂移 | gradient_usable |
|---|---|---|---|---|---|---|---|---|
| **E1** | 3.93–12.82 | 0.542–0.647 | 0.368–0.778（全部模板失配 → 无效） | 0.919–0.988 | 0.743–1.027 | 0 | 详见 §4：1.112 px > 1 | **false** |
| **E2** | 5.21–12.33 | 0.401–0.606 | 0.244–0.406（全部模板失配 → 无效） | 0.526–0.983 | 0.835–1.048 | 0 | 同上 | **false** |
| **E3** | 4.36–8.97 | 0.075–0.328 | 0.036–0.124（全部模板失配 → 无效） | 0.497–0.917 | 1.044–2.157 | 0 | 同上 | **false** |

逐块明细（β 为 `template_mismatch` 状态时仅列数值、**不判为有效**）：

| 方向 | 幅值(rad) | 块 | 每探针帧数 | diff_snr | cosine | β | β 状态 | 饱和 |
|---|---|---|---|---|---|---|---|---|
| E1 | 0.030 | 1 | 3 | 7.93 | 0.647 | 0.778 | template_mismatch | 0 |
| E1 | 0.030 | 2 | 13 | 12.82 | 0.646 | 0.576 | template_mismatch | 0 |
| E1 | 0.060 | 1 | 6 | 3.93 | 0.568 | 0.376 | template_mismatch | 0 |
| E1 | 0.060 | 2 | 5 | 4.80 | 0.542 | 0.368 | template_mismatch | 0 |
| E1 | 0.090 | 1 | 10 | 8.68 | 0.599 | 0.448 | template_mismatch | 0 |
| E1 | 0.090 | 2 | 5 | 6.83 | 0.565 | 0.416 | template_mismatch | 0 |
| E2 | 0.030 | 1 | 8 | 7.38 | 0.597 | 0.311 | template_mismatch | 0 |
| E2 | 0.030 | 2 | 12 | 8.11 | 0.606 | 0.331 | template_mismatch | 0 |
| E2 | 0.060 | 1 | 5 | 5.73 | 0.600 | 0.406 | template_mismatch | 0 |
| E2 | 0.060 | 2 | 9 | 8.06 | 0.401 | 0.251 | template_mismatch | 0 |
| E2 | 0.090 | 1 | 37 | 12.33 | 0.597 | 0.305 | template_mismatch | 0 |
| E2 | 0.090 | 2 | 13 | 5.21 | 0.573 | 0.244 | template_mismatch | 0 |
| E3 | 0.030 | 1 | 13 | 5.73 | 0.186 | 0.063 | template_mismatch | 0 |
| E3 | 0.030 | 2 | 10 | 6.69 | 0.075 | 0.036 | template_mismatch | 0 |
| E3 | 0.060 | 1 | 14 | 8.97 | 0.284 | 0.107 | template_mismatch | 0 |
| E3 | 0.060 | 2 | 7 | 4.36 | 0.103 | 0.084 | template_mismatch | 0 |
| E3 | 0.090 | 1 | 23 | 7.09 | 0.328 | 0.124 | template_mismatch | 0 |
| E3 | 0.090 | 2 | 11 | 5.75 | 0.112 | 0.044 | template_mismatch | 0 |

判读器对 18/18 块给出的未过原因均为 `cosine < 0.8` 与「模板失配，β 无效（疑似 L2 体制改变，上报硬件排查）」；其中 E1@0.060 两块、E2@0.090 block2、E3@0.060 block2、E3@0.090 block2 另有 `diff_snr < 6`。β 的 95% 置信区间很窄（宽度 0.0013–0.0052），但因模板门先失败，这些 β 不参与「β∈[0.75,1.25]」判定。

## 4. 参考漂移与能量段

- 参考漂移：**未通过**。`worst_shift_px=1.1123`，其中 `reference_mid02=1.112 px`、`reference_mid03=1.025 px` 超过 1.0 px；`reference_end≈0.986 px`、`reference_mid01≈0.730 px`、`reference_mid04≈0.658 px` 在容限内。run7 的最坏位移为 1.103 px（也是 `reference_end`），本次未改善。
- 能量段：**`available=false`，原因「未提供同曝光暗场」**。本次未采暗场，不套用历史值；`net_energy` 不参与 fail/pass 结论。
- 饱和：`saturated_fraction=0` 全程通过。

## 5. 与 run7 对比

| 判据 | run7（5 帧/探针、settle 上限 6 s） | run8（逐块 3–37 帧、settle 上限 15 s） | 变化 |
|---|---|---|---|
| E1 / E2 / E3 `gradient_usable` | 全 `false` | 全 `false` | **无方向 fail→pass** |
| diff_snr（18 块） | 1.07–2.69，**全部 <6** | 3.93–12.33，**11/18 块 ≥6** | 显著改善（加帧起效） |
| cosine（18 块） | 0.491–0.905，多数 ≥0.8 | 0.075–0.647，**全部 <0.8** | 明显恶化，成为首要失败原因 |
| β | 0.163–0.755，多数 <0.75 | 0.036–0.778，18/18 模板失配 → 无效 | 由「β 偏低」变成「模板门先失败，β 不可判」 |
| 两块一致 | 部分块 RMS 比超界（如 E2@0.060 1.491、E3@0.090 0.493） | 多数块一致，E3@0.060 RMS 比 2.157、E2@0.060 余弦 0.526 仍超界 | 局部改善、局部恶化 |
| 参考漂移 | 最坏 1.103 px，未过 | 最坏 1.112 px，未过 | 基本持平，均未过 |
| 饱和 | 0 | 0 | 均通过 |

**原因判读**：run7 的失败主因是帧数不足导致 `diff_snr` 全线低于 6，其次才是漂移；run8 按块补足帧数后噪声门大部分过线，但 cosine 系统性下降、所有块模板失配，说明**失败机理已切换到模板/体制一致性**。模板（design 的 `predicted_diff`）来自 `b1_single_mode_20261130` 的 2592×1944 采集，而 run8 相机回读为 1296×972、光斑落点也从 (1228,1102) 变到 (614,551)：这是不同成像配置，直接拿历史模板比 cosine 会系统性偏低。判读器按冻结口径给出「疑似 L2 体制改变，上报硬件排查」。本报告不自行改模板、不改判据、不宣称 pass；建议先核对相机/成像配置与模板来源是否一致，再决定是否需要重新标定设计模板。

## 6. 帧预算的口径边界（如实说明）

`frames_budget.json` 的逐块帧数来自 `data/analysis/run7_e1_failure_attribution_20261207/blocks.csv::frames_per_probe_required_snr6`，含义是**在「逐帧噪声独立、SNR∝√n」假设下的独立噪声下限**：`n_target = n_now × (SNR_target/SNR_now)²`。块内 ABBA 四探针共用同一块照明/漂移条件，存在共模噪声，实际 SNR 可能高于该下限（run7 归因给出约 3.32× 的下限余量），但也可能因体制改变而低于它。**因此"按预算加帧"只保证噪声下限被覆盖，不保证 `diff_snr≥6` 必然成立，更不保证 cosine/β/漂移过线**。run8 的实测正说明了这一点：多数块 SNR 过线，但判据整体仍 fail。

## 7. 设备占用 / 释放时间线

| 时间 (UTC) | 事件 |
|---|---|
| 13:10:23 | SN 预校验通过（唯一枚举、逐字一致、禁 IP 不在列） |
| 13:10:29 | 取得 `bench.lock`（`C:\Users\zhangh\AppData\Local\Temp\ao_shaping\device_mutex\bench.lock`） |
| 13:10–13:14 | 持锁空等 210 s（避免 SLM #1 背靠背 open/close 假死） |
| 13:14:22 | 面板双读门通过（两次指纹与冻结基线逐位一致，间隔 5 s） |
| 13:14–13:17 | 持锁空等 210 s（门刚 close SLM） |
| 13:17:52 | 打开相机 / SLM；读到 2π=993 @1064 nm |
| 13:18:05 – 13:27:52 | 逐状态采集 86 状态 / 1096 帧 |
| 13:27:58.259 | 释放 `bench.lock`（`released=true`、`release_error=null`） |
| 13:27:58.755 | `device_lock.json` 记录 `slm_released=true`、`residual_processes.count=0` |

复核：`bench.lock` 文件当前 **不存在**（`Test-Path` = False）；无采集遗留 python 进程（残留进程数 0）。设备已全部释放。释放证据另按采集脚本 `device_lock.json` 权威记录整理为同目录 `release.json`（`released=true`、`slm_released=true`、`residual_slm_processes.count=0`、`release_error=null`）。

## 8. 复现命令

```powershell
# 判读（本报告机器可读产物）
$env:PYTHONPATH = (Resolve-Path "src").Path
& ".venv\Scripts\python.exe" "scripts\slm\direction_amplitude_abba_analysis_20261201.py" `
  --run "data\capture\run8_e1e2e3_20261207T130948Z" `
  --design "report\shape_trials\direction_abba_20261201\direction_design.json" `
  --origin 550 487 `
  --out "report\shape_trials\run8_e1e2e3_20261207\amplitude_abba_analysis.json"

# 溯源自检（新报告待 lead 统一登记，本次不写注册表）
& ".venv\Scripts\python.exe" "scripts\sync_report_provenance.py" --check
```

## 9. 结论

1. 最小复采按规格完成，硬件门禁与设备释放全通过，数据完整落盘；判据、模板、阈值均未改动。
2. E1 / E2 / E3 三个方向仍全部 `gradient_usable=false`，**没有 fail→pass**；与 run7 相比，失败主因由「噪声不足」转为「模板失配（cosine 全线 <0.8）+ 残余漂移（1.112 px）」。
3. 加帧确实把 `diff_snr` 从全 <6 提升到多数 ≥6，但按预算加帧只覆盖独立噪声下限，不能替代对模板一致性/成像配置的核查。
4. 后续建议（不在本次改动范围）：核对 run8 相机/成像配置与历史模板来源是否一致；确认 L2 体制是否改变；再决定是否需要重新标定设计模板或继续硬件排查。漂移超 1 px 的 `reference_mid02/mid03` 需单独排查机械稳定性。
