# run8 E1/E2/E3 方向幅值 ABBA 现场复采设备验证判读（2026-12-08）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/direction_amplitude_abba_analysis_20261201.py`](../../../scripts/slm/direction_amplitude_abba_analysis_20261201.py)
> **复现命令**: `python scripts/slm/direction_amplitude_abba_analysis_20261201.py --run data/capture/run8_e1e2e3_deviceverify_r3_20261208 --design report/shape_trials/direction_abba_20261201/direction_design.json --origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean`
> **数据/关联脚本**: [`scripts/slm/run8_e1e2e3_capture_20261208.py`](../../../scripts/slm/run8_e1e2e3_capture_20261208.py)
> **运行环境**: 离线+硬件；判读离线渲染，数字来自 2026-12-08 现场复采：SLM #1 + Daheng MER2-507-23GM NIR，采毕干净释放（slm_released=true、0 残留进程）
> **说明**: run8 E1/E2/E3 方向幅值 ABBA 最小复采（86 状态/1096 帧）的冻结判据判读：E1/E2/E3 gradient_usable 全部 false，无方向由 fail 变 pass；E1 低幅值形状一致（余弦 0.83–0.91）但 β 2.1–2.6 超上界、0.09 处模板失配；E2 余弦 0.62–0.74、E3 余弦 0.07–0.26 普遍 <0.8；参考漂移 0.579 设计 px 首次通过、饱和全程 0。报告页面: http://127.0.0.1:3425/a/r6aqnk7usnshksrxcnjwqdu6xu/
<!-- provenance:end -->

- 采集目录：`data/capture/run8_e1e2e3_deviceverify_r3_20261208`
- 机器可读判读产物：`data/capture/run8_e1e2e3_deviceverify_r3_20261208/amplitude_abba_analysis.json` / `amplitude_abba_analysis.md`（同目录）
- 设计：`report/shape_trials/direction_abba_20261201/direction_design.json`
- 判据版本：`direction_amplitude_abba_analysis/2`；阈值 `diff_snr≥6`、`cosine≥0.8`、`β∈[0.75,1.25]`、两块一致（余弦≥0.8 且 RMS 比∈[0.7,1.4]）、`saturated_fraction=0`、参考漂移≤1 px — **全部沿用冻结值，本次未改任何阈值、未改模板、未插值**
- 判读尺度口径：`crop=64 @ origin(582,520)`、`--template-downsample 2 --downsample-mode mean`（与 2026-12-07「bin 尺度合法重跑」同口径）
- 生成时间：见 `amplitude_abba_analysis.json::generated_at_utc`

## 摘要

按最小复采规格完成 E1/E2/E3 三个方向的 ABBA 现场复采（86 状态 / 1096 帧），2π 灰度实测 993 @1064 nm，settle 上限 15 s，自动曝光 0.043–0.084 ms；硬件门禁、相机 SN 唯一枚举、面板指纹与设备释放全部通过。离线判读结果：**E1 / E2 / E3 三个方向 `gradient_usable` 仍全部为 `false`，没有任何方向由 fail 变 pass**。

与 2026-12-07 同口径（bin 尺度重跑）相比，本场光路明显更稳：**参考漂移最坏 0.579 设计 px（`reference_mid02`），首次通过 ≤1 px 容限**（上一场为 1.95 设计 px 超限）；**18 块饱和全程为 0**，通过。三种方向以三种不同方式失败，具有诊断价值：

- **E1（设计幅值 0.0307 rad）：形状对、尺度错。** 0.03/0.06 rad 各块余弦 0.83–0.91、两块一致（余弦 0.963–0.978、RMS 比 0.996–1.277）、diff_snr 7.6–12.7 均过门；唯 **β 点估计 2.09–2.64（95% CI 整体在 [0.75,1.25] 外）**，即实测方向响应约为设计预测的 **2.1–2.6 倍**。0.09 rad 处两块余弦跌到 0.51/0.05、SNR 4.98/2.17（40 帧仍只 snr≈5），触发模板失配——响应本身与模板去相关，非帧数不足。
- **E2（设计幅值 0.0621 rad）：形状系统性偏。** 两块彼此自洽（两块余弦 0.856–0.912），但逐块对预测模板余弦仅 0.618–0.739，普遍 <0.8，触发模板失配；β 0.66–1.43，量级接近但不可用。
- **E3（设计幅值 0.0779 rad）：形状系统性不符。** 两块高度自洽（两块余弦 0.854–0.976、RMS 比 0.80–0.91），但逐块对预测模板余弦仅 0.071–0.255，β 0.11–0.28——**存在可重复但与预测方向不符的响应**，排除噪声，指向方向编码/基或零级主导问题。

结论：**plan §2.1 的方向-幅值 ABBA 路线在本场未获验证（三方向全 fail）。** E1 已证明「方向真实存在且形状可复现，只差尺度标定与 0.09 处非线性」；E2/E3 的失败是系统性的形状/编码失配，按冻结口径标为 L2（调制体制改变）探针，上报硬件排查，**不据此调阈值**。`net_energy` 因本场未采同曝光暗场判为 `available=false`（不套历史值），绝对可搬能量比分不可判，未纳入结论。

## 1 采集配置与冻结门禁

| 项 | 值 | 证据 |
|---|---|---|
| 方向 / 幅值 / 块 | E1/E2/E3 × [0.03, 0.06, 0.09] rad × 2 块 | `config.json`、`probe_plan.json` |
| 探针 / 帧 | 86 探针（含 6 参考）× 2π 灰度 993 | `manifest.json`、`run8_capture_stats.json` |
| 实际帧数 | 1096（逐探针 3–37，参考各 20） | `run8_capture_stats.json::frames_actual` |
| settle | 71 稳定 / 15 超时（settled 中位 4.78 s、超时上限 16.5 s），超时样本仍保存并标 stable=false | `run8_capture_stats.json::settle_summary` |
| 曝光 | 自动 0.043–0.084 ms | 采集日志逐探针 `exposure=` 行 |
| 满量程 / 位深 | 4095.0 / bit_depth=12（`_optical_probe.json`） | `amplitude_abba_analysis.json::full_scale_source` |
| 判读窗口 | crop=64 @ origin(582,520)，模板整数因子 2 降采样（mean） | 本报告复现命令 |

## 2 设备占用、异常与释放

### 2.1 三次执行时间线

| 次序 | 开始（本地） | 结果 | 根因 | 证据 |
|---|---|---|---|---|
| run1 | 13:13 | 中止 | SLM 写入内存 #9 报 `-10032 USB其他错误`（瞬时 USB，非控制器故障） | `data/capture/run8_e1e2e3_deviceverify_20261208/`（保留） |
| run2 | 13:49 | 中止 | `TypeError: make_probes.<locals>.probes() takes 3–4 positional args but 5 given` | `data/capture/run8_e1e2e3_deviceverify_r2_20261208/`（保留） |
| run3 | 14:09 | **成功** | — | `data/capture/run8_e1e2e3_deviceverify_r3_20261208/` |

- **run1 定性**：`-10032` 出现在内存 #9 写；随后带正确面板形状 (1200,1920) 的探针 3 对 #9/#10/#11 三槽写入/显示全部正常、驱动板正常、重开一次成功（证据 `data/debug/slm_health/deviceverify_slm_write_retry2_20261208.json`）→ 判为瞬时 USB，非控制器故障。
- **run2 定性**：并行 transfer 车道于 13:27:24 修改共享文件 `src/ao_shaping/tools/slm/transfer/capture.py`（未提交，新增 `best_phase_grid` 探针功能），给探针循环调用点加了第 5 个位置参数；冻结 ABBA 脚本用 `patch.object(capture, "probes", ...)` 替换的工厂仍为旧 4 参签名 → 不兼容。修复在本车道编排脚本 `scripts/slm/run8_e1e2e3_capture_20261208.py` 内加进程内兼容垫片（丢弃第 5 参，run8 恒为 None，语义逐字节不变），离线验证 86 探针标签新旧调用逐项一致，未改动并行车道文件与冻结脚本。**提醒**：任何 monkey-patch `capture.probes` 的冻结脚本都会被该改动打断，根修归 transfer 车道（`capture.py` 调用点应改条件传参）。

### 2.2 释放证据

| 场次 | bench.lock | lock.released | slm_released | residual_processes | 结论 |
|---|---|---|---|---|---|
| run2 | 已释放 | true | false | 1（python PID 63640，事后已退出，非本车道持有） | 锁本体正常释放，SLM close 成功；残留为瞬时进程 |
| **run3** | 已释放 | true | **true** | **0** | **干净释放** |

run3 `device_lock.json`：`held_s=1215.073`（≈20.25 min），`released_utc=2026-12-08T06:29:54Z`，`release.slm_released=true`、`residual_processes.count=0`。核对后确认 `bench.lock` 当前不存在。

### 2.3 占用窗口与 SLM 开关间隔

- 采集窗（日志首/末 INFO）：**14:09:07 → 14:29:53**（约 20.8 min），与 `device_lock.json` 持锁 20.25 min 一致。
- SLM #1 开关间隔：run2 close 于 14:01:48，run3 open ≥14:09:39（持锁时刻）→ 间隔 **≥471 s（约 7.9 min）**，满足 ≥200 s 硬约束。

## 3 逐方向量化判读（β / cosine / diff_snr / drift / saturation）

判据：β∈[0.75,1.25]；cosine≥0.8；diff_snr≥6；两块余弦≥0.8 且 RMS 比∈[0.7,1.4]；saturated_fraction=0；参考漂移≤1 px。

### 3.1 E1（设计幅值 0.03069 rad）

| amp | 块 | β | cos | diff_snr | 门判定 |
|---|---|---|---|---|---|
| 0.03 | b1 | 2.45 | 0.84 | 12.70 | **仅 β 超上界** |
| 0.03 | b2 | 2.64 | 0.91 | 10.10 | **仅 β 超上界** |
| 0.06 | b1 | 2.09 | 0.89 | 7.60 | **仅 β 超上界** |
| 0.06 | b2 | 2.50 | 0.83 | 10.40 | **仅 β 超上界** |
| 0.09 | b1 | 0.75 | 0.51 | 4.98 | 余弦 + SNR 不过（模板失配） |
| 0.09 | b2 | 0.05 | 0.05 | 2.17 | 余弦 + SNR 不过（模板失配） |

- 0.03 / 0.06 rad 各块 β 的 95% CI 分别为 [2.443,2.457]、[2.634,2.652]、[2.078,2.097]、[2.492,2.509]，**整体落在 [0.75,1.25] 外**。
- 两块一致性：0.03 rad（余弦 0.978、RMS 比 0.996）通过；0.06 rad（余弦 0.963、RMS 比 1.277）通过；0.09 rad（余弦 0.725、RMS 比 0.614）不过。
- 解读：**方向响应确实存在、形状与预测高度一致（余弦 0.83–0.91）、可复现、无饱和**，唯一系统性偏差是实测幅度约为设计预测的 2.1–2.6 倍；0.09 rad 处响应与模板去相关。

### 3.2 E2（设计幅值 0.06212 rad）

| amp | 块 | β | cos | diff_snr | 门判定 |
|---|---|---|---|---|---|
| 0.03 | b1 | 1.43 | 0.644 | 11.22 | 余弦不过（模板失配） |
| 0.03 | b2 | 1.17 | 0.659 | 11.12 | 余弦不过（模板失配） |
| 0.06 | b1 | 1.35 | 0.704 | 5.81 | 余弦 + SNR 不过 |
| 0.06 | b2 | 1.31 | 0.618 | 9.91 | 余弦不过（模板失配） |
| 0.09 | b1 | 1.23 | 0.739 | 9.08 | 余弦不过（模板失配） |
| 0.09 | b2 | 0.66 | 0.378 | 10.30 | 余弦不过（模板失配） |

- 两块一致性：0.03 rad 余弦 0.856、0.06 rad 0.912（通过）；0.09 rad 0.319（不过）。
- 解读：两块彼此自洽但逐块对预测模板余弦只有 0.62–0.74，是**系统性的形状偏差**（非随机噪声）；β 量级 0.66–1.43 接近 1 但因模板失配不可用。

### 3.3 E3（设计幅值 0.07792 rad）

| amp | 块 | β | cos | diff_snr | 门判定 |
|---|---|---|---|---|---|
| 0.03 | b1 | 0.14 | 0.081 | 8.82 | 余弦 + β 过低 |
| 0.03 | b2 | 0.19 | 0.131 | 10.62 | 余弦 + β 过低 |
| 0.06 | b1 | 0.26 | 0.152 | 10.03 | 余弦 + β 过低 |
| 0.06 | b2 | 0.11 | 0.071 | 7.98 | 余弦 + β 过低 |
| 0.09 | b1 | 0.22 | 0.160 | 9.98 | 余弦 + β 过低 |
| 0.09 | b2 | 0.28 | 0.255 | 3.56 | 余弦 + β 过低 + SNR 不过 |

- 两块一致性：0.03/0.06/0.09 rad 两块余弦 0.854 / 0.976 / 0.968、RMS 比 0.80–0.91——**两块高度自洽**。
- 解读：E3 的响应可重复但**与预测方向几乎不符合**（余弦 0.07–0.26），β 0.11–0.28。可重复 + 不符预测 ⇒ 不是噪声，指向方向编码/基失配或零级主导。

### 3.4 汇总

| 方向 | 形状（cos） | 尺度（β） | 两块一致 | diff_snr | 饱和 | 参考漂移 | gradient_usable |
|---|---|---|---|---|---|---|---|
| E1 | 低幅 0.83–0.91 过 / 0.09 崩 | 2.1–2.6 超上界 | 低幅过 / 0.09 不过 | 多数过 / 0.09 不过 | 0 过 | 0.579 过 | **false** |
| E2 | 0.62–0.74 全不过 | 0.66–1.43 | 0.03/0.06 过 / 0.09 不过 | 多为 9–11 / 1 块 5.81 | 0 过 | 0.579 过 | **false** |
| E3 | 0.07–0.26 全不过 | 0.11–0.28 过低 | 全过 | 多过 / 1 块 3.56 | 0 过 | 0.579 过 | **false** |

- `summary.gradient_usable_directions = []`，`unusable_directions` 覆盖 E1/E2/E3 全部幅值块。
- 参考漂移：最坏 `reference_mid02` shift 0.579 设计 px（原生 0.2895），`drift_ok=true`，**通过**。
- 饱和：全 18 块 `saturated_fraction=0`，**通过**（满量程 4095）。
- `net_energy.available=false`，理由「未提供同曝光暗场」；绝对可搬能量比本场不可判，未套历史值。

## 4 与 2026-12-07 同口径对比

| 指标 | 20261207（bin 尺度重跑） | 20261208（本场 r3） |
|---|---|---|
| E1 低幅余弦 | 0.917–0.968 | 0.83–0.91 |
| E1 低幅 β | 1.36–2.30（超界） | 2.09–2.64（超界） |
| E1 @0.09 | 余弦 0.917–0.966（形状未崩） | **余弦 0.51/0.05（崩坏，模板失配）** |
| E2 余弦 | 0.460–0.771 | 0.378–0.739 |
| E3 余弦 | 0.224–0.588 | 0.071–0.255 |
| 参考漂移 | 1.95 设计 px（超限） | **0.579 设计 px（通过）** |
| 饱和 | 0 | 0 |

- 两场定性一致：三方向全 fail，无方向放行。
- 本场改善：参考漂移首次通过 1 px 容限。
- 本场新差异：**E1 @0.09 由「形状尚可」变为「模板失配崩坏」**——高幅值处的非线性/体制边界在本次会话更早触发（40 帧仍只 snr≈5，非帧数不足），需在后续排查中作为 regime 边界证据对待。
- E1 高余弦（0.83–0.91）再次印证 12-07 判读的结论：**先前的低余弦主因是尺度失配，尺度修正后 E1 形状恢复**。

## 5 判据结论

1. **plan §2.1 方向-幅值 ABBA 路线在本场未获验证**：E1/E2/E3 `gradient_usable` 全 false，无不放行方向由 fail 变 pass。
2. 失败可分解为三种可诊断模式：
   - **E1 = 尺度问题**（形状对、β≈2.5× 偏大）+ 0.09 处非线性崩坏；
   - **E2 = 形状系统性偏**（余弦 0.62–0.74，两块自洽，非噪声）；
   - **E3 = 形状系统性不符**（余弦 0.07–0.26，两块高度自洽）。
3. 参考漂移、饱和、两块一致性（低幅 E1、E2/E3 自洽性）等门多数可通过；**唯一未通过的核心门是 E1 的 β 与 E2/E3 的模板余弦**。
4. E2/E3 低余弦按冻结口径为 **L2（调制体制改变）探针：上报硬件排查，不据此调阈值**；本报告未改阈值、未改模板、未把 fail 报成 pass。

## 6 根因假设与硬件排查建议（仅假设，需专项验证）

> 以下为基于现象与既有记录的候选假设，**不是已证结论**；在光瞳内门控/零级预算标定之前不应据此改判据或下「模型优于基线」的结论。

1. **E1 尺度 ≈2.1–2.6×**：形状与预测高度一致而幅度系统性偏大，指向**幅度-相位标度或前向模型预测幅度**的系统偏差（如编码 `fac=k(amp)/k(design_amp)`、设计预测 diff 幅度整体偏小约 2.5×）。建议做一次单方向幅值扫描的绝对标度校准，核对 radian→gray 编码与前向模型幅度归一。
2. **E2/E3 模板余弦系统性偏低（且两块自洽）**：可重复但与预测方向不符，指向**方向基/编码与实际调制不一致**，或**零级未门控导致实测 diff 被未调制光主导**。既有记录显示本台实测受照光瞳 R=262 px @ (1050,712.5)，若相位写满 1920×1200 面板则约 42% 面积不受调制、光留零级——这与「弱方向（E3）余弦最低、β 最低」的现象一致。建议优先做**光瞳内门控 + 零级预算**专项（把相位限制在受照光瞳内并量化零级占比），再复判 E2/E3。
3. **E1 @0.09 崩坏**：高幅值处响应与模板去相关、噪声抬升（noise_rms 101→142），可能是方向响应的非线性/regime 边界提前到达；建议补 0.06–0.09 之间的更细幅值点定位边界。

建议下一步（不改判据）：
- (i) 光瞳内门控 + 零级预算标定专项，量化「可搬光」在零级与整形方向的分配；
- (ii) E1 单方向幅值绝对标度校准（含 0.06–0.09 细分）；
- (iii) 复核 E2/E3 的方向基定义与实际写入的 Zernike 方向是否逐一对应（含符号/顺序）。

## 7 产物与复现

- 机器可读：`data/capture/run8_e1e2e3_deviceverify_r3_20261208/amplitude_abba_analysis.json`、`amplitude_abba_analysis.md`
- 采集记录：`manifest.json`、`probe_plan.json`、`run8_capture_stats.json`、`config.json`、`frames_budget.json`、`panel_gate.json`、`light_check.json`、`capture_records.pkl`
- 释放证据：`device_lock.json`（`slm_released=true`、`residual_processes.count=0`、`held_s=1215.073`）
- 冻结分析复现命令：

```
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py ^
  --run data\capture\run8_e1e2e3_deviceverify_r3_20261208 ^
  --design report\shape_trials\direction_abba_20261201\direction_design.json ^
  --origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean
```

- 采集复现命令（本车道编排脚本，含对并行 `capture.probes` 签名变更的进程内兼容垫片）：

```
.venv\Scripts\python.exe scripts\slm\run8_e1e2e3_capture_20261208.py ^
  --design report\shape_trials\direction_abba_20261201\direction_design.json ^
  --names E1 E2 E3 --out <全新 _deviceverify 目录> --execute --post-acquire-delay-s 210
```

- 前置条件：`set PYTHONPATH=src;libs;libs\OOPAO;.`；SLM #1 + Daheng `MER2-507-23GM` NIR 需在场，SLM 前后两次开关间隔 ≥200 s。
