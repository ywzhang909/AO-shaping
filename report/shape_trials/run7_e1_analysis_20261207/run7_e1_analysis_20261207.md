# run7_e1 相机 SN 关联与冻结判据离线判读（2026-12-07）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/run7_e1_sn_association_analysis_20261207.py`](../../../scripts/slm/run7_e1_sn_association_analysis_20261207.py)
> **复现命令**: `python scripts/slm/run7_e1_sn_association_analysis_20261207.py --run data/capture/run7_e1_20261207T015906Z --design report/shape_trials/direction_abba_20261201/direction_design.json --out-dir data/analysis/run7_e1_20261207`
> **运行环境**: 离线；未占用 SLM / CCD / 激光
> **说明**: run7_e1 的 86 个样本完成相机 SN 关联与冻结判据离线判读：E1/E2/E3 gradient_usable 全部 false，参考漂移 worst 1.07 px （reference_mid04）超过 1.0 px 容限，E2/E3 不放行；满量程 4095、全帧峰值 3687、饱和样本 0。
<!-- provenance:end -->

- run: `data/capture/run7_e1_20261207T015906Z`
- design: `report/shape_trials/direction_abba_20261201/direction_design.json`
- crop: 128 @ origin_xy=[1164, 1040]
- 满量程: 4095（饱和阈值 = 满量程 − 1 = 4094；来源 `_optical_probe.json:bit_depth=12`）
- 生成时间: 见 `data/analysis/run7_e1_20261207/analysis.json::generated_at_utc`

## 摘要

对 run7_e1 的 86 个样本做全离线判读，结论为**三方向均不可用作梯度模型**：

- E1 / E2 / E3 的 `gradient_usable` 全部为 **false**；E2、E3 **不满足放行条件**（放行需该方向 `gradient_usable=true` 且参考漂移 ≤ 1.0 px）。
- 主要卡点：E1 的 β 与 diff_snr、E2/E3 的模板匹配（cosine）大面积失配与 diff_snr 不足；参考漂移 worst = 1.07 px（`reference_mid04`），略超 1.00 px 容限。
- 数据质量本身无异常：86/86 样本全部有归属，全帧峰值 3687（< 4094），**所有样本 saturated_fraction = 0.0**，无饱和。

## 1. 相机 SN 关联

采集配置 `config.json` / `_optical_probe.json` **不含相机 SN 字段**，因此 SN 只能由「采集完成后的 SDK 枚举」关联。采集后以只读 `update_device_list()` 枚举到 1 台相机：

| 项 | 值 |
|---|---|
| 枚举时间 (UTC) | 2026-12-07T10:58:00+00:00 |
| 设备数 | 1 |
| 型号 | MER2-507-23GM NIR |
| 相机 SN | `jweic65zr` |
| IP | 169.254.220.100 |
| MAC | y6wnz3m5 |

**结论：86 个样本来自当前挂载相机 `jweic65zr`。**

证据链：

- 采集会话全程独占设备互斥锁：`device_lock.json` 记录获取于 2026-12-07T01:59:13.684017+00:00、释放于 2026-12-07T02:24:38.430395+00:00，释放后残留进程数为 0，期间不存在第二台相机接入或并发的可能。
- **不能作为身份证据**的项：`cam_id=0`（只是 SDK 枚举顺序索引）、IP `169.254.220.100`（链路本地地址，可随网卡/DHCP 变化）、帧 `dtype=uint16`（只是容器类型，不代表有效位深，也不携带 SN）。

> 说明：因离线分析期间无设备访问，上述枚举数值随任务下发，未能二次枚举；脚本支持以 `--snapshot <json>` 传入落盘快照覆盖，便于后续复跑核验。`sn_association.json` 已单列 `source` 字段。

## 2. 样本构成与 86/86 核对

| 类别 | 数量 | 归属 |
|---|---|---|
| 测试探针 | 72 | 进入 18 个 ABBA 判读块（3 方向 × 3 幅值 × 2 块） |
| 参考帧 | 6 | `reference_start` + 5 个交错参考，用于参考漂移 |
| 标定斜坡 | 8 | `ramp_*`，只作曝光/光路证据，不参与方向判读 |
| **合计** | **86** | **86/86 全部有归属，核对通过** |

核对结果：`test_missing_from_blocks=[]`、`test_extra_in_blocks=[]`、`duplicated_labels=[]`、`unclassified_calibration=[]`。

## 3. 冻结判据（与 run6 / run7 回放一致，不得按数据回看调整）

| 项 | 门限 |
|---|---|
| diff_snr | ≥ 6.0 |
| cosine | ≥ 0.8 |
| β | ∈ [0.75, 1.25] |
| 两块一致 | `two_block_cosine ≥ 0.8` 且 `two_block_rms_ratio ∈ [0.7, 1.4]` |
| 饱和 | `saturated_fraction = 0.0` |
| 参考漂移 | 质心位移 ≤ 1 px |

β 采用解析 95% CI 三态（`inside` / `low_confidence` / `outside`）：SNR < 6.0 的块一律「低置信，待加帧、不判负」，只有 CI 整体落在 [0.75, 1.25] 外才高置信判负。推导细节见判据脚本，本报告不重复。

## 4. 结果

### 4.1 逐方向统计（6 个块聚合，min / max / mean）

| 方向 | gradient_usable | β min/max/mean | cosine min/max/mean | diff_snr min/max/mean | 饱和 max |
|---|---|---|---|---|---|
| E1 | false | 0.8399 / 2.1493 / 1.7526 | 0.8035 / 0.9430 / 0.8662 | 3.7952 / 8.2663 / 5.7628 | 0.0 |
| E2 | false | 0.4082 / 1.1159 / 0.6808 | 0.2395 / 0.8802 / 0.5992 | 2.2210 / 6.0167 / 4.2268 | 0.0 |
| E3 | false | 0.1687 / 0.7721 / 0.3937 | 0.1373 / 0.6239 / 0.3450 | 2.8294 / 5.1464 / 3.9645 | 0.0 |

> β 只在模板门通过后才有意义：E2 / E3 的多数块 cosine 已 < 0.8（模板失配，β 无效），故其 β 数值仅供参考，不作为「尺度偏差」的直接结论。

### 4.2 逐幅值统计（每档 2 个块）

| 方向 | 幅值 (rad) | scale_vs_design | β min/max/mean | cosine min/max/mean | diff_snr min/max/mean | 两块 cosine | 两块 RMS 比 |
|---|---|---|---|---|---|---|---|
| E1 | 0.030 | 0.9776 | 0.8399 / 1.8629 / 1.3514 | 0.8035 / 0.8258 / 0.8147 | 3.7952 / 8.2663 / 6.0308 | 0.9502 | 0.4387 |
| E1 | 0.060 | 1.9551 | 2.0319 / 2.1493 / 2.0906 | 0.9425 / 0.9430 / 0.9427 | 5.8912 / 6.0736 / 5.9824 | 0.9798 | 1.0583 |
| E1 | 0.090 | 2.9327 | 1.6220 / 2.0094 / 1.8157 | 0.8119 / 0.8703 / 0.8411 | 4.4184 / 6.1318 / 5.2751 | 0.9657 | 0.8653 |
| E2 | 0.030 | 0.4829 | 0.6670 / 0.7484 / 0.7077 | 0.5660 / 0.5706 / 0.5683 | 4.0147 / 4.7759 / 4.3953 | 0.8931 | 0.8840 |
| E2 | 0.060 | 0.9658 | 0.4082 / 1.1159 / 0.7621 | 0.2395 / 0.8802 / 0.5599 | 4.5998 / 6.0167 / 5.3083 | 0.3914 | 0.7439 |
| E2 | 0.090 | 1.4488 | 0.4732 / 0.6719 / 0.5726 | 0.6546 / 0.6843 / 0.6695 | 2.2210 / 3.7329 / 2.9770 | 0.9182 | 1.3582 |
| E3 | 0.030 | 0.3850 | 0.2437 / 0.3325 / 0.2881 | 0.2527 / 0.4012 / 0.3270 | 3.8142 / 4.2991 / 4.0566 | 0.6558 | 1.1638 |
| E3 | 0.060 | 0.7701 | 0.6630 / 0.7721 / 0.7175 | 0.5040 / 0.6239 / 0.5639 | 3.6409 / 5.1464 / 4.3936 | 0.9139 | 1.4415 |
| E3 | 0.090 | 1.1551 | 0.1687 / 0.1823 / 0.1755 | 0.1373 / 0.1512 / 0.1442 | 2.8294 / 4.0572 / 3.4433 | 0.2819 | 0.9819 |

注：探头计划扫描幅值 0.03 / 0.06 / 0.09 rad 与设计幅值（E1≈0.030689、E2≈0.062122、E3≈0.077916）不同，判据脚本按 `amp / design_amp` 线性外推 `predicted_diff`，这是与 run7 回放一致的既有口径，非本次调整。

### 4.3 逐块明细（18 块）

| 方向 | 幅值 | 块 | β | β CI 状态 | cosine | diff_snr | 饱和 |
|---|---|---|---|---|---|---|---|
| E1 | 0.030 | 1 | 1.8629 | outside | 0.8035 | 8.2663 | 0.0 |
| E1 | 0.030 | 2 | 0.8399 | inside | 0.8258 | 3.7952 | 0.0 |
| E1 | 0.060 | 1 | 2.0319 | outside | 0.9430 | 5.8912 | 0.0 |
| E1 | 0.060 | 2 | 2.1493 | outside | 0.9425 | 6.0736 | 0.0 |
| E1 | 0.090 | 1 | 2.0094 | outside | 0.8703 | 4.4184 | 0.0 |
| E1 | 0.090 | 2 | 1.6220 | outside | 0.8119 | 6.1318 | 0.0 |
| E2 | 0.030 | 1 | 0.7484 | low_confidence | 0.5660 | 4.7759 | 0.0 |
| E2 | 0.030 | 2 | 0.6670 | outside | 0.5706 | 4.0147 | 0.0 |
| E2 | 0.060 | 1 | 0.4082 | outside | 0.2395 | 6.0167 | 0.0 |
| E2 | 0.060 | 2 | 1.1159 | inside | 0.8802 | 4.5998 | 0.0 |
| E2 | 0.090 | 1 | 0.4732 | outside | 0.6546 | 2.2210 | 0.0 |
| E2 | 0.090 | 2 | 0.6719 | outside | 0.6843 | 3.7329 | 0.0 |
| E3 | 0.030 | 1 | 0.3325 | outside | 0.4012 | 3.8142 | 0.0 |
| E3 | 0.030 | 2 | 0.2437 | outside | 0.2527 | 4.2991 | 0.0 |
| E3 | 0.060 | 1 | 0.6630 | outside | 0.6239 | 3.6409 | 0.0 |
| E3 | 0.060 | 2 | 0.7721 | inside | 0.5040 | 5.1464 | 0.0 |
| E3 | 0.090 | 1 | 0.1687 | outside | 0.1373 | 2.8294 | 0.0 |
| E3 | 0.090 | 2 | 0.1823 | outside | 0.1512 | 4.0572 | 0.0 |

18 块全局：β ∈ [0.1687, 2.1493]（mean 0.9424）、cosine ∈ [0.1373, 0.9430]（mean 0.6035）、diff_snr ∈ [2.2210, 8.2663]（mean 4.6514）、饱和恒为 0.0。

### 4.4 参考漂移（会话级，6 个参考帧 → 5 次相对 `reference_start` 的位移）

| 参考帧 | 质心位移 (px) | diff_rms | diff_rms_ratio |
|---|---|---|---|
| reference_end | 0.4340 | 753.66 | 0.1917 |
| reference_mid01 | 0.1063 | 775.67 | 0.1973 |
| reference_mid02 | 0.7124 | 955.99 | 0.2431 |
| reference_mid03 | 0.3105 | 886.80 | 0.2255 |
| reference_mid04 | **1.0695** | 912.97 | 0.2322 |

统计：min 0.1063 / max 1.0695 / mean 0.5265 px；worst = 1.07 px @ `reference_mid04`，**略超 1.00 px 容限 → `drift_ok=false`**。参考帧在采集中交错出现，漂移是会话级稳定性量，不按判读块拆分。

### 4.5 饱和与位深校验

| 检查项 | 结果 |
|---|---|
| config 请求位深 | 12 |
| `_optical_probe.json` 相机回读位深 | 12 |
| 相机格式 | `(17825797, 'Mono12')` |
| 推导满量程 | 4095（2¹²−1） |
| 饱和阈值 | 4094（满量程−1） |
| 帧容器 dtype | `uint16`（仅容器，不作位深依据） |
| 全帧峰值（86 样本） | 3687（< 4094） |
| 饱和样本数 | 0 / 86；max saturated_fraction = 0.0 |

位深由 config 请求位深与相机回读位深共同确认，二者一致；并已断言全帧峰值不超过 4095，排除「实为 16-bit 或截断」的可能。`uint16` 容器不能说明有效位深，未据此推断。

旁证：`light_check.json` 在 0.05 ms 档峰值为 2860 counts（< 4095），与 12-bit 动态范围一致；但位深定性仍以 config 请求位深与相机回读位深为准，不以曝光探针反推。

## 5. 结论与 E2 / E3 放行判定

放行条件：某方向 `gradient_usable=true` **且** 参考漂移 ≤ 1.0 px。

| 方向 | gradient_usable | drift_ok | released | 主要卡点 |
|---|---|---|---|---|
| E1 | false | false | **false** | β 多点高置信越界（0.060 档 CI≈[2.14,2.15]）；多块 diff_snr < 6（最低 3.80）；0.030 档两块 RMS 比 0.4387；参考漂移 1.07 px |
| E2 | false | false | **false** | cosine 大面积 < 0.8（低至 0.2395，模板失配）；diff_snr 低至 2.2210；0.060 档两块 cosine 0.3914；参考漂移 1.07 px |
| E3 | false | false | **false** | cosine 低至 0.1373（模板失配）；diff_snr 低至 2.8294；0.060 档两块 RMS 比 1.4415；参考漂移 1.07 px |

**总判定：`gradient_usable=false`；E2、E3 均不满足放行条件。**

与 run7 回放（`replay_20261204/run7_analysis_v2.md`，E1/E2/E3 全 false、diff_snr 1.07–2.69）相比，run7_e1 的 diff_snr 整体略高（2.22–8.27），但模板匹配（尤其 E2/E3 的 cosine）与 E1 的 β 仍系统性不达标，结论方向一致，不构成可用梯度模型。

## 6. 可复现证据

**分析命令**（在仓库根目录执行）：

```bash
python scripts/slm/run7_e1_sn_association_analysis_20261207.py \
  --run data/capture/run7_e1_20261207T015906Z \
  --design report/shape_trials/direction_abba_20261201/direction_design.json \
  --out-dir data/analysis/run7_e1_20261207
```

**退出码**：`0`（分析完成且 86/86 样本均有归属；判据未过只反映在 verdict，不改变退出码）。

**关键输出片段**（`data/analysis/run7_e1_20261207/analysis_run.log`，已去 ANSI 色码）：

```text
样本核对 86/86（ok=True）；满量程 4095.0；全局峰值 3687.0
E1: gradient_usable=False released=False
E2: gradient_usable=False released=False
E3: gradient_usable=False released=False
产物: data\analysis\run7_e1_20261207\sn_association.json,
      data\analysis\run7_e1_20261207\analysis.json,
      data\analysis\run7_e1_20261207\analysis_summary.md
```

**产物**（均在 `data/analysis/run7_e1_20261207/`）：

| 文件 | 内容 |
|---|---|
| `sn_association.json` | SDK 枚举快照、采集会话配置、SN 关联结论与证据链 |
| `analysis.json` | 逐样本 peak / saturated_fraction、逐块 / 逐档统计、漂移、放行判定 |
| `analysis_summary.md` | 机器可读要点摘要 |
| `analysis_run.log` | 本次运行日志（命令输出，去了 ANSI 色码） |

## 7. 口径与局限

- 判据与 run6 / run7 回放完全一致，全部数值由 `scripts/slm/direction_amplitude_abba_analysis_20261201.py::analyse` 产出；本脚本只做 SN 关联、逐样本饱和、聚合与放行判定，不重算 β / cosine / diff_snr。
- 相机 SN 关联依赖「采集后枚举」，因离线分析期间无设备访问，枚举数值随任务下发、未能于分析时二次枚举；脚本留 `--snapshot` 入口以便用落盘快照复跑。
- 参考漂移 1.07 px 仅比容限高 0.07 px，属临界；但按冻结判据仍记为 `drift_ok=false`，未放宽。
- 本次为离线判读，不占 SLM / CCD / 激光；原始采集的设备占用见 `data/capture/run7_e1_20261207T015906Z/device_lock.json`。
